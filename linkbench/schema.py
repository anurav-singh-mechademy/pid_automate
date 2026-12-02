"""links.json: the one output every link-detection method writes (EXP-013), and its converter to the graph builder.

One file per sheet page:
{
  "schema": "links/1",
  "sheet": "SC62D1931_p0",          # sheet / page name
  "method": "sheetgraph",           # what produced it (method name + variant)
  "symbols": "detected" | "given",  # where the nodes came from
  "scale": 1.0,                     # page px = source image px * scale (bboxes below are in page px)
  "page_size": [W, H],              # page px; lets bboxes be normalised for the graph builder
  "nodes": [{"id", "type", "bbox": [x0, y0, x1, y1], "tag"?, "cls"?}],
  "links": [{
      "from": node id, "to": node id,
      "kind": "process" | "signal" | "leader",   # pipe, instrument signal, bubble leader / tubing to its tap
      "style": "solid" | "dashed" | "dash-dot" | "unknown",
      "direction": "forward" | "backward" | "both" | "unknown",   # forward = from -> to
      "polyline": [[x, y], ...],     # optional, page px
      "confidence": 0..1,
      "source": "what found it"}]
}
Links join two *symbols* (anything with a box: instrument, valve, fitting, equipment, connector, arrow ...). Line
points (junctions, bends, ends) are not nodes here: a link through a T junction is reported once per symbol pair that
the junction joins, exactly as the scorer compares them.

to_extraction() turns a links.json into the `lines` / `signals` lists of a pid-to-kg-plus PageExtraction, so
scripts/build_kg.py takes it unchanged: process links -> one Line per link (from / to, no in-line path), signal links ->
Signal (purpose unknown). Leader links are signals of purpose "measurement" (bubble -> the point it measures)."""
import json
from pathlib import Path

KINDS = {"process", "signal", "leader"}
STYLES = {"solid", "dashed", "dash-dot", "unknown"}
DIRS = {"forward", "backward", "both", "unknown"}


def validate(d):
    ids = {n["id"] for n in d["nodes"]}
    assert d.get("schema") == "links/1", "schema must be links/1"
    for n in d["nodes"]:
        assert len(n["bbox"]) == 4, n
    for l in d["links"]:
        assert l["from"] in ids and l["to"] in ids, f"link to unknown node {l}"
        assert l["kind"] in KINDS and l["style"] in STYLES and l["direction"] in DIRS, l
        assert 0 <= l.get("confidence", 1) <= 1, l
    return d


def write(path, sheet, method, symbols, scale, nodes, links, page_size=None):
    d = validate(dict(schema="links/1", sheet=sheet, method=method, symbols=symbols, scale=scale, page_size=page_size,
                      nodes=nodes, links=links))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(path, "w"), indent=1)
    return d


def load(path):
    return validate(json.load(open(path)))


def id_map_by_bbox(links, extraction, min_iou=0.3):
    """{links node id: extraction item id}: each links node to the extraction item (equipment, component, instrument,
    off-page connector) whose normalised bbox overlaps it most (IoU >= min_iou, else the item whose box holds the
    node's centre). Needs links['page_size']."""
    from linkbench.score import iou
    W, H = links["page_size"]
    items = [(it["id"], it["bbox"]) for k in ("equipment", "components", "instruments", "off_page_connectors")
             for it in extraction.get(k, []) if it.get("bbox")]
    out = {}
    for n in links["nodes"]:
        b = [n["bbox"][0] / W, n["bbox"][1] / H, n["bbox"][2] / W, n["bbox"][3] / H]
        best = max(((iou(b, q), i) for i, q in items), default=(0, None))
        if best[0] >= min_iou:
            out[n["id"]] = best[1]; continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hold = [(abs((q[2] - q[0]) * (q[3] - q[1])), i) for i, q in items if q[0] <= cx <= q[2] and q[1] <= cy <= q[3]]
        if hold:
            out[n["id"]] = min(hold)[1]
    return out


def to_extraction(links, id_map=None, min_conf=0.0):
    """(lines, signals) for a PageExtraction. id_map: links node id -> extraction item id (e.g. matched by bbox to
    the page's components / instruments); nodes without one keep their own id."""
    m = id_map or {}
    lines, signals = [], []
    for k, l in enumerate(x for x in links["links"] if x.get("confidence", 1) >= min_conf):
        a, b = m.get(l["from"], l["from"]), m.get(l["to"], l["to"])
        if l["direction"] == "backward":
            a, b = b, a
        note = f"{links['method']}: {l.get('source', '')}".strip()
        if l["kind"] == "process":
            lines.append({"id": f"LK{k + 1}", "from": a, "to": b, "path": [],
                          "flow_direction": "shown" if l["direction"] in ("forward", "backward") else "inferred",
                          "confidence": round(l.get("confidence", 0.85), 3), "notes": note})
        else:
            signals.append({"from": a, "to": b, "type": "unknown",
                            "purpose": "measurement" if l["kind"] == "leader" else "unknown",
                            "confidence": round(l.get("confidence", 0.85), 3), "notes": note})
    return lines, signals


def from_sheetgraph(sg, method="sheetgraph", symbols="detected", scale=1.0):
    """links.json content from a pidgraph SheetGraph: point nodes (junction / end / tap) are walked through, so every
    pair of symbols joined through them becomes one link (style / kind of the first edge out of the start symbol)."""
    H, W = sg.s.ink.shape
    G = sg.G
    POINTS = {"junction", "end", "tap"}
    SKIP = {"label", "line_label"}
    KIND = {"process": ("process", "solid"), "signal": ("signal", "dashed"), "leader": ("leader", "solid")}
    sym = [n for n, d in G.nodes(data=True) if d["type"] not in POINTS | SKIP]
    nodes = [dict(id=n, type=G.nodes[n]["type"], bbox=G.nodes[n]["bbox"],
                  **{k: G.nodes[n][k] for k in ("tag", "cls") if G.nodes[n].get(k)}) for n in sym]
    adj = {}
    for u, v, d in G.edges(data=True):
        if d["kind"] in KIND and u != v:
            adj.setdefault(u, []).append((v, d, "fwd"))
            adj.setdefault(v, []).append((u, d, "bwd"))
    out, seen_pair = [], set()
    symset = set(sym)
    for s in sym:
        for v0, d0, how0 in adj.get(s, []):
            kind, style = KIND[d0["kind"]]
            flow = d0.get("flow", "unknown")
            stack, seen = [v0], {s, v0}
            while stack:
                a = stack.pop()
                if a in symset:
                    key = (frozenset((s, a)), kind)
                    if key not in seen_pair:
                        seen_pair.add(key)
                        direction = "unknown"
                        if kind == "process" and flow == "known":
                            # SheetGraph re-orients known-flow edges so u -> v is the flow: the first edge out of s
                            # says whether flow leaves s (forward) or enters it (backward)
                            direction = "forward" if how0 == "fwd" else "backward"
                        out.append({"from": s, "to": a, "kind": kind, "style": style, "direction": direction,
                                    "confidence": 0.8, "source": f"SheetGraph {d0['kind']} edge"})
                    continue
                if G.nodes[a]["type"] in POINTS:
                    for b, _, _ in adj.get(a, []):
                        if b not in seen:
                            seen.add(b); stack.append(b)
    return dict(schema="links/1", sheet=sg.name, method=method, symbols=symbols, scale=scale, page_size=[W, H],
                nodes=nodes, links=out)
