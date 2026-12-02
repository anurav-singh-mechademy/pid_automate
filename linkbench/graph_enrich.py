"""Put what descgen knows into the sheet graph (pidgraph/2), so the graph is the one place every consumer reads.

    .venv/bin/python -m linkbench.graph_enrich --set dev2 [--register claude-sonnet-5-5]
        reads and rewrites linkbench_output/graph/<sheet>.graph.json (run linkbench.graph_build first)

Everything is taken from descgen's own working parts on the same page (descgen/ is not edited), with its source:
  sheet           title block (equipment, tag, instance, system, lines), the sheet's main equipment, its name and kind,
                  number of machine stages, style profile
  names           every equipment name descgen read (data boxes, labels, connectors, shared register):
                  tag -> words + where it was read
  equipment       each equipment node gets descgen's reading: name words, kind, class (machine / vessel / exchanger
                  / accessory ...), the measurements its class claims, its stream words (suction / discharge ...),
                  base tag + instance letter, whether other instances are printed; equipment labels descgen knows
                  but the graph has no outline for are added as nodes (label box)
  connectors      descgen's full reading: FROM / TO, destination, names, service words, kind, consumer
  machine parts   cylinders (stage, crank / head end), rotating machine with shaft-end labels, flywheel:
                  nodes M:<k>
  instruments     tag parts (letters, loop number, suffix), measured variable (letters + notes), notes found along
                  the leader, the bubble's leader as descgen traces it (points, what it ends on)
  relations       loop      instruments sharing a loop number (ISA: one loop = one measuring point); the measuring
                            member (element / transmitter) marked
                  owner     descgen's placement of each tag: equipment (matched to a graph node when the name or tag
                            matches), instance, stream, stage, part, with descgen's reasons and confidence
                  on_part   machine part the leader lands on (from descgen's machine-part slots)
  descgen         per instrument: descgen's slots (value, source, confidence) and its description
The graph's own runs / arrows are not changed: these are added alongside, with source "descgen".
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "batch"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "linkbench_output" / "graph"


def _js(o):
    """JSON-safe copy (numpy numbers, tuples, sets)."""
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_js(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def _norm(words):
    return re.sub(r"[^A-Z0-9]", "", " ".join(words or []).upper() if isinstance(words, list) else str(words).upper())


def enrich(g, sheet, bubbles):
    """Add descgen's readings to graph g (in place). sheet: descgen Sheet (plant built, register injected if used)."""
    from descgen import describe as D
    from descgen import rules as R
    from descgen.text import rules_of
    P = sheet.plant
    nodes = g["nodes"]
    rel = []

    # ---- sheet
    g["sheet_info"] = _js(dict(title=sheet.title, profile=sheet.profile.get("name"), main=P.main,
                               main_name=P.main_name, main_kind=P.main_kind, n_stages=P.n_stages,
                               source="descgen sheet / plant"))
    g["names"] = _js({t: dict(words=v["words"], src=v.get("src")) for t, v in P.names.items()})

    # ---- equipment
    def describe_eq(tag):
        info = P.info(tag)
        base, letter = P.base_of(tag)
        r = rules_of(info["kind"])
        nm = P.name_for(tag)
        return dict(descgen_name=info["name"] or (nm["words"] if nm else None), name_src=nm.get("src") if nm else None,
                    equip_kind=info["kind"], equip_class=info["cls"], stage=info["stage"], base=base, letter=letter,
                    instances_printed=bool(letter) and P.has_siblings(base, letter[:1]),
                    claims=r.get("claims"), streams=r.get("streams"), line_owner_rank=r.get("line_owner_rank", 0))
    eq_by_key = {}
    for k, n in nodes.items():
        if n["kind"] != "equipment":
            continue
        keys = [x for x in (n.get("tag"), n.get("name")) if x]
        keys += [l["tag"] for l in P.labels if all(abs(a - b) < 3 for a, b in zip(l["bbox"], n["bbox"]))]
        key = next((x for x in keys if P.name_for(x)), keys[0] if keys else None)
        if key:
            n.update(_js(describe_eq(key)), descgen_key=key)
            eq_by_key[key] = k
    j = sum(1 for k in nodes if k.startswith("E:"))
    for l in P.labels:
        if l["tag"] in eq_by_key or not P.name_for(l["tag"]):
            continue
        k = f"E:{j}"; j += 1
        nodes[k] = _js(dict(kind="equipment", tag=l["tag"], bbox=list(l["bbox"]), descgen_key=l["tag"],
                            source="descgen equipment label (no outline in the graph)", **describe_eq(l["tag"])))
        eq_by_key[l["tag"]] = k

    # ---- connectors (graph C:j follow descgen's plant order; checked by anchor box)
    for k, n in nodes.items():
        if n["kind"] == "connector" and k.startswith("C:"):
            i = int(k.split(":")[1])
            if i < len(P.connectors):
                c = P.connectors[i]
                if all(abs(a - b) < 2 for a, b in zip(c["anchor"], n["bbox"])):
                    n.update(_js({f: c.get(f) for f in ("flow", "dest", "names", "tags", "letters", "service",
                                                       "consumer", "fluid", "process", "text")}))
                    n["conn_kind"] = _js(c.get("kind"))      # descgen's connector kind; the node stays a connector

    # ---- machine parts
    for i, q in enumerate(sheet.parts):
        nodes[f"M:{i}"] = _js(dict(kind="machine_part", part=q.get("kind"), bbox=list(q["bbox"]),
                                   **{f: v for f, v in q.items() if f not in ("bbox", "kind")},
                                   source="descgen machine parts"))

    # ---- instruments: tag parts, variable, notes, leader
    for k, n in nodes.items():
        if not k.startswith("I:"):
            continue
        tag = n["tag"]
        p = D.parse_tag(tag)
        if not p:
            continue
        lead = D.leader_of(sheet, n["bbox"])
        bx, by = (n["bbox"][0] + n["bbox"][2]) / 2, (n["bbox"][1] + n["bbox"][3]) / 2
        hits, src = D.note_finder(sheet, [(bx, by)] + (lead["pts"] if lead else []))
        var = D.variable_finder(p["letters"], hits, src)
        n.update(_js(dict(letters=p["letters"], loop_number=p["number"], suffix=p["suffix"], unit=p["unit"],
                          measuring=bool(re.search(f"[{R.MEASURING_LETTERS}]", p["letters"][1:])),
                          variable=var["value"] if var else None, notes=hits,
                          leader=dict(pts=[[round(x, 1), round(y, 1)] for x, y in lead["pts"]],
                                      end=lead.get("end"), length_mm=round(lead["length_mm"], 1)) if lead else None)))

    # ---- loops: one loop number (first letter + number + suffix) = one measuring point
    loops = defaultdict(list)
    for k, n in nodes.items():
        if k.startswith("I:") and n.get("loop_number"):
            loops[(n["letters"][0], n["loop_number"], n.get("suffix") or "")].append(k)
    for (v, num, suf), ms in loops.items():
        if len(ms) < 2:
            continue
        meas = [m for m in ms if nodes[m].get("measuring")]
        rel.append(dict(type="loop", members=sorted(ms), measuring=sorted(meas), loop=f"{v}-{num}{suf}",
                        source="descgen ISA rule: same first letter and loop number"))

    # ---- descgen's placement of every tag
    sib = Counter((p["letters"], p["number"]) for p in map(D.parse_tag, bubbles) if p)
    res = D.describe_sheet(sheet, bubbles, sib)
    names_norm = {}
    for k, n in nodes.items():
        if n["kind"] == "equipment":
            for w in (n.get("descgen_name"), n.get("name"), n.get("tag")):
                if w:
                    names_norm.setdefault(_norm(w), k)
    for tag, r in res.items():
        k = f"I:{tag}"
        if k not in nodes:
            continue
        s = r.get("slots", {})
        nodes[k]["descgen"] = _js(dict(description=r.get("description"), confidence=r.get("confidence"),
                                       review=r.get("review"), slots=s))
        if {"equipment", "instance", "stream", "stage", "part"} & set(s):
            eqv = s.get("equipment", {}).get("value")
            to = names_norm.get(_norm(eqv)) if eqv else None
            first = next(f for f in ("equipment", "stream", "stage", "part", "instance") if f in s)
            rel.append(_js(dict(type="owner", **{"from": k}, to=to, equipment=eqv,
                                instance=s.get("instance", {}).get("value"), stream=s.get("stream", {}).get("value"),
                                stage=s.get("stage", {}).get("value"), part=s.get("part", {}).get("value"),
                                why=s[first]["source"], conf=s[first]["conf"], source="descgen")))
        nodes[k]["variable"] = s["variable"]["value"] if "variable" in s else nodes[k].get("variable")
        if "index" in s:
            nodes[k]["index"] = _js(dict(value=s["index"]["value"], why=s["index"]["source"]))
        aux = {f: s[f]["value"] for f in ("system", "machine_item", "item", "position") if f in s}
        if aux:
            rel.append(_js(dict(type="aux_system", **{"from": k}, **aux,
                                why="; ".join(s[f]["source"] for f in aux), source="descgen auxiliary-system finder")))
        if {"machine", "end"} & set(s) or ("part" in s and "line touches" in s["part"]["source"]):
            lead = nodes[k].get("leader")
            part = None
            if lead and lead.get("pts"):
                x, y = lead["pts"][-1]
                part = next((m for m, q in nodes.items() if m.startswith("M:") and
                             q["bbox"][0] - 30 <= x <= q["bbox"][2] + 30 and q["bbox"][1] - 30 <= y <= q["bbox"][3] + 30),
                            None)
            rel.append(_js(dict(type="on_part", **{"from": k}, to=part,
                                **{f: s[f]["value"] for f in ("machine", "stage", "end", "part") if f in s},
                                why="; ".join(s[f]["source"] for f in ("machine", "stage", "end", "part") if f in s),
                                source="descgen machine-part finder")))
    g["relations"] = rel
    g.setdefault("info", {})["descgen_enriched"] = dict(
        loops=sum(1 for x in rel if x["type"] == "loop"), owners=sum(1 for x in rel if x["type"] == "owner"),
        owners_matched_to_node=sum(1 for x in rel if x["type"] == "owner" and x["to"]),
        on_part=sum(1 for x in rel if x["type"] == "on_part"), machine_parts=len(sheet.parts),
        equipment_from_labels=sum(1 for n in nodes.values() if n.get("source", "").startswith("descgen equipment label")))
    return g


def run(name, register=None, out_dir=None):
    from descgen import bench as B
    from descgen.sheet import Sheet
    f = OUT / f"{name}.graph.json"
    if not f.exists():
        return None
    g = json.load(open(f))
    page, frags, bubbles, ref = B.load_sheet(name)
    sheet = Sheet(page, frags)
    if register:
        from descgen_lab import equip_register as ER
        c = ER.CACHE / register / f"{name}.json"
        if c.exists():
            ER.inject(sheet.plant, json.load(open(c)))
    enrich(g, sheet, bubbles)
    dst = Path(out_dir) / f.name if out_dir else f
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(_js(g), open(dst, "w"))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set"); ap.add_argument("--sheets", nargs="*")
    ap.add_argument("--out-dir", help="write enriched graphs here instead of in place")
    ap.add_argument("--register", help="cached equipment register model, e.g. claude-sonnet-5-5 (no calls made)")
    a = ap.parse_args()
    from descgen import bench as B
    for n in a.sheets or B.SETS[a.set]:
        try:
            g = run(n, a.register, a.out_dir)
        except Exception as e:                            # noqa: BLE001
            print(f"{n}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        print(f"{n}: {g['info']['descgen_enriched'] if g else 'no graph'}", flush=True)


if __name__ == "__main__":
    main()
