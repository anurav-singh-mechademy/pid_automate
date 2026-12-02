"""Client link ground truth (EXP-013): a checklist to correct by hand, and the loader for the corrected file.

    .venv/bin/python -m linkbench.client_gt review work/dual2fix_SC62D1931 SC62D1931_p0
        -> linkbench/client/SC62D1931_p0_link_review.html: open it in a browser, check every drafted link on the
           drawing, sweep the sheet for missing ones, Export -> SC62D1931_p0_links_checked.json (the ground truth)
    .venv/bin/python -m linkbench.client_gt draft work/dual2fix_SC62D1931 SC62D1931_p0
        -> the same checklist as CSV + _process.png / _signal.png numbered overlays (older, spreadsheet route)

The draft starts from a pid-to-kg-plus extraction (Claude's reading, never checked by eye): every pipe run is split
into consecutive item-to-item links (from -> path... -> to) and every signal is one link. A person checks each row
against the drawing and fills `verdict`:
    ok        the link is drawn exactly like this
    wrong     no such line between these two items (delete)
    fix       a line exists but an end is wrong: put the right item ids in fix_from / fix_to
    unsure    cannot tell from the drawing
and adds rows for links that are drawn but missing (verdict `added`, from / to / kind / style filled in).
Direction: `direction` is from -> to as drafted; set `fix_direction` (forward / backward / none) when it is wrong.
Loader: load(csv) -> (classes, boxes, links) in the scorer's format, using only ok / fix / added rows; refuses a
file with unchecked rows unless partial=True."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "linkbench" / "client"
ITEM_KEYS = ("equipment", "components", "instruments", "off_page_connectors", "boundaries")
POINT_KINDS = {"tee", "junction", "crossing"}     # line points, not symbols: a link runs through them
COLS = ["link_id", "from", "from_kind", "to", "to_kind", "kind", "style", "direction", "draft_source",
        "verdict", "fix_from", "fix_to", "fix_direction", "notes"]


def items(x):
    out = {}
    for k in ITEM_KEYS:
        for it in x.get(k, []):
            out[it["id"]] = dict(kind={"equipment": "equipment", "boundaries": "boundary"}.get(k, k[:-1]), bbox=it.get("bbox"),
                                 cls=it.get("type") or it.get("kind") or "")
    return out


def draft_rows(x):
    """Item-to-item links. A pipe run is split into consecutive links (from -> path... -> to). A run that starts or
    ends on a tee into another line ({"line": L1, "after": FE5118}) is linked to the items on both sides of the tee
    (FE5118 and the next item on L1), which is how a link through a junction is counted; a tee with no 'after' joins
    the other line's two ends."""
    chains = {}
    for l in x["lines"]:
        chains[l["id"]] = [l["from"]] + list(l.get("path", [])) + [l["to"]]

    def ends(e):
        if isinstance(e, str):
            return [(e, "")]
        ch = [c for c in chains.get(e.get("line"), []) if isinstance(c, str)]
        if not ch:
            return []
        if e.get("after") in ch:
            i = ch.index(e["after"])
            return [(c, f"tee on {e['line']} after {e['after']}") for c in ch[i:i + 2]]
        return [(c, f"tee on {e['line']}") for c in (ch[0], ch[-1])]

    rows = []
    for l in x["lines"]:
        chain = chains[l["id"]]
        for a, b in zip(chain, chain[1:]):
            for ea, na in ends(a):
                for eb, nb in ends(b):
                    if ea == eb:
                        continue
                    rows.append(dict(kind="process", style="solid", a=ea, b=eb,
                                     direction="forward" if l.get("flow_direction") == "shown" else "unknown",
                                     src=f"line {l['id']}" + (f" {l.get('line_number')}" if l.get("line_number") else "")
                                         + "".join(f"; {n}" for n in (na, nb) if n)))
    pairs = set()
    rows = _through_points(rows, {i for i, v in items(x).items() if v["cls"] in POINT_KINDS})
    for s in x["signals"]:
        if "star guess" in s.get("notes", ""):
            # the det pipeline found one dashed net joining N items and linked the first item to all the others: a
            # guess at the wiring, not a reading of it. Left out; the reviewer adds the real links (A).
            continue
        pairs.add(frozenset((s["from"], s["to"])))
        rows.append(dict(kind="signal", style="dashed" if s.get("type") in ("electrical", "unknown", "software") else "other",
                         a=s["from"], b=s["to"], direction="forward", src=f"signal {s.get('type')} / {s.get('purpose')}"))
    for i in x.get("instruments", []):
        # instrument -> what it measures (leader / tap line); a tap on a pipe run is linked to the items either side
        m = i.get("measures")
        tgt = [] if not m else [(m["item"], "")] if isinstance(m, dict) and m.get("item") else ends(m)
        for e, note in tgt:
            if e != i["id"] and frozenset((i["id"], e)) not in pairs:
                pairs.add(frozenset((i["id"], e)))
                rows.append(dict(kind="leader", style="solid", a=i["id"], b=e, direction="unknown",
                                 src="measures" + (f"; {note}" if note else "")))
    return rows


def _through_points(rows, points):
    """Pipe rows that end on a line point (a tee drawn as an item) are replaced by links between the symbols that
    point joins, walking through chains of points (a link is symbol to symbol, as the scorer counts it)."""
    if not points:
        return rows
    adj = {}
    for r in rows:
        adj.setdefault(r["a"], []).append((r["b"], r)); adj.setdefault(r["b"], []).append((r["a"], r))
    keep = [r for r in rows if r["a"] not in points and r["b"] not in points]
    have = {frozenset((r["a"], r["b"])) for r in keep}
    for p in points:
        if p not in adj:
            continue
        # every symbol reachable from p through points only
        seen, stack, syms = {p}, [p], {}
        while stack:
            q = stack.pop()
            for n, r in adj.get(q, []):
                if n in points:
                    if n not in seen:
                        seen.add(n); stack.append(n)
                elif n not in syms:
                    syms[n] = r
        ss = sorted(syms)
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                if frozenset((a, b)) not in have:
                    have.add(frozenset((a, b)))
                    keep.append(dict(kind="process", style="solid", a=a, b=b, direction="unknown",
                                     src=f"through {', '.join(sorted(seen))} ({syms[a]['src']} / {syms[b]['src']})"))
    return keep


def page_image(work):
    from PIL import Image
    png = work / "pages" / "page_01" / "page.png"
    if png.exists():
        return Image.open(png).convert("RGB")
    sys.path.insert(0, str(ROOT / "batch"))      # no rendered page in the work folder: render the source PDF's page
    from tag_pipeline import load_page
    man = json.load(open(work / "manifest.json"))
    return load_page(Path(man["source_pdf"]), int(man.get("page_index", 0))).convert("RGB")


def seed_rows(rows, seed):
    """Merge a tracer's links.json (EXP-014, node ids = extraction item ids) into the draft rows: a pair both found
    keeps the draft row and gains the traced route; a pair only the tracer found is added. Routes are normalised 0..1."""
    d = schema_load(seed)
    W, H = d["page_size"]
    by = {frozenset((r["a"], r["b"])): r for r in rows}
    for r in rows:
        r["sources"] = ["draft"]
    for l in d["links"]:
        key = frozenset((l["from"], l["to"]))
        poly = [[round(x / W, 5), round(y / H, 5)] for x, y in l.get("polyline", [])]
        if key in by:
            r = by[key]
            if d["method"] not in r["sources"]:
                r["sources"].append(d["method"])
                r["poly"] = r.get("poly") or poly
                r["src"] += f"; traced ({l['style']})"
        else:
            r = dict(kind=l["kind"], style=l["style"], a=l["from"], b=l["to"], direction=l["direction"],
                     src=f"{d['method']} only ({l['style']}, conf {l['confidence']})", sources=[d["method"]], poly=poly)
            rows.append(r); by[key] = r
    return rows


def schema_load(path):
    from linkbench import schema
    return schema.load(path)


def review(work, sheet, max_px=6000, seed=None, seed_only=False):
    """Self-contained HTML reviewer (drawing embedded as JPEG): stays on this machine, never published.
    seed: a tracer links.json to merge in (both sources shown per link, traced routes drawn)."""
    import base64, io
    work = Path(work)
    x = json.load(open(work / "extract" / "page_01.json"))
    it = items(x)
    rows = [] if seed_only else draft_rows(x)      # seed_only: links from the tracer alone, no extraction links
    if seed:
        rows = seed_rows(rows, seed)
    img = page_image(work)
    k = min(1.0, max_px / max(img.size))
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=82)
    data = dict(sheet=sheet, source=str(work), W=img.width, H=img.height,
                img="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                items={i: dict(kind=v["kind"], bbox=v["bbox"]) for i, v in it.items()},
                links=[dict(id=str(k), **{"from": r["a"]}, to=r["b"], kind=r["kind"], style=r["style"],
                            direction=r["direction"], src=r["src"], sources=r.get("sources", ["draft"]),
                            poly=r.get("poly")) for k, r in enumerate(rows, 1)])
    html = open(ROOT / "linkbench" / "review_template.html").read().replace(
        "__DATA__", json.dumps(data).replace("</", "<\\/"))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{sheet}_link_review.html"
    f.write_text(html)
    no_box = sorted({e for r in rows for e in (r["a"], r["b"]) if not (it.get(e) or {}).get("bbox")})
    print(f"{len(rows)} drafted links, {len(it)} items -> {f} ({f.stat().st_size / 1e6:.1f} MB)"
          + (f"; ends with no box on the drawing: {no_box}" if no_box else ""))


def draft(work, sheet):
    x = json.load(open(Path(work) / "extract" / "page_01.json"))
    it = items(x)
    rows = draft_rows(x)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{sheet}_links_to_check.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        for k, r in enumerate(rows, 1):
            w.writerow(dict(link_id=k, **{"from": r["a"]}, from_kind=it.get(r["a"], {}).get("kind", "?"), to=r["b"],
                            to_kind=it.get(r["b"], {}).get("kind", "?"), kind=r["kind"], style=r["style"],
                            direction=r["direction"], draft_source=r["src"], verdict="", fix_from="", fix_to="",
                            fix_direction="", notes=""))
    for kind in ("process", "signal"):
        overlay(Path(work), x, it, [(k, r) for k, r in enumerate(rows, 1) if (r["kind"] == "process") == (kind == "process")],
                OUT / f"{sheet}_links_to_check_{kind}.png")
    print(f"{len(rows)} links ({sum(r['kind'] == 'process' for r in rows)} process, "
          f"{sum(r['kind'] == 'signal' for r in rows)} signal, {sum(r['kind'] == 'leader' for r in rows)} measures) -> {f}")


def overlay(work, x, it, rows, path):
    from PIL import ImageDraw, ImageFont
    img = page_image(work)
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    ctr = {}
    for i, v in it.items():
        if v["bbox"]:
            b = [v["bbox"][0] * W, v["bbox"][1] * H, v["bbox"][2] * W, v["bbox"][3] * H]
            ctr[i] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            d.rectangle(b, outline=(0, 90, 255, 200), width=3)
            d.text((b[0], b[1] - 20), i, fill=(0, 60, 200, 255), font=font)
    for k, r in rows:
        if r["a"] in ctr and r["b"] in ctr:
            col = (230, 30, 30, 170) if r["kind"] == "process" else (0, 160, 60, 170)
            (x0, y0), (x1, y1) = ctr[r["a"]], ctr[r["b"]]
            d.line([(x0, y0), (x1, y1)], fill=col, width=4)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            d.rectangle([mx - 4, my - 12, mx + 12 * len(str(k)) + 4, my + 12], fill=(255, 255, 255, 220))
            d.text((mx, my - 11), str(k), fill=col[:3] + (255,), font=font)
    img.save(path)


def load(path, extraction, partial=False):
    """(classes, boxes, links{frozenset: {style family}}, directions{(a, b): 'forward'}) from a checked CSV; boxes are
    normalised (0..1) as in the extraction."""
    it = items(json.load(open(extraction)))
    if str(path).endswith(".json"):            # export of the HTML reviewer
        j = json.load(open(path))
        for n, v in j.get("new_items", {}).items():
            it[n] = dict(kind="new", bbox=v["bbox"], cls="")
        rows = [dict(link_id=l["id"], verdict=l.get("verdict") or "", **{"from": l["from"]}, to=l["to"],
                     style=l["style"], direction=l["direction"], fix_from=l.get("fix_from") or "",
                     fix_to=l.get("fix_to") or "", fix_direction=l.get("fix_direction") or "") for l in j["links"]]
        rows += [dict(link_id=l["id"], verdict="added", **{"from": l["from"]}, to=l["to"], style=l["style"],
                      direction=l["direction"], fix_from="", fix_to="", fix_direction="") for l in j.get("added", [])]
    else:
        rows = list(csv.DictReader(open(path)))
    todo = [r["link_id"] for r in rows if not r["verdict"].strip()]
    if todo and not partial:
        raise ValueError(f"{len(todo)} rows not checked yet (first: {todo[:5]})")
    links, dirs = defaultdict(set), {}
    for r in rows:
        v = r["verdict"].strip().lower()
        if v not in ("ok", "fix", "added"):
            continue
        a, b = (r["fix_from"] or r["from"]).strip(), (r["fix_to"] or r["to"]).strip()
        if a == b:
            continue
        links[frozenset((a, b))].add("solid" if r["style"] == "solid" else "non-solid")
        dr = (r["fix_direction"] or r["direction"]).strip()
        if dr == "forward":
            dirs[(a, b)] = "forward"
        elif dr == "backward":
            dirs[(b, a)] = "forward"
    used = {n for p in links for n in p}
    return ({n: it[n]["kind"] for n in used if n in it}, {n: it[n]["bbox"] for n in used if it.get(n, {}).get("bbox")},
            dict(links), dirs)


if __name__ == "__main__":
    if sys.argv[1] == "review":
        args = [a for a in sys.argv[4:] if a != "--seed-only"]
        review(sys.argv[2], sys.argv[3], seed=args[0] if args else None, seed_only="--seed-only" in sys.argv)
    else:
        draft(sys.argv[2], sys.argv[3])
