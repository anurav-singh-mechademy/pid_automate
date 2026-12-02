"""The ocr function's graph and crops modes against the pipeline's own steps, in-process on a host with the bench data:
the graph mode, given what descgen's bench loads for a sheet (OCR fragments before the PDF text merge, bubbles,
RF-DETR symbols, the cached equipment register), must write the graph run_batch's build + enrich steps write
(linkbench.graph_build, then graph_enrich with a fresh Sheet and the register), and each crop must be the pixels
stream_read / place_read cut. --kinds checks the pypdfium2 page-kind rule against pid_registry.csv. Prints counts only.

    PYTHONPATH=batch:deploy:. PID_ALLOW_FILE=1 .venv/bin/python deploy/test_graph.py --sheets <name> ... [--kinds]"""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "descgen_lab" / "results" / "run_v4_test2" / "graphs"
PIPELINE_RELATIONS = ("loop", "owner", "aux_system", "on_part")    # the build + enrich ones; mech adds "mech"


def canon(o):
    return json.loads(json.dumps(o, sort_keys=True))


def call(req):
    import handler
    out = handler.ocr(req)
    if "error" in out:
        sys.exit(f"{req['mode']} -> {out['error']}")
    return out


def pipeline_graph(name):
    """run_batch's build and enrich, as two processes would run them (the graph goes through JSON in between)."""
    from descgen import bench as B
    from descgen.sheet import Sheet
    from descgen_lab import equip_register as ER
    from linkbench import graph_build as GB
    from linkbench import graph_enrich as GE
    g = json.loads(json.dumps(GB.graph_of(GB.sheet_inputs(name), GB.is_raster(name)), default=GB._jsonable))
    page, frags, bubbles, _ = B.load_sheet(name)
    sheet = Sheet(page, frags)
    reg = ER.CACHE / "claude-sonnet-5-5" / f"{name}.json"
    if reg.exists():
        ER.inject(sheet.plant, json.load(open(reg)))
    GE.enrich(g, sheet, bubbles)
    g["text"] = [dict(text=f["text"], bbox=[round(v) for v in f["bbox"]]) for f in frags]   # graph_mech.sheet_text
    return canon(GE._js(g))


def api_graph(name, tmp):
    """The same sheet through the graph mode, from the parts the agent will hold."""
    from descgen import bench as B
    from descgen_lab import equip_register as ER
    from pidgraph.detect import detect_symbols
    from tag_pipeline import load_page
    run, ocr_file, _ = B.SHEETS[name]
    f_pdf, pg, rot = B.pdf_location(name)
    pdf = Path(f_pdf) if Path(f_pdf).is_absolute() else ROOT / f_pdf
    page = load_page(pdf, pg)
    if rot:
        page = page.rotate(rot, expand=True)
    raw = json.load(open(ROOT / ocr_file)).get(name) if ocr_file else None
    raw = raw if raw is not None else json.load(open(B.CACHE / f"{name}.json"))
    _, _, bubbles, _ = B.load_sheet(name)
    reg = ER.CACHE / "claude-sonnet-5-5" / f"{name}.json"
    png = tmp / "page.png"
    page.save(png)
    parts = dict(frags=raw, symbols=detect_symbols(name, page.convert("RGB"), bubbles))
    for k, v in parts.items():
        (tmp / f"{k}.json").write_text(json.dumps(v))
    t = time.time()
    out = call(dict(mode="graph", pdf_s3=f"file://{pdf}", page=pg, rotation=rot, image_s3=f"file://{png}",
                    out_key=f"file://{tmp}/graph", sheet=name, bubbles=bubbles,
                    register=json.load(open(reg)) if reg.exists() else [],
                    **{f"{k}_s3": f"file://{tmp}/{k}.json" for k in parts}))
    secs = time.time() - t
    return canon(json.load(open(out["graph_s3"][7:]))), out, secs, page


def diff(a, b):
    """Where two graphs differ, as counts (no drawing content)."""
    out = {}
    for k in sorted(set(a) | set(b)):
        if a.get(k) == b.get(k):
            continue
        if k == "nodes":
            ids = set(a[k]) | set(b[k])
            out[k] = dict(only_one_side=len(set(a[k]) ^ set(b[k])),
                          differing=sum(1 for i in ids if i in a[k] and i in b[k] and a[k][i] != b[k][i]),
                          fields=dict(Counter(f for i in ids if i in a[k] and i in b[k]
                                              for f in set(a[k][i]) | set(b[k][i]) if a[k][i].get(f) != b[k][i].get(f))))
        elif isinstance(a.get(k), list) and isinstance(b.get(k), list):
            out[k] = dict(lengths=[len(a[k]), len(b[k])], differing=sum(x != y for x, y in zip(a[k], b[k])))
        else:
            out[k] = "differs"
    return out


def reference_subset(g):
    """What run_batch's later steps (mech, stream, batch, final) leave untouched in a graph."""
    rel = sorted((json.dumps(r, sort_keys=True) for r in g.get("relations", []) if r["type"] in PIPELINE_RELATIONS))
    return dict(node_ids=sorted(g["nodes"]), runs=[{k: v for k, v in r.items()} for r in g["runs"]], relations=rel,
                arrows=g.get("arrows"), page_size=g["page_size"])


def check_crops(name, g, page, tmp):
    """Two crops cut as place_read and stream_read cut them, against the API's PNGs (pixel hashes)."""
    from PIL import Image
    MM = g["mm"]
    W, H = page.size
    inst = [n["bbox"] for k, n in g["nodes"].items() if k.startswith("I:")][:2]
    if not inst:
        return True, "no instruments"
    crops, want = [], {}
    for i, b in enumerate(inst):
        x0, y0 = max(0, b[0] - 30 * MM), max(0, b[1] - 30 * MM)
        x1, y1 = min(W, b[2] + 30 * MM), min(H, b[3] + 30 * MM)
        k = 2000 / max(x1 - x0, y1 - y0) if i == 0 else min(6 / MM, 2000 / max(x1 - x0, y1 - y0))
        img = page.convert("L").crop((round(x0), round(y0), round(x1), round(y1)))
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
        crops.append(dict(id=f"c{i}", box=[x0, y0, x1, y1], scale=k))
        want[f"c{i}"] = hashlib.md5(img.tobytes()).hexdigest()
    out = call(dict(mode="crops", image_s3=f"file://{tmp}/page.png", out_key=f"file://{tmp}/crops", crops=crops))
    got = {c["id"]: hashlib.md5(Image.open(c["s3"][7:]).tobytes()).hexdigest() for c in out["crops"]}
    return got == want, f"{len(crops)} crops"


def check_kinds():
    """is_raster (pypdfium2) against the registry's page_kind (pymupdf survey), on every registry page on disk."""
    import handler
    agree, disagree, missing, unreadable = Counter(), Counter(), 0, 0
    for r in csv.DictReader(open(ROOT / "pid_registry.csv")):
        f = ROOT / r["file"]
        if not r["page_kind"] or not f.exists():
            missing += 1
            continue
        want = r["page_kind"].startswith("raster")
        try:
            got = handler.is_raster(str(f), int(r["page"] or 0))
        except Exception:                                  # noqa: BLE001 - not a PDF pdfium opens
            unreadable += 1
            continue
        (agree if got == want else disagree)[r["page_kind"]] += 1
    print(f"page kind: {sum(agree.values())} agree, {sum(disagree.values())} disagree, {missing} not on disk, {unreadable} unreadable; "
          f"disagree by registry kind {dict(disagree)}")
    return not disagree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="*", default=[])
    ap.add_argument("--kinds", action="store_true")
    a = ap.parse_args()
    ok = True
    if a.kinds:
        ok &= check_kinds()
    for name in a.sheets:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            t = time.time()
            want = pipeline_graph(name)
            t_pipe = time.time() - t
            got, out, secs, page = api_graph(name, tmp)
            same = got == want
            print(f"{name[:12]}…: graph {'MATCH' if same else 'MISMATCH'} [{out['lines_from']}, text {out['text_source']}] "
                  f"nodes {len(got['nodes'])} runs {len(got['runs'])} relations {len(got.get('relations', []))} "
                  f"{out['bytes'] / 1e6:.2f} MB; api {secs:.0f}s (timing {out['timing_ms']}), pipeline {t_pipe:.0f}s")
            if not same:
                print(f"   differs: {diff(want, got)}")
            ok &= same
            ref = REFERENCE / f"{name}.graph.json"
            if ref.exists():
                r = reference_subset(json.load(open(ref)))
                g = reference_subset(got)
                print(f"   vs run_v4_test2: " + ", ".join(f"{k} {'same' if r[k] == g[k] else 'DIFFERS'}" for k in r))
            c_ok, c_note = check_crops(name, got, page, tmp)
            print(f"   crops: {c_note} -> {'MATCH' if c_ok else 'MISMATCH'}")
            ok &= c_ok
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
