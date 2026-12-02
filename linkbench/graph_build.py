"""Sheet graph for the design: nodes from the previous stage, pipe runs from the drawing, direction on runs.

    .venv/bin/python -m linkbench.graph_build --set dev2            # descgen sheets (vector pages)
    .venv/bin/python -m linkbench.graph_build --sheets SC62D1805_p0
        -> linkbench_output/graph/<sheet>.graph.json

Graph (schema pidgraph/2), all coordinates in descgen's page px (300 dpi, ledger rotation applied):
  nodes   instruments   I:<tag>    phase-1 bubbles (tag CSV)
          symbols       S:<k>      RF-DETR detections (valves, fittings, unmatched bubbles; pidgraph/detect.py)
          equipment     E:<k>      Claude equipment register (descgen_lab/equip_register.py cache) + descgen's own
                                   equipment items, de-duplicated by overlap
          connectors    C:<k>      descgen's off-page connectors, with flow in / out from FROM / TO text
  runs    one connected piece of drawn line (pipe, signal or leader) after cutting at every node box: its member
          nodes and where each attaches, its line geometry (points + edges with style), arrows on it.
          A valve has a run on each side. An instrument's leader that taps a pipe makes it a member of that run.
  links   derived: every pair of members of a run (kept for the link scorers; runs are the stored truth)

Direction: arrowheads read from the PDF (small filled shapes, grouped; tip = the narrow end) and RF-DETR flow
arrows, placed on the nearest run edge within ARROW_ON_MM, give a sign per edge; connectors give flow in / out at
their end of the run. `flow(run, a, b)` sums the signs along the path a -> b in the run.
Runs come from the vector reader on vector pages and from the page image on raster pages (scans: raster_segments,
horizontal / vertical strokes; no PDF arrows, so direction comes from connectors only); run["source"] says which.
Claude nets can be merged in later (same run shape)."""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "batch"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import linkbench.vector as V

OUT = ROOT / "linkbench_output" / "graph"
MM = V.MM                          # px per mm at 300 dpi
ARROW_ON_MM = 1.5                  # an arrow belongs to a run edge this close to its centre
ARROW_JOIN_MM = 0.6                # filled pieces this close form one arrowhead
ARROW_SIZE_MM = (1.2, 8.0)         # an arrowhead's long side
BOX_MIN_MM = 15.0                  # a labelled closed shape at least this big each way can be a box node
SYMBOL_MM = (4.0, 15.0)            # ... between these sizes (long side) it is an undetected symbol node
BOX_MAX_SHARE = 0.6                # ... and smaller than this share of the page (not the frame / border)
EQUIP_SAME = 0.5                   # register box overlapping a descgen item / another entry by this share = same
RASTER_WHITEOUT = False            # raster pages: white out OCR boxes before reading strokes (off: cuts pipes under
                                   # labels; V._drop_text removes the letters; checked on 3 vector sheets)
RASTER_MIN_MM = 2.0                # ... shortest stroke read as a line piece (1.2 mm: lower recall, same precision)
RASTER_MAX_W_MM = 1.5              # ... thickest (a filled shape or a blob is not a line)
RASTER_DASHED_MAX = 15             # ... a dashed run touching more nodes is dash chaining across a crowded panel: dropped


# ---------------------------------------------------------------- geometry helpers
def _rot_pt(x, y, rot, W, H):
    """Point after PIL image.rotate(rot, expand=True) (counter-clockwise) of a W x H image."""
    if rot == 90:
        return y, W - x
    if rot == 180:
        return W - x, H - y
    if rot == 270:
        return H - y, x
    return x, y


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    sa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1])); sb = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / min(sa, sb)


def _seg_dist(p, a, b):
    ax, ay = a; bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy or 1e-9
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(ax + t * dx - p[0], ay + t * dy - p[1])


# ---------------------------------------------------------------- arrows
def arrows_from_fills(fills):
    """Small filled shapes -> arrowheads [dict(at, dir (unit), size_mm)]. Pieces within ARROW_JOIN_MM are one
    arrowhead (CAD exports often fill a head with several stripes); the tip is the end where the shape is narrow."""
    if not fills:
        return []
    cen = np.array([np.mean(f, axis=0) for f in fills])
    uf = V._UF(len(fills))
    pts, owner = [], []
    for k, f in enumerate(fills):
        pts += list(f); owner += [k] * len(f)
    T = cKDTree(pts)
    for i, j in T.query_pairs(ARROW_JOIN_MM * MM):
        uf.u(owner[i], owner[j])
    groups = defaultdict(list)
    for k in range(len(fills)):
        groups[uf.f(k)].append(k)
    out = []
    for ks in groups.values():
        P = np.array([q for k in ks for q in fills[k]], float)
        ext = P.max(0) - P.min(0)
        size = float(max(ext)) / MM
        if not (ARROW_SIZE_MM[0] <= size <= ARROW_SIZE_MM[1]):
            continue
        c = P.mean(0)
        u, s, vt = np.linalg.svd(P - c, full_matrices=False)
        ax = vt[0]
        if s[0] < 1.3 * (s[1] if len(s) > 1 else 0):         # not elongated: a dot, not an arrowhead
            continue
        t = (P - c) @ ax
        w = (P - c) @ np.array([-ax[1], ax[0]])
        lo, hi = t <= np.percentile(t, 25), t >= np.percentile(t, 75)
        if not lo.any() or not hi.any():
            continue
        wlo, whi = np.ptp(w[lo]), np.ptp(w[hi])
        if abs(wlo - whi) < 0.15 * max(wlo, whi, 1e-9):       # both ends equally wide: not a head
            continue
        d = ax if whi < wlo else -ax                          # point toward the narrow end
        out.append(dict(at=[float(c[0]), float(c[1])], dir=[float(d[0]), float(d[1])], size_mm=round(size, 2),
                        source="pdf fill"))
    return out


# ---------------------------------------------------------------- inputs for a descgen sheet
def sheet_inputs(name):
    """Page, nodes and PDF location for a descgen bench sheet."""
    from descgen import bench as B
    from pidgraph.detect import detect_symbols
    from descgen_lab import equip_register as ER
    page, frags, bubbles, _ref = B.load_sheet(name)
    f_pdf, pg, rot = B.pdf_location(name)
    f = ER.CACHE / "claude-sonnet-5-5" / f"{name}.json"
    pdf = Path(f_pdf)
    return inputs_from(name, page, frags, bubbles, detect_symbols(name, page.convert("RGB"), bubbles),
                       json.load(open(f)) if f.exists() else [], pdf if pdf.is_absolute() else ROOT / pdf,
                       int(pg), int(rot or 0))


def inputs_from(name, page, frags, bubbles, dets, register, pdf, page_index, rotation):
    """The graph's inputs from explicit parts (the bench, or the ocr function's graph mode): the page (rotated), its
    text (OCR merged with the PDF's own), bubbles {tag: bbox}, RF-DETR symbols (pidgraph/detect.py rows), the
    equipment register (equip_register rows), the PDF path, page index and rotation. inp["sheet"] is the descgen
    Sheet built here, plant without the register, for enrich to reuse."""
    from descgen.sheet import Sheet
    from descgen_lab import equip_register as ER
    W, H = page.size
    nodes = {}
    for t, b in sorted(bubbles.items()):
        nodes[f"I:{t}"] = dict(kind="instrument", tag=t, bbox=[float(v) for v in b], source="phase-1 bubble")
    arrows_rf = []
    k = 0
    for d in dets:
        b = d["bbox"]
        if d["group"] == "arrow":
            arrows_rf.append(dict(bbox=b, conf=d["conf"]))
            continue
        if any(_overlap(b, n["bbox"]) > 0.5 for n in nodes.values() if n["kind"] == "instrument"):
            continue                                       # the bubble itself
        nodes[f"S:{k}"] = dict(kind="instrument" if d["group"] == "bubble" else d["group"], cls=d["cls"],
                               bbox=b, conf=round(d["conf"], 3), source="RF-DETR")
        k += 1
    sheet = Sheet(page, frags)
    P = sheet.plant
    eq = []
    for it in P.items:
        if it.get("tag"):
            eq.append(dict(tag=it["tag"], name=" ".join(it.get("words") or []) or None, bbox=list(it["bbox"]),
                           source="descgen plant"))
    for e in register:
        b = e["box"]
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        if any(_overlap(b, x["bbox"]) > EQUIP_SAME for x in eq):
            continue
        nm = " ".join(ER.name_words(e.get("name"), e.get("tag"))) or None
        eq.append(dict(tag=e.get("tag"), name=nm, kind=e.get("kind"), bbox=list(b), source="equipment register"))
    for j, e in enumerate(eq):
        nodes[f"E:{j}"] = dict(e, kind="equipment", equip_kind=e.get("kind"))
    for j, c in enumerate(P.connectors):
        nodes[f"C:{j}"] = dict(kind="connector", flow=c.get("flow"), text=c.get("text"),
                               names=c.get("names"), tags=c.get("tags"), bbox=list(c["anchor"]), source="descgen plant")
    return dict(name=name, page=page, size=(W, H), frags=frags, nodes=nodes, arrows_rf=arrows_rf, pdf=pdf,
                page_index=page_index, rotation=rotation, sheet=sheet)


# ---------------------------------------------------------------- box nodes
def add_box_nodes(inp, rects, frags):
    """A rectangle drawn as one path, with text inside and no other node inside (a DCS interface box, a panel, a
    junction box, a package drawn as a box) becomes a node B:<k>, so lines ending on it end there instead of
    running round its outline as one pipe (60 instruments wired to a DCS box made one 62-member run)."""
    W, H = inp["size"]
    nodes = inp["nodes"]
    seen = []
    k = 0
    for r in sorted(set(tuple(round(v) for v in r) for r in rects), key=lambda r: (r[2] - r[0]) * (r[3] - r[1])):
        w, h = r[2] - r[0], r[3] - r[1]
        small = SYMBOL_MM[0] * MM <= max(w, h) < BOX_MIN_MM * MM and min(w, h) >= 0.5 * max(w, h)
        if not small and (w < BOX_MIN_MM * MM or h < BOX_MIN_MM * MM or w * h > BOX_MAX_SHARE * W * H):
            continue
        inside = lambda b: r[0] <= b[0] and r[1] <= b[1] and b[2] <= r[2] and b[3] <= r[3]
        text = [f["text"] for f in frags if inside(f["bbox"])]
        if small and any(_overlap(r, n["bbox"]) > 0.3 for n in nodes.values()):
            continue                                       # already a node (a detected bubble or valve)
        if not text:
            continue
        within = [n for n in nodes.values() if n["kind"] not in ("equipment", "box") and
                  r[0] < (n["bbox"][0] + n["bbox"][2]) / 2 < r[2] and r[1] < (n["bbox"][1] + n["bbox"][3]) / 2 < r[3]]
        if any(n["kind"] == "instrument" for n in within) or len(within) > 2:
            continue                                       # a package / area outline around symbols, not a box
        if any(_overlap(r, n["bbox"]) > EQUIP_SAME for n in nodes.values() if n["kind"] == "equipment") or \
                any(_overlap(r, s) > 0.9 for s in seen):
            continue
        nodes[f"B:{k}"] = dict(kind="symbol" if small else "box", text=" ".join(text)[:200],
                               bbox=[float(v) for v in r], source="vector closed shape with text")
        seen.append(r); k += 1
    return k


# ---------------------------------------------------------------- vector runs
def enclosures(nodes):
    """Outlines with no name, no tag and no equipment kind that hold instrument bubbles (an RTD termination box, a
    panel frame drawn around bubbles): not a destination, and cutting the lines inside them would cut the bubbles off.
    They are left out of the line cutting; the node stays in the graph."""
    inst = [n["bbox"] for n in nodes.values() if n["kind"] == "instrument"]
    out = set()
    for k, n in nodes.items():
        if n["kind"] != "equipment" or n.get("tag") or n.get("name") or n.get("equip_kind") not in (None, "other"):
            continue
        x0, y0, x1, y1 = n["bbox"]
        if any(x0 <= b[0] and y0 <= b[1] and b[2] <= x1 and b[3] <= y1 for b in inst):
            n["enclosure"] = True
            out.add(k)
    return out


def raster_segments(inp):
    """Line segments read from the page image, for pages with no vector layer (scans): [(x0, y0, x1, y1, width_mm)]
    in the same rendered px as V.read_segments, so the same line graph (dashes chained, cut at node boxes) is built.
    Ink = pixels darker than descgen's INK. OCR text boxes are whited out first (shrunk, as descgen's pipe reader
    does: a label's box often grazes its line). Each horizontal / vertical stroke at least RASTER_MIN_MM long (a
    dash is kept) and at most RASTER_MAX_W_MM thick (filled shapes are not lines) becomes one segment along its
    centre. Diagonal lines are not read."""
    import cv2
    from descgen.sheet import INK
    ink = (np.asarray(inp["page"].convert("L")) < INK).astype(np.uint8)
    for f in (inp["frags"] if RASTER_WHITEOUT else []):
        x0, y0, x1, y1 = (int(v) for v in f["bbox"])
        if x1 - x0 > (y1 - y0) * (len(f["text"]) + 1):
            continue                     # a box far wider than its characters: OCR read a symbol as text
        m = max(2, int(0.2 * (y1 - y0)))
        ink[y0 + m:y1 - m, x0 + m:x1 - m] = 0
    L = max(3, int(RASTER_MIN_MM * MM))
    H, W = ink.shape
    out = []
    for o, ker in (("h", np.ones((1, L), np.uint8)), ("v", np.ones((L, 1), np.uint8))):
        m = cv2.morphologyEx(ink, cv2.MORPH_OPEN, ker)
        n, _lab, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i, :4])
            along, across = (w, h) if o == "h" else (h, w)
            if across > RASTER_MAX_W_MM * MM or along > 0.9 * (W if o == "h" else H):
                continue
            if o == "h":
                out.append((float(x), y + h / 2, float(x + w - 1), y + h / 2, across / MM))
            else:
                out.append((x + w / 2, float(y), x + w / 2, float(y + h - 1), across / MM))
    return out


def vector_runs(inp, raster=False):
    """Vector line graph cut at every node box -> runs (connected pieces with >= 2 member nodes) and PDF arrows.
    raster: the segments come from the page image (raster_segments), no PDF arrows or rectangles."""
    from pdftext import exact_frags
    if raster:
        W, H = inp["size"]
        segs = V._drop_boundaries(V._drop_frame(raster_segments(inp), W, H), W, H)
        add_box_nodes(inp, [], inp["frags"])
        segs, n_text = V._drop_text(segs, [f["bbox"] for f in inp["frags"]])
        encl = enclosures(inp["nodes"])
        nodes = [(i, n["kind"], n["bbox"]) for i, n in inp["nodes"].items() if i not in encl]
        pts, edges, adj, attach, info = V.build(segs, nodes)
        info.update(enclosures=sorted(encl), text_segments_dropped=n_text, text_source="OCR", lines_from="raster")
        return _runs_from(pts, edges, attach, info, fills=[], W=W, H=H)
    segs, (Wp, Hp), fills, rects = V.read_segments(inp["pdf"], inp["page_index"], want_fills=True)
    rot = inp["rotation"]
    if rot:
        segs = [(*_rot_pt(a, b, rot, Wp, Hp), *_rot_pt(c, d, rot, Wp, Hp), w) for a, b, c, d, w in segs]
        fills = [[_rot_pt(x, y, rot, Wp, Hp) for x, y in f] for f in fills]
        rr = []
        for x0, y0, x1, y1 in rects:
            (a, b), (c, d) = _rot_pt(x0, y0, rot, Wp, Hp), _rot_pt(x1, y1, rot, Wp, Hp)
            rr.append((min(a, c), min(b, d), max(a, c), max(b, d)))
        rects = rr
    W, H = inp["size"]
    segs = V._drop_boundaries(V._drop_frame(segs, W, H), W, H)
    fr, _src = exact_frags(inp["pdf"], inp["page_index"], autorot=rot)
    fr = fr or []
    boxes = [f["bbox"] for f in fr] or [f["bbox"] for f in inp["frags"]]
    add_box_nodes(inp, rects, fr or inp["frags"])
    segs, n_text = V._drop_text(segs, boxes)
    encl = enclosures(inp["nodes"])
    nodes = [(i, n["kind"], n["bbox"]) for i, n in inp["nodes"].items() if i not in encl]
    pts, edges, adj, attach, info = V.build(segs, nodes)
    info.update(enclosures=sorted(encl))
    info.update(text_segments_dropped=n_text, text_source=_src, lines_from="vector")
    return _runs_from(pts, edges, attach, info, fills, W, H)


def _runs_from(pts, edges, attach, info, fills, W, H):
    """Connected pieces of the line graph with >= 2 member nodes -> runs; arrows from the PDF's filled shapes."""
    src = info.get("lines_from", "vector")
    uf = V._UF(len(pts))
    for u, v, *_r in edges:
        uf.u(u, v)
    comp_edges = defaultdict(list)
    for k, (u, v, *_r) in enumerate(edges):
        comp_edges[uf.f(u)].append(k)
    members = defaultdict(lambda: defaultdict(list))        # comp -> node -> [point ids]
    for nid, ps in attach.items():
        for q in ps:
            members[uf.f(q)][nid].append(q)
    runs = []
    for c, ks in comp_edges.items():
        mem = members.get(c, {})
        if len(mem) < 2:
            continue
        used = sorted({x for k in ks for x in edges[k][:2]})
        idx = {q: i for i, q in enumerate(used)}
        L = {"dash": 0.0, "gap": 0.0, "solid": 0.0}
        E = []
        for k in ks:
            u, v, st, poly, *_r = edges[k]
            ln = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(poly, poly[1:]))
            L[st] = L.get(st, 0) + ln
            E.append([idx[u], idx[v], st])
        dashed = (L["dash"] + L["gap"]) > 0.5 * sum(L.values())
        if src == "raster" and dashed and len(mem) > RASTER_DASHED_MAX:
            info["raster_dashed_dropped"] = info.get("raster_dashed_dropped", 0) + 1
            continue
        runs.append(dict(members=sorted(mem), attach={n: [idx[q] for q in qs] for n, qs in mem.items()},
                         pts=[[round(pts[q][0], 1), round(pts[q][1], 1)] for q in used], edges=E,
                         style="dashed" if dashed else "solid", length_mm=round(sum(L.values()) / MM, 1),
                         source=src))
    return runs, arrows_from_fills(fills), info


# ---------------------------------------------------------------- direction
def place_arrows(runs, arrows):
    """Each arrow onto the nearest run edge (<= ARROW_ON_MM): run["arrows"] = [dict(edge, sign, at)], sign +1 when
    the arrow points from the edge's first point to its second."""
    segs = []
    for r, run in enumerate(runs):
        run["arrows"] = []
        for e, (u, v, _s) in enumerate(run["edges"]):
            segs.append((r, e, run["pts"][u], run["pts"][v]))
    if not segs:
        return 0
    mids = cKDTree([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for _, _, a, b in segs])
    half = max(math.hypot(b[0] - a[0], b[1] - a[1]) for _, _, a, b in segs) / 2
    placed = 0
    for ar in arrows:
        best = None
        for j in mids.query_ball_point(ar["at"], half + ARROW_ON_MM * MM):
            r, e, a, b = segs[j]
            d = _seg_dist(ar["at"], a, b)
            if d <= ARROW_ON_MM * MM and (best is None or d < best[0]):
                best = (d, r, e, a, b)
        if not best:
            continue
        _, r, e, a, b = best
        ex, ey = b[0] - a[0], b[1] - a[1]
        dot = ex * ar["dir"][0] + ey * ar["dir"][1]
        L = math.hypot(ex, ey) or 1
        if abs(dot) / L < 0.7:                              # arrow not along this edge
            continue
        runs[r]["arrows"].append(dict(edge=e, sign=1 if dot > 0 else -1, at=[round(v, 1) for v in ar["at"]],
                                      source=ar.get("source", "")))
        placed += 1
    return placed


def _path(run, a, b):
    """Edges on the path from node a's attachment to node b's, as [(edge, +1 if walked u->v else -1)]."""
    adj = defaultdict(list)
    for e, (u, v, _s) in enumerate(run["edges"]):
        adj[u].append((v, e, 1)); adj[v].append((u, e, -1))
    src, dst = set(run["attach"][a]), set(run["attach"][b])
    prev = {s: None for s in src}
    q = deque(src)
    while q:
        x = q.popleft()
        if x in dst:
            out = []
            while prev[x] is not None:
                y, e, sg = prev[x]
                out.append((e, sg)); x = y
            return out[::-1]
        for y, e, sg in adj[x]:
            if y not in prev:
                prev[y] = (x, e, sg); q.append(y)
    return None


def flow(graph, run_id, a, b):
    """+1: flow goes a -> b along the run; -1: b -> a; 0: no evidence or conflicting. Evidence: arrows on the path,
    then connectors in the run (flow in at a FROM connector, out at a TO connector)."""
    run = graph["runs"][run_id]
    path = _path(run, a, b)
    if path is None:
        return 0, "no path"
    on = {(x["edge"]): x["sign"] for x in run.get("arrows", [])}
    votes = [sg * on[e] for e, sg in path if e in on]
    if votes:
        s = sum(votes)
        return (1 if s > 0 else -1 if s < 0 else 0), f"{len(votes)} arrow(s) on the path"
    # an end where flow enters (FROM connector, or propagated through an in-line valve) or leaves the run
    for n, way, why in run.get("ends", []):
        if n in (a, b):
            if way == "in":
                return (1 if n == a else -1), why
            return (1 if n == b else -1), why
        pa, pb = _path(run, n, a), _path(run, n, b)
        if pa is None or pb is None:
            continue
        near_a = len(pa) < len(pb)            # from an inlet the flow runs outward: the nearer member is upstream
        s = (1 if near_a else -1) * (1 if way == "in" else -1)
        return s, why
    return 0, "undecided"


INLINE = ("valve", "fitting", "other", "symbol")


def propagate(graph, rounds=20):
    """Ends of runs where flow enters / leaves: FROM / TO connectors; members the arrows show flow leaving from or
    arriving at; then through every in-line node joining exactly two process runs (flow leaving run 1 at a valve
    enters run 2 there), repeated until nothing changes. run["ends"] = [(node, "in"|"out", why)]."""
    nodes, runs = graph["nodes"], graph["runs"]
    proc = [r for r in runs if r["kind"] == "process"]
    for r in runs:
        r["ends"] = []
    for r in proc:
        for n in r["members"]:
            if nodes[n]["kind"] == "connector" and nodes[n].get("flow") in ("in", "out"):
                r["ends"].append((n, nodes[n]["flow"], f"connector {n} ({nodes[n]['flow']})"))
        if r.get("arrows"):
            for n in r["members"]:
                if nodes[n]["kind"] not in INLINE + ("equipment", "box"):
                    continue
                votes = []
                for o in r["members"]:
                    if o == n:
                        continue
                    path = _path(r, n, o)
                    if not path:
                        continue
                    on = {x["edge"]: x["sign"] for x in r["arrows"]}
                    v = sum(sg * on[e] for e, sg in path if e in on)
                    if v:
                        votes.append(1 if v > 0 else -1)
                if votes and abs(sum(votes)) == len(votes):    # every arrowed path agrees
                    r["ends"].append((n, "in" if votes[0] > 0 else "out", "arrows on the run"))
    by_node = defaultdict(list)
    for r in proc:
        for n in r["members"]:
            by_node[n].append(r)
    for _ in range(rounds):
        changed = False
        for n, rs in by_node.items():
            if len(rs) != 2 or nodes[n]["kind"] not in INLINE:
                continue
            for a, b in ((rs[0], rs[1]), (rs[1], rs[0])):
                ea = [w for m, w, _ in a["ends"] if m == n]
                if not ea or any(m == n for m, _, _ in b["ends"]):
                    continue
                if len(set(ea)) == 1:
                    b["ends"].append((n, "in" if ea[0] == "out" else "out", f"through {n} from run {a['id']}"))
                    changed = True
            # a run with exactly one end known and no arrows passes it on: an inlet makes every other in-line
            # member with one more run an outlet
        for r in proc:
            if r.get("arrows") or len(r["ends"]) != 1 or r["ends"][0][1] != "in":
                continue
            src = r["ends"][0][0]
            for n in r["members"]:
                if n != src and nodes[n]["kind"] in INLINE and len(by_node[n]) == 2 and \
                        not any(m == n for m, _, _ in r["ends"]):
                    r["ends"].append((n, "out", f"downstream of {src} in run {r['id']}"))
                    changed = True
        if not changed:
            break
    return sum(1 for r in proc if r["ends"] or r.get("arrows"))


# ---------------------------------------------------------------- build
def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o).__name__)


def is_raster(name):
    """The registry marks the page raster (a scan, with or without an OCR text layer): no vector lines to read."""
    reg = {r["pid_id"]: r for r in csv.DictReader(open(ROOT / "pid_registry.csv"))}
    return reg.get(name, {}).get("page_kind", "").startswith("raster")


def build(name, raster=None):
    g = graph_of(sheet_inputs(name), is_raster(name) if raster is None else raster)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(g, open(OUT / f"{name}.graph.json", "w"), default=_jsonable)
    return g


def graph_of(inp, raster):
    """The sheet graph (pidgraph/2) from inputs_from / sheet_inputs."""
    name = inp["name"]
    runs, arrows, info = vector_runs(inp, raster=raster)
    # RF-DETR flow arrows: direction from the box's long axis is ambiguous, so only PDF arrows are used for now;
    # RF-DETR arrows are kept as evidence that a run should have one
    placed = place_arrows(runs, arrows)
    for k, r in enumerate(runs):
        r["id"] = k
        kinds = {inp["nodes"][n]["kind"] for n in r["members"]}
        r["kind"] = "signal" if r["style"] == "dashed" else ("leader" if kinds <= {"instrument"} and
                                                              len(r["members"]) == 2 else "process")
    g0 = dict(nodes=inp["nodes"], runs=runs)
    n_dir = propagate(g0)
    links = []
    for r in runs:
        ms = r["members"]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                links.append(dict(**{"from": ms[i], "to": ms[j]}, run=r["id"], kind=r["kind"], style=r["style"]))
    g = dict(schema="pidgraph/2", sheet=name, page_size=list(inp["size"]), mm=MM, nodes=inp["nodes"], runs=runs,
             links=links, arrows=arrows, arrows_rf=inp["arrows_rf"],
             info=dict(**info, runs=len(runs), arrows=len(arrows), arrows_placed=placed,
                       runs_with_arrow=sum(1 for r in runs if r["arrows"]), runs_with_direction=n_dir,
                       nodes={k: sum(1 for n in inp["nodes"].values() if n["kind"] == k)
                              for k in sorted({n["kind"] for n in inp["nodes"].values()})}))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set"); ap.add_argument("--sheets", nargs="*")
    ap.add_argument("--vector-only", action="store_true", help="skip pages the registry marks raster")
    ap.add_argument("--raster", action="store_true", help="read lines from the page image even on vector pages (check)")
    ap.add_argument("--out", help="graph folder (default linkbench_output/graph)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    from descgen import bench as B
    names = a.sheets or B.SETS[a.set]
    reg = {r["pid_id"]: r for r in csv.DictReader(open(ROOT / "pid_registry.csv"))}
    for n in names:
        if a.vector_only and reg.get(n, {}).get("page_kind", "").startswith("raster"):
            print(f"{n}: raster page, skipped (no vector layer)", flush=True)
            continue
        try:
            g = build(n, raster=True if a.raster else None)
        except Exception as e:                            # noqa: BLE001 - one bad sheet does not stop the set
            print(f"{n}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        i = g["info"]
        print(f"{n}: [{i.get('lines_from', 'vector')}] nodes {i['nodes']} | runs {i['runs']} | links {len(g['links'])} | arrows {i['arrows']} placed "
              f"{i['arrows_placed']} on {i['runs_with_arrow']} runs | text dropped {i['text_segments_dropped']}",
              flush=True)


if __name__ == "__main__":
    main()
