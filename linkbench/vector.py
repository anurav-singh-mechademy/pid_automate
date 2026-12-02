"""Links from a CAD PDF's vector layer (EXP-014 arm V): exact line segments instead of pixels.

    .venv/bin/python -m linkbench.vector work/gem_LNGC_4441 LNGC_4441_p0
        -> linkbench_output/client/<sheet>/vector.links.json  (node ids = extraction item ids, routes in page px)

Rules (all distances in mm on the sheet; the page is read in rendered 300 dpi px):
  segments   every stroked line / curve (chord) / rectangle edge; white strokes (masks) dropped; the drawing frame
             dropped (straight runs >= 85 % of the page, or >= 50 % within 8 % of an edge); area boundaries dropped
             (a dashed straight run of 5+ pieces spanning >= 60 % of the page)
  symbols    the extraction's items (tees are line points, not symbols), box padded PAD_MM; segment parts inside a
             box are cut away, and the cut end is attached to that box; free ends within ATTACH_MM of a box attach too
  joins      ends within SNAP_MM are one point; an end lying on another segment's middle (within SNAP_MM) is a tee
             junction; two segments crossing mid-way are NOT joined (a crossing)
  dashes     short segments (<= DASH_MAX_MM) in a row are chained into one dashed line: collinear neighbours, and
             perpendicular neighbours whose rays meet just ahead (a corner), up to the sheet's dash gap x 1.6 (the gap
             measured per sheet); dots (zero-length strokes) of a dash-dot line sit in the gap and are skipped
  walk       from each symbol along lines through bends and junctions until other symbols are reached: one link per
             pair. From an instrument, the walk turns freely until its first junction (the tap on the pipe) and then
             only goes straight on, so a leader reaches the first symbol on each side of its tap, not the whole pipe
  kind       dashed route -> signal; solid with an instrument at one end -> leader; else process"""
import argparse
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "batch"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from linkbench import schema
from linkbench.client_gt import items, POINT_KINDS

OUT = ROOT / "linkbench_output" / "client"
DPI = 300
MM = DPI / 25.4
PAD_MM = 0.3
ATTACH_MM = 1.5
SNAP_MM = 0.35
DASH_MAX_MM = 12.0
STRAIGHT_DEG = 25
LEADER_MAX_MM = 40     # an instrument's leader / tap route is short; longer walks run through machine drawing


FILL_MAX_MM = 8.0      # filled closed shapes up to this size are kept as candidate arrowheads (want_fills)


def read_segments(pdf, page_index=0, want_fills=False):
    """[(x0, y0, x1, y1, width_mm)] in rendered page px (300 dpi, page /Rotate applied) and the page size.
    Read with PDFium (pypdfium2, permissive licence): every stroked path object, form XObjects entered with their
    matrices; Bezier curves become their chord, closed subpaths get their closing edge; fill-only and white strokes
    are dropped."""
    import ctypes
    import pypdfium2 as pdfium
    import pypdfium2.raw as R
    from pdftext import _display
    doc = pdfium.PdfDocument(str(pdf))
    page = doc[page_index]
    disp, (W, H) = _display(page)
    k = DPI / 72
    out, fills, rects = [], [], []

    def mat(obj):
        m = R.FS_MATRIX()
        R.FPDFPageObj_GetMatrix(obj, ctypes.byref(m))
        return (m.a, m.b, m.c, m.d, m.e, m.f)

    def mul(m1, m2):                                       # apply m1, then m2 (PDF row-vector convention)
        a, b, c, d, e, f = m1; A, B, C, D, E, F = m2
        return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)

    def path(obj, M):
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        R.FPDFPath_GetDrawMode(obj, ctypes.byref(fill), ctypes.byref(stroke))
        if want_fills and fill.value:
            fr, fg, fb, fa = (ctypes.c_uint() for _ in range(4))
            dark = (not R.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb),
                                                   ctypes.byref(fa)) or (fr.value + fg.value + fb.value < 300))
            n = R.FPDFPath_CountSegments(obj)
            if dark and 3 <= n <= 8:
                poly = []
                for i in range(n):
                    sg = R.FPDFPath_GetPathSegment(obj, i)
                    x, y = ctypes.c_float(), ctypes.c_float()
                    R.FPDFPathSegment_GetPoint(sg, ctypes.byref(x), ctypes.byref(y))
                    X, Y = x.value * M[0] + y.value * M[2] + M[4], x.value * M[1] + y.value * M[3] + M[5]
                    u, v = disp(X, Y)
                    poly.append((u * k, v * k))
                xs, ys = [q[0] for q in poly], [q[1] for q in poly]
                if max(xs) - min(xs) <= FILL_MAX_MM * MM and max(ys) - min(ys) <= FILL_MAX_MM * MM:
                    fills.append(poly)
        if not stroke.value:
            return
        r, g, b_, al = (ctypes.c_uint() for _ in range(4))
        if R.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b_), ctypes.byref(al)):
            if (r.value, g.value, b_.value) == (255, 255, 255) or al.value == 0:
                return
        wv = ctypes.c_float()
        R.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(wv))
        w = wv.value * math.sqrt(abs(M[0] * M[3] - M[1] * M[2])) / 72 * 25.4

        def pt(x, y):
            X, Y = x * M[0] + y * M[2] + M[4], x * M[1] + y * M[3] + M[5]
            u, v = disp(X, Y)
            return u * k, v * k
        n = R.FPDFPath_CountSegments(obj)
        first = len(out)
        cur = start = None
        bez = []
        for i in range(n):
            sg = R.FPDFPath_GetPathSegment(obj, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            R.FPDFPathSegment_GetPoint(sg, ctypes.byref(x), ctypes.byref(y))
            q = pt(x.value, y.value)
            t = R.FPDFPathSegment_GetType(sg)
            if t == R.FPDF_SEGMENT_MOVETO:
                cur = start = q; bez = []
            elif t == R.FPDF_SEGMENT_LINETO and cur is not None:
                out.append((cur[0], cur[1], q[0], q[1], w)); cur = q
            elif t == R.FPDF_SEGMENT_BEZIERTO and cur is not None:
                bez.append(q)
                if len(bez) == 3:                          # two control points, then the end point: keep the chord
                    out.append((cur[0], cur[1], q[0], q[1], w)); cur = q; bez = []
            if R.FPDFPathSegment_GetClose(sg) and cur is not None and start is not None and cur != start:
                out.append((cur[0], cur[1], start[0], start[1], w)); cur = start
        if want_fills and 3 <= len(out) - first <= 16:           # a closed shape drawn as one path (box, diamond,
            sg = out[first:]                                       # circle as chords): candidate box / symbol node
            xs = [v for a, b, c, d, _w in sg for v in (a, c)]; ys = [v for a, b, c, d, _w in sg for v in (b, d)]
            closed = math.hypot(sg[0][0] - sg[-1][2], sg[0][1] - sg[-1][3]) < 1.0
            if closed:
                rects.append((min(xs), min(ys), max(xs), max(ys)))

    def walk(get, count, M):
        for i in range(count):
            obj = get(i)
            t = R.FPDFPageObj_GetType(obj)
            Mo = mul(mat(obj), M)
            if t == R.FPDF_PAGEOBJ_PATH:
                path(obj, Mo)
            elif t == R.FPDF_PAGEOBJ_FORM:
                walk(lambda j, o=obj: R.FPDFFormObj_GetObject(o, j), R.FPDFFormObj_CountObjects(obj), Mo)

    walk(lambda i: R.FPDFPage_GetObject(page, i), R.FPDFPage_CountObjects(page), (1, 0, 0, 1, 0, 0))
    if want_fills:
        return out, (W * k, H * k), fills, rects
    return out, (W * k, H * k)


def _drop_frame(segs, W, H):
    keep = []
    for s in segs:
        x0, y0, x1, y1, _ = s
        L = math.hypot(x1 - x0, y1 - y0)
        horiz, vert = abs(y1 - y0) < 1, abs(x1 - x0) < 1
        if horiz and (L >= 0.85 * W or (L >= 0.5 * W and min(y0, H - y0) < 0.08 * H)):
            continue
        if vert and (L >= 0.85 * H or (L >= 0.5 * H and min(x0, W - x0) < 0.08 * W)):
            continue
        keep.append(s)
    return keep


def _drop_boundaries(segs, W, H):
    """Area / battery-limit boundaries: a dashed (5+ pieces) straight run spanning >= 60 % of the page width or
    height, all pieces on one line. Not a link; dropping it also lets lines crossing it chain straight through."""
    rows = defaultdict(list)
    for k, (x0, y0, x1, y1, w) in enumerate(segs):
        if abs(y1 - y0) < 0.5:
            rows[("h", round(y0))].append((min(x0, x1), max(x0, x1), k))
        elif abs(x1 - x0) < 0.5:
            rows[("v", round(x0))].append((min(y0, y1), max(y0, y1), k))
    drop = set()
    for (o, _), lst in rows.items():
        lst.sort()
        run = [lst[0]]
        for it in lst[1:] + [(1e18, 1e18, -1)]:
            if it[0] - run[-1][1] <= 15 * MM and it[2] >= 0:
                run.append(it); continue
            span = run[-1][1] - run[0][0]
            if len(run) >= 5 and span >= 0.6 * (W if o == "h" else H):
                drop.update(k for _, _, k in run)
            run = [it]
    return [s for k, s in enumerate(segs) if k not in drop]


TEXT_GROW_MM = 0.4      # text boxes grown by this much before dropping the strokes inside them


def _drop_text(segs, boxes):
    """Stroke-drawn text (AutoCAD SHX: each letter is line segments, e.g. 'PSLL5383', 'INST. PIPING'). Segments are
    grouped by shared ends (within SNAP_MM); a group is dropped only when every one of its segments lies inside a text
    box (both ends, box grown TEXT_GROW_MM). A letter is its own small group; a pipe piece under a label ('3/4"',
    a line number written along the pipe) is joined to pipe outside the box, so it stays. Boxes: the PDF's own text
    layer and SHX annotations (batch/pdftext.exact_frags), in rendered px. Returns (kept segments, dropped count)."""
    if not boxes or not segs:
        return segs, 0
    g = TEXT_GROW_MM * MM
    B = np.array([[b[0] - g, b[1] - g, b[2] + g, b[3] + g] for b in boxes], float)
    S = np.array([s[:4] for s in segs], float)
    n = len(segs)
    inside = np.zeros(n, bool)
    for x0, y0, x1, y1 in B:
        inside |= ((S[:, 0] >= x0) & (S[:, 0] <= x1) & (S[:, 1] >= y0) & (S[:, 1] <= y1)
                   & (S[:, 2] >= x0) & (S[:, 2] <= x1) & (S[:, 3] >= y0) & (S[:, 3] <= y1))
    uf = _UF(n)
    E = np.vstack([S[:, :2], S[:, 2:]])
    for i, j in cKDTree(E).query_pairs(SNAP_MM * MM):
        uf.u(i % n, j % n)
    bad = defaultdict(bool)
    for k in range(n):
        if not inside[k]:
            bad[uf.f(k)] = True                            # the group reaches outside text: keep all of it
    drop = np.array([inside[k] and not bad[uf.f(k)] for k in range(n)])
    return [s for s, d in zip(segs, drop) if not d], int(drop.sum())


def _clip(seg, boxes):
    """Parts of a segment outside every box: [(x0, y0, x1, y1, w, box_at_start, box_at_end)]."""
    x0, y0, x1, y1, w = seg
    dx, dy = x1 - x0, y1 - y0
    cuts = []                                   # (t_in, t_out, box)
    for bid, (a, b, c, d) in boxes:
        t0, t1 = 0.0, 1.0
        ok = True
        for p, q in ((-dx, x0 - a), (dx, c - x0), (-dy, y0 - b), (dy, d - y0)):
            if p == 0:
                if q < 0:
                    ok = False; break
            else:
                t = q / p
                if p < 0:
                    t0 = max(t0, t)
                else:
                    t1 = min(t1, t)
        if ok and t0 < t1:
            cuts.append((t0, t1, bid))
    if not cuts:
        return [(x0, y0, x1, y1, w, None, None)]
    cuts.sort()
    out, t, tb = [], 0.0, None
    for a, b, bid in cuts:
        if a > t + 1e-6:
            out.append((t, a, tb, bid))
        if b > t:
            t, tb = b, bid
    if t < 1 - 1e-6:
        out.append((t, 1.0, tb, None))
    return [(x0 + dx * a, y0 + dy * a, x0 + dx * b, y0 + dy * b, w, sa, sb) for a, b, sa, sb in out]


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def _dash_gap(segs):
    """Median gap between collinear neighbouring short segments (px), or None."""
    short = [s for s in segs if 0 < math.hypot(s[2] - s[0], s[3] - s[1]) <= DASH_MAX_MM * MM]
    if len(short) < 10:
        return None
    E, D = [], []
    for k, (x0, y0, x1, y1, *_r) in enumerate(short):
        L = math.hypot(x1 - x0, y1 - y0); u = ((x1 - x0) / L, (y1 - y0) / L)
        E += [(x0, y0), (x1, y1)]; D += [(k, -u[0], -u[1]), (k, u[0], u[1])]
    T = cKDTree(E)
    gaps = []
    for i, (p, (k, ux, uy)) in enumerate(zip(E, D)):
        best = None
        for j in T.query_ball_point(p, 4 * MM):
            k2, vx, vy = D[j]
            if k2 == k:
                continue
            gx, gy = E[j][0] - p[0], E[j][1] - p[1]; n = math.hypot(gx, gy)
            if n < 0.05 * MM or (gx * ux + gy * uy) / n < 0.97 or -(vx * ux + vy * uy) < 0.97:
                continue
            best = n if best is None else min(best, n)
        if best:
            gaps.append(best)
    if len(gaps) < 10:
        return None
    # Several dash styles can share a sheet (e.g. 0.8 mm and 1.6 mm gaps on SC62D1931). The median falls on the
    # commoner, shorter one and then chaining (x 1.6) misses the longer one. Take the widest strong peak instead:
    # 0.25 mm bins from 0.5 to 4 mm, peaks holding >= 10 % of those gaps; the result is the median inside that bin
    # +-0.25 mm. Below 0.5 mm are glyph and hatch remnants.
    g = np.array(gaps) / MM
    edges = np.arange(0.5, 4.0001, 0.25)
    h, _ = np.histogram(g, edges)
    strong = [i for i in range(len(h)) if h[i] >= 0.1 * h.sum()]
    if not strong:
        return float(np.median(gaps))
    i = max(strong)
    sel = g[(g >= edges[i] - 0.25) & (g <= edges[i + 1] + 0.25)]
    return float(np.median(sel)) * MM


def build(segs, nodes):
    """Line graph. Returns (pts, edges, adj, attach) where edges = [(a, b, style, polyline)]."""
    boxes = [(i, (b[0] - PAD_MM * MM, b[1] - PAD_MM * MM, b[2] + PAD_MM * MM, b[3] + PAD_MM * MM)) for i, _, b in nodes]
    parts = [p for s in segs for p in _clip(s, boxes)]
    parts = [p for p in parts if math.hypot(p[2] - p[0], p[3] - p[1]) > 0.02 * MM or True]
    gap = _dash_gap([p[:5] for p in parts])
    # end points, snapped
    P = []
    for p in parts:
        P += [(p[0], p[1]), (p[2], p[3])]
    P = np.array(P)
    uf = _UF(len(P))
    T = cKDTree(P)
    for i, j in T.query_pairs(SNAP_MM * MM):
        uf.u(i, j)
    # tee junctions: an end on another segment's middle -> split that segment there
    splits = defaultdict(list)                  # part index -> [(t, end index)]
    segarr = np.array([p[:4] for p in parts])
    mid = (segarr[:, :2] + segarr[:, 2:]) / 2
    half = np.hypot(segarr[:, 2] - segarr[:, 0], segarr[:, 3] - segarr[:, 1]) / 2
    TM = cKDTree(mid)
    for e, q in enumerate(P):
        k_self = e // 2
        for k in TM.query_ball_point(q, float(half.max()) + SNAP_MM * MM):
            if k == k_self or half[k] < SNAP_MM * MM:
                continue
            x0, y0, x1, y1 = segarr[k]
            dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
            t = ((q[0] - x0) * dx + (q[1] - y0) * dy) / L2
            if not (0.02 < t < 0.98):
                continue
            px_, py_ = x0 + t * dx, y0 + t * dy
            if math.hypot(q[0] - px_, q[1] - py_) <= SNAP_MM * MM:
                splits[k].append((t, e))
    roots = {}
    pts = []

    def node_of(e):
        r = uf.f(e)
        if r not in roots:
            roots[r] = len(pts); pts.append(tuple(P[r]))
        return roots[r]

    edges = []
    attach = defaultdict(set)
    end_dir = {}
    for k, p in enumerate(parts):
        a, b = node_of(2 * k), node_of(2 * k + 1)
        if p[5] is not None:
            attach[p[5]].add(a)
        if p[6] is not None:
            attach[p[6]].add(b)
        chain = [a] + [node_of(e) for t, e in sorted(splits.get(k, []))] + [b]
        L = math.hypot(p[2] - p[0], p[3] - p[1])
        st = "short" if L <= DASH_MAX_MM * MM else "solid"
        for u, v in zip(chain, chain[1:]):
            if u != v:
                edges.append([u, v, st, [pts[u], pts[v]], p[4]])
    adj = defaultdict(list)
    for k, (u, v, *_r) in enumerate(edges):
        adj[u].append((v, k)); adj[v].append((u, k))
    # dashes: chain free ends of short pieces (collinear, or around a corner) up to 1.6 x the sheet's dash gap
    n_dash = 0
    if gap:
        lim = max(1.0 * MM, min(4.0 * MM, 1.6 * gap))
        free = [n for n in adj if len(adj[n]) == 1]
        def outdir(n):
            m, k = adj[n][0]
            x, y = pts[n]; x2, y2 = pts[m]; L = math.hypot(x - x2, y - y2)
            return ((x - x2) / L, (y - y2) / L) if L > 0 else None
        elen = lambda k: math.hypot(edges[k][3][-1][0] - edges[k][3][0][0], edges[k][3][-1][1] - edges[k][3][0][1])
        info = [(n, outdir(n), edges[adj[n][0][1]][2] == "short", elen(adj[n][0][1])) for n in free]
        info = [i for i in info if i[1]]
        TF = cKDTree([pts[n] for n, _, _, _ in info])
        cand = []
        reach = max(lim, 6.0 * MM) * 3
        for i, (n, d, sh, ln) in enumerate(info):
            for j in TF.query_ball_point(pts[n], reach):
                if j <= i:
                    continue
                m, d2, sh2, ln2 = info[j]
                if not (sh or sh2):
                    continue
                # a pair may also be as far apart as 0.9 x its shorter dash (a sheet can mix dash styles)
                lim_p = max(lim, min(6.0 * MM, 0.9 * min(ln, ln2))) if (sh and sh2) else lim
                gx, gy = pts[m][0] - pts[n][0], pts[m][1] - pts[n][1]; g = math.hypot(gx, gy)
                if g < 1e-6:
                    continue
                c1 = (gx * d[0] + gy * d[1]) / g; c2 = -(gx * d2[0] + gy * d2[1]) / g
                # exactly in line (offset < 0.3 mm): a dashed line crossing another drops a dash, so allow 3 x
                off = abs(gx * d[1] - gy * d[0])
                if (sh and sh2) and off < 0.3 * MM and c1 > 0.99 and c2 > 0.99 and g <= 3 * lim_p:
                    cand.append((g, i, j, None))
                elif g <= lim_p and c1 > 0.94 and c2 > 0.94:
                    cand.append((g, i, j, None))
                elif abs(d[0] * d2[0] + d[1] * d2[1]) < 0.35:          # perpendicular: corner
                    A = np.array([[d[0], -d2[0]], [d[1], -d2[1]]])
                    try:
                        t, u = np.linalg.solve(A, [gx, gy])
                    except np.linalg.LinAlgError:
                        continue
                    if -0.3 * MM <= t <= lim_p and -0.3 * MM <= u <= lim_p:
                        cand.append((t + u, i, j, (pts[n][0] + t * d[0], pts[n][1] + t * d[1])))
        used = set()
        # straight-on joins first, then corners (a corner must not take an end its straight neighbour needs)
        for g, i, j, c in sorted(cand, key=lambda x: (x[3] is not None, x[0])):
            if i in used or j in used:
                continue
            used.update((i, j))
            u, v = info[i][0], info[j][0]
            poly = [pts[u]] + ([c] if c else []) + [pts[v]]
            edges.append([u, v, "gap", poly, 0]); k = len(edges) - 1
            adj[u].append((v, k)); adj[v].append((u, k)); n_dash += 1
        # straight ahead onto a line point: a dash end still free whose continuation already joins another line
        # (a dashed line crossing a solid one, its far half snapped onto it) joins the nearest point dead ahead
        TP = cKDTree(pts)
        for i, (n, d, sh, ln) in enumerate(info):
            if i in used or not sh:
                continue
            own = {m for m, _ in adj[n]} | {n}
            best = None
            for m in TP.query_ball_point(pts[n], 3 * lim):
                if m in own or m not in adj:
                    continue
                gx, gy = pts[m][0] - pts[n][0], pts[m][1] - pts[n][1]; g = math.hypot(gx, gy)
                if g < 1e-6 or (gx * d[0] + gy * d[1]) / g < 0.99 or abs(gx * d[1] - gy * d[0]) > 0.3 * MM:
                    continue
                if best is None or g < best[0]:
                    best = (g, m)
            if best:
                m = best[1]
                edges.append([n, m, "gap", [pts[n], pts[m]], 0]); k = len(edges) - 1
                adj[n].append((m, k)); adj[m].append((n, k)); n_dash += 1; used.add(i)
        # T into a dashed line: a dash end still free that lands in another dashed line's gap joins that line
        gaps_e = [k for k, e in enumerate(edges) if e[2] == "gap"]
        if gaps_e:
            GM = cKDTree([((edges[k][3][0][0] + edges[k][3][-1][0]) / 2, (edges[k][3][0][1] + edges[k][3][-1][1]) / 2)
                          for k in gaps_e])
            for i, (n, d, sh, ln) in enumerate(info):
                if i in used or not sh:
                    continue
                best = None
                for j in GM.query_ball_point(pts[n], lim):
                    k = gaps_e[j]
                    (ax, ay), (bx, by) = edges[k][3][0], edges[k][3][-1]
                    if n in edges[k][:2]:
                        continue
                    dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy or 1
                    t = max(0, min(1, ((pts[n][0] - ax) * dx + (pts[n][1] - ay) * dy) / L2))
                    dist = math.hypot(ax + t * dx - pts[n][0], ay + t * dy - pts[n][1])
                    if dist <= 0.6 * MM and (best is None or dist < best[0]):
                        best = (dist, edges[k][0] if t < 0.5 else edges[k][1])
                if best:
                    m = best[1]
                    edges.append([n, m, "gap", [pts[n], pts[m]], 0]); k = len(edges) - 1
                    adj[n].append((m, k)); adj[m].append((n, k)); n_dash += 1; used.add(i)
        # a short piece chained to at least one gap is a dash
        for e in edges:
            if e[2] == "short":
                e[2] = "dash" if any(edges[k][2] == "gap" for n in e[:2] for _, k in adj[n]) else "solid"
    for e in edges:
        if e[2] == "short":
            e[2] = "solid"
    # free ends near a box attach to it
    att = ATTACH_MM * MM + PAD_MM * MM
    free = [n for n in adj if len(adj[n]) == 1]
    if free:
        TF = cKDTree([pts[n] for n in free])
        for i, _, b in nodes:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            for j in TF.query_ball_point((cx, cy), math.hypot(b[2] - b[0], b[3] - b[1]) / 2 + att + (gap or 0)):
                x, y = pts[free[j]]
                d = math.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))
                dashed = any(edges[k][2] in ("dash", "gap") for _, k in adj[free[j]])
                if d <= att + (gap or 0 if dashed else 0):
                    attach[i].add(free[j])
    return pts, edges, adj, attach, dict(dash_gap_mm=round(gap / MM, 2) if gap else None, dash_joins=n_dash,
                                          segments=len(segs), parts=len(parts), points=len(pts), edges=len(edges))


def walk(pts, edges, adj, attach, nodes, instrument_kinds=("instrument",)):
    typ = {i: t for i, t, _ in nodes}
    owner = defaultdict(set)
    for i, ns in attach.items():
        for n in ns:
            owner[n].add(i)

    def heading(k, frm):
        poly = edges[k][3]
        if math.hypot(poly[0][0] - pts[frm][0], poly[0][1] - pts[frm][1]) > math.hypot(poly[-1][0] - pts[frm][0], poly[-1][1] - pts[frm][1]):
            poly = poly[::-1]
        a, b = poly[0], poly[1]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        return ((b[0] - a[0]) / L, (b[1] - a[1]) / L) if L else (0, 0)

    cos_s = math.cos(math.radians(STRAIGHT_DEG))
    out, seen = [], set()
    for s, starts in attach.items():
        leader = typ.get(s) in instrument_kinds
        # state: (node, tapped, incoming edge)
        dist, prev = {}, {}
        hq = []
        for n in starts:
            st = (n, False, None, False)
            dist[st] = 0; prev[st] = None
            heapq.heappush(hq, (0, n, False, None, False))
        found = {}
        while hq:
            d, a, tapped, kin, sig = heapq.heappop(hq)
            st = (a, tapped, kin, sig)
            if d > dist.get(st, 1e18):
                continue
            if leader and d > LEADER_MAX_MM * MM:
                # past leader length: only a dashed signal line may go on (decided by the edge taken)
                pass
            hit = owner.get(a, set()) - {s}
            if hit and a not in starts:
                for t in hit:
                    if t not in found or d < found[t][0]:
                        found[t] = (d, st)
                continue
            deg = len(adj[a])
            for b, k in adj[a]:
                if k == kin:
                    continue
                nt = tapped
                if leader and deg >= 3 and edges[k][2] == "solid":       # the tap rule is for solid leaders only
                    if not tapped:
                        nt = True                       # the tap: turn either way along the pipe
                    elif kin is not None:
                        hi = heading(kin, a); ho = heading(k, a)
                        if -(hi[0] * ho[0] + hi[1] * ho[1]) < cos_s:
                            continue                   # past the tap: straight on only
                L = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(edges[k][3], edges[k][3][1:]))
                nsig = sig or edges[k][2] in ("dash", "gap")
                ns = (b, nt, k, nsig)
                nd = d + L
                if leader and not nsig and nd > LEADER_MAX_MM * MM:
                    continue                           # a solid route from an instrument is a leader: keep it short
                if nd < dist.get(ns, 1e18):
                    dist[ns] = nd; prev[ns] = (st, k)
                    heapq.heappush(hq, (nd, b, nt, k, nsig))
        for t, (d, st) in found.items():
            key = frozenset((s, t))
            if key in seen:
                continue
            seen.add(key)
            ks, cur = [], st
            while prev.get(cur):
                cur, k = prev[cur][0], prev[cur][1]
                ks.append((cur[0], k))
            poly, sty = [], defaultdict(float)
            for frm, k in reversed(ks):
                e = edges[k]
                p = e[3] if math.hypot(e[3][0][0] - pts[frm][0], e[3][0][1] - pts[frm][1]) <= math.hypot(e[3][-1][0] - pts[frm][0], e[3][-1][1] - pts[frm][1]) else e[3][::-1]
                poly += [[round(x, 1), round(y, 1)] for x, y in p]
                sty[e[2]] += sum(math.hypot(q[0] - r[0], q[1] - r[1]) for r, q in zip(p, p[1:]))
            tot = sum(sty.values()) or 1
            style = "dashed" if (sty["dash"] + sty["gap"]) >= 0.4 * tot else "solid"
            kind = "signal" if style == "dashed" else \
                "leader" if (typ.get(s) in instrument_kinds or typ.get(t) in instrument_kinds) else "process"
            out.append({"from": s, "to": t, "kind": kind, "style": style, "direction": "unknown", "polyline": poly,
                        "confidence": 0.9, "source": "vector layer"})
    return out


def run(work, sheet, drop_text=True, out_name="vector.links.json"):
    work = Path(work)
    x = json.load(open(work / "extract" / "page_01.json"))
    man = json.load(open(work / "manifest.json"))
    pdf = ROOT / man["source_pdf"] if not Path(man["source_pdf"]).is_absolute() else Path(man["source_pdf"])
    segs, (W, H) = read_segments(pdf, int(man.get("page_index", 0)))
    segs = _drop_boundaries(_drop_frame(segs, W, H), W, H)
    n_text = 0
    if drop_text:
        from pdftext import exact_frags
        frags, _src = exact_frags(pdf, int(man.get("page_index", 0)))
        segs, n_text = _drop_text(segs, [f["bbox"] for f in frags or []])
    it = items(x)
    nodes = [(i, v["kind"], [v["bbox"][0] * W, v["bbox"][1] * H, v["bbox"][2] * W, v["bbox"][3] * H])
             for i, v in it.items() if v.get("bbox") and v["cls"] not in POINT_KINDS]
    pts, edges, adj, attach, info = build(segs, nodes)
    links = walk(pts, edges, adj, attach, nodes)
    info["text_segments_dropped"] = n_text
    out = OUT / sheet / out_name
    schema.write(out, sheet=sheet, method="vector", symbols="given", scale=1.0,
                 nodes=[dict(id=n, type=t, bbox=[round(v, 1) for v in b]) for n, t, b in nodes], links=links,
                 page_size=[W, H])
    from collections import Counter
    print(f"{len(links)} links {dict(Counter(l['kind'] for l in links))} -> {out}; {json.dumps(info)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("sheet")
    ap.add_argument("--keep-text", action="store_true", help="do not drop stroke-drawn text")
    ap.add_argument("--out", default="vector.links.json")
    a = ap.parse_args()
    run(a.work, a.sheet, drop_text=not a.keep_text, out_name=a.out)
