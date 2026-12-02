"""Equipment register from the graph-creation side: one Claude call per sheet lists the equipment drawn (tag as
printed, name as printed, outline box). descgen's plant reads equipment only from labels that match its house tag
pattern and from data boxes, so on many sheets the machine an instrument sits on is not an object at all (a vendor's
'221-FA', a compressor drawn with its name but no data box). Injected entries become ordinary descgen objects:
names (tag -> words), labels (so outlines and regions resolve to them), items (outline boxes, also link-reader
symbols) and ownership targets. descgen's own walk, and the link-graph walk (graphlink.py), then reach them.

Input to the call: the page at ~2000 px (shapes) + the OCR text lines with their boxes in that image's px (exact
spelling), the drawing body only. Output: [{tag, name, kind, box}]. Cached per sheet:
    descgen_lab/cache/equip/<model>/<sheet>.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "batch"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CACHE = ROOT / "descgen_lab" / "cache" / "equip"
LONG_PX = 2000

SYSTEM = """You read engineering drawings (P&IDs). List every piece of process equipment drawn on this sheet: vessels,
drums, columns, tanks, heat exchangers and coolers, compressors, pumps, motors and other drivers, filters, strainers,
separators, scrubbers, heaters, skids and packages drawn as a shape. Do not list valves, instruments, pipe fittings,
off-page connectors, the title block, notes or tables.

For each one give:
- tag: the equipment tag exactly as printed next to or inside it (e.g. 5K301A, 221-FA, 1V-1101), or null if none is printed
- name: the equipment name as printed on the drawing (data box, label or text inside it), in capitals, or null if no name
  is printed (do not invent one)
- kind: one word for what it is (compressor, pump, vessel, exchanger, filter, motor, tank, column, heater, package, other)
- box: [x0, y0, x1, y1] the outline of the drawn shape in the image's pixels (the shape itself, not its label)

The text lines found on the drawing are given with their boxes in the same pixels; use them for exact spelling."""

SCHEMA = {"type": "object", "properties": {"equipment": {"type": "array", "items": {
    "type": "object", "properties": {
        "tag": {"type": ["string", "null"]}, "name": {"type": ["string", "null"]}, "kind": {"type": "string"},
        "box": {"type": "array", "items": {"type": "integer"}}},
    "required": ["tag", "name", "kind", "box"]}}}, "required": ["equipment"]}


def _inputs(sheet):
    from PIL import Image
    g = sheet.gray
    H, W = g.shape
    k = LONG_PX / max(W, H)
    img = Image.fromarray(g).resize((round(W * k), round(H * k)), Image.LANCZOS).convert("RGB")
    lines = []
    for f in sheet.frags:
        if f["bbox"][0] > sheet.panel_x or not re.search(r"[A-Z]{2}", f["text"]):
            continue
        b = [round(v * k) for v in f["bbox"]]
        lines.append(f"{b[0]},{b[1]},{b[2]},{b[3]} {f['text']}")
    text = f"Image size {img.width} x {img.height} px.\nText lines (x0,y0,x1,y1 text):\n" + "\n".join(lines)
    return img, text, k


def read(name, sheet, model):
    """-> [dict(tag, name, kind, box px of the full page)] (cached)."""
    f = CACHE / model.model / f"{name}.json"
    if f.exists():
        return json.load(open(f))
    img, text, k = _inputs(sheet)
    out, use = model.ask(f"equip_{re.sub(r'[^A-Za-z0-9]+', '_', name)}", SYSTEM, text, img, SCHEMA, stage="equipment")
    if out is None:
        return None if model.dry_run else []
    eq = [dict(e, box=[v / k for v in e["box"]]) for e in out.get("equipment", []) if len(e.get("box", [])) == 4]
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(eq, open(f, "w"), indent=1)
    return eq


TAGLIKE = re.compile(r"^(?=.*\d)[A-Z0-9]{1,6}(?:-[A-Z0-9]{1,6})+$|^\d+[A-Z]\d+[A-Z]?$")


def name_words(name, tag=None):
    """Claude's printed name -> words. Claude keeps the printed spacing, so tokens are taken as printed (descgen's
    split_words re-cuts joined OCR text and would turn 'BOILOFF' into 'B OIL OFF', 'STG 1' into 'ST G 1'); only a
    token longer than 14 letters (joined words) is split. Tags inside the name ('108-JD PIPELINE COMPRESSOR',
    'REGENERATION GAS COMPRESSOR 5K301B') and quotes / brackets are dropped."""
    from descgen.text import split_words
    if not name:
        return []
    t = re.sub(r"[^A-Z0-9]", "", (tag or "").upper())
    out = []
    for tok in re.split(r"[\s\"'()\[\],;:/]+", name.upper()):
        if not tok or TAGLIKE.match(tok) or (t and re.sub(r"[^A-Z0-9]", "", tok) == t):
            continue
        out += split_words(tok) if len(tok) > 14 else [tok.strip(".-")]
    return [w for w in out if w]


def inject(P, eq):
    """Add register entries the plant does not have yet; returns how many were added."""
    from descgen.text import split_words, describe_name
    from descgen.sheet import ctr
    known = {l["tag"] for l in P.labels}
    n = 0
    for e in eq:
        tag = re.sub(r"\s+", "", e.get("tag") or "").upper() or None
        name = (e.get("name") or "").upper().strip()
        if not tag and not name:
            continue
        key = tag or name
        if key in known:
            continue
        x0, y0, x1, y1 = e["box"]
        if x1 <= x0 or y1 <= y0:
            continue
        words = name_words(name, tag)
        if words and key not in P.names:
            P.names[key] = dict(words=words, src=f"equipment register (graph step): '{name}'")
        box = (x0, y0, x1, y1)
        P.labels.append(dict(tag=key, bbox=box, c=ctr(box), register=True))
        if words:
            d = describe_name("".join(words))
            d["words"] = words                             # keep the printed words, not a re-split of the joined text
            P.items.append(dict(tag=key, text="".join(words), bbox=box, label=box, **d))
        known.add(key)
        n += 1
    if n:
        P.targets = P._targets()
    return n
