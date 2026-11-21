"""
Xenarch classifier set: hardware vs natural, as 256 x 256 chips at one fixed scale per body (xenarch_fixed_scale:
Moon 1.0 m/px, Mars 0.5 m/px), so a classifier cannot tell the classes apart by sharpness or object size in pixels.

Positives (target = hardware)
  real            every labelled human trace (data/artifact-site-labels, build_labels.py), re-cut from its crop at the
                  fixed scale, centred on the box; boxes bigger than the chip are clipped (box_inside_frac < 1)
  synthetic       synthetic injections (data/synthetic-injections) of the train split only, centred on the object.
                  Real-sprite injections cut from hardware at a validation location are left out (the classifier would
                  otherwise train on the very object it is validated on). Synthetic chips are never in validation.
Negatives (target = natural)
  before-arrival  the hardware sites before the hardware arrived (same crops, same split per location)
  injection-twin  the same window of each synthetic injection's clean twin: same terrain, no object
  orbital-terrain natural terrain of the fixed-scale sets (data/terrain-fixed-scale): `--terrain-per-tile` grid cells
                  per tile, chosen at random (seeded), split of the tile's frame
  earth-analogue  Earth hard negatives (data/earth-hard-negatives: dunes, polygonal ground, mesas, joint sets), split per site
Sources coarser than 1.1 x the body's scale are left out (counted in the summary). `low_signal` = yes (from
`pixel_corr`, xenarch_fixed_scale) marks the ~1 % of chips that are stretched noise rather than terrain.

`split`: train / validation, fixed per 10 km location for everything at a hardware site (build_labels.assign_splits),
per frame (xenarch_hf.split_of) for terrain, per site for Earth; synthetic and twins only in train. No frame, location
or Earth site is in both splits. The false-positive pool (xenarch_fpr_pool.py) is separate: never train on it.

Writes data/classifier-set/<moon|mars>/<label>/<source>_<name>.png (moon/ and mars/ are the two scales; Earth chips
sit in both), metadata.csv, contact-sheets/<scale>_<label>.jpg + overview.jpg, thumbs/ (page thumbnails, box drawn)
and dashboard/classifier.json (every chip + a sample of the false-positive pool) for dashboard/classifier.html
(`./train.sh --classifier`), which reads the thumbnails through the dashboard/classifier-full link.

  .venv/bin/python xenarch_classifier_set.py [--terrain-per-tile 2] [--out data/classifier-set]
  .venv/bin/python xenarch_hf.py classifier       publish to classifier-set_hardware-vs-natural/
"""
import csv, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import xenarch_fixed_scale as fx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "artifact-site-catalog"))
import build_labels as bl                                    # noqa: E402  (sites, locations)

LABELS, CROPS = HERE / "data/artifact-site-labels", HERE / "data/artifact-site-images"
INJECT, TERRAIN = HERE / "data/synthetic-injections", HERE / "data/terrain-fixed-scale"
EARTH, POOL = HERE / "data/earth-hard-negatives", HERE / "data/fpr-pool"
DASH = HERE / "dashboard"
SEED = 11
HARDWARE = ["lander", "rover", "rover-tracks", "astronaut-footpaths", "surface-experiment", "impact-crater",
            "landing-hardware", "landing-blast-zone", "habitat", "power"]
NATURAL = ["natural-terrain", "earth-analogue"]
SOURCES = ["real", "synthetic", "before-arrival", "injection-twin", "orbital-terrain", "earth-analogue"]
FIELDS = ["file_name", "split", "target", "label", "source", "synthetic", "scale_set", "body", "instrument", "landform",
          "object_id", "object", "mission", "location_id", "frame_id", "source_file", "source_x0", "source_y0",
          "source_side_px", "resolution_m_px", "source_resolution_m_px", "resample_factor", "box_x_min", "box_y_min",
          "box_x_max", "box_y_max", "box_inside_frac", "box_confidence", "includes_shadow", "pixel_corr", "low_signal", "incidence_deg", "lat", "lon_east", "utc_start", "note", "source_url"]


def _csv(p):
    return list(csv.DictReader(Path(p).open()))


class Images:
    """Keeps the last opened image (chips of one crop / tile come together)."""
    def __init__(self):
        self.path, self.a = None, None

    def __call__(self, p):
        if p != self.path:
            self.path, self.a = p, np.asarray(Image.open(p).convert("L"))
        return self.a


def box_in_chip(box, x0, y0, side):
    """Box (x_min, y_min, x_max, y_max) in source px -> the chip's pixels, clipped, and the fraction of it inside."""
    s = fx.CHIP / side
    bx0, by0, bx1, by1 = box
    cx0, cy0, cx1, cy1 = max(bx0, x0), max(by0, y0), min(bx1, x0 + side - 1), min(by1, y0 + side - 1)
    area = max(1, (bx1 - bx0 + 1) * (by1 - by0 + 1))
    inside = max(0, cx1 - cx0 + 1) * max(0, cy1 - cy0 + 1) / area
    q = lambda v, o: int(np.clip(round((v - o) * s), 0, fx.CHIP - 1))
    return dict(box_x_min=q(cx0, x0), box_y_min=q(cy0, y0), box_x_max=q(cx1, x0), box_y_max=q(cy1, y0),
                box_inside_frac=round(min(1.0, inside), 3))


def real_and_before(rows, skipped, img):
    """Real hardware and before-arrival chips, re-cut from the crops at the fixed scale."""
    crop_res = {r["file_name"]: float(r["resolution_m_px"]) for r in _csv(CROPS / "metadata.csv")}
    for r in _csv(LABELS / "metadata.csv"):
        body, src = r["body"], crop_res[r["crop_file"]]
        before = r["label"] == "natural-terrain"
        source = "before-arrival" if before else "real"
        if not fx.usable(src, body):
            skipped[(body, source)] += 1; continue
        a = img(CROPS / r["crop_file"])
        k = float(r["chip_scale"]); x0, y0, side_old = int(r["chip_x0"]), int(r["chip_y0"]), int(r["chip_side_px"])
        side = fx.source_side(src, body)
        if before:
            cx, cy, box = x0 + side_old / 2, y0 + side_old / 2, None
        else:
            box = (x0 + float(r["box_x_min"]) * k, y0 + float(r["box_y_min"]) * k,
                   x0 + float(r["box_x_max"]) * k, y0 + float(r["box_y_max"]) * k)
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        w = fx.window(a, cx, cy, side)
        if w is None:
            skipped[(body, source)] += 1; continue
        nx0, ny0 = w
        chip = fx.chip_at(a, nx0, ny0, side, src, body)
        stem = Path(r["file_name"]).stem
        row = dict(split=r["split"], target="natural" if before else "hardware", label=r["label"], source=source,
                   synthetic="no", scale_set=body, body=body, instrument=r["instrument"], landform="",
                   object_id=r["object_id"], object=r["object"], mission=r["mission"], location_id=r["location_id"],
                   frame_id=r["frame_id"], source_file=f"artifact-site-images/{r['crop_file']}", source_x0=nx0,
                   source_y0=ny0, source_side_px=side, resolution_m_px=fx.target(body), source_resolution_m_px=src,
                   resample_factor=round(src / fx.target(body), 4), incidence_deg=r["incidence_deg"], lat=r["lat"],
                   lon_east=r["lon_east"], utc_start=r["utc_start"], note=r["note"], source_url=r["source_url"],
                   _name=f"{source}_{stem}")
        if box:
            row.update(box_in_chip(box, nx0, ny0, side), box_confidence=r["box_confidence"], includes_shadow=r["includes_shadow"])
        rows.append((row, chip))


def synthetic(rows, skipped, img):
    """Synthetic positives (train split) and the same window of their clean twins."""
    sites = {r["site_id"]: r for r in _csv(HERE / "artifact-site-catalog/sites.csv")}
    loc = bl.locations(sites)
    loc_split = {r["location_id"]: r["split"] for r in _csv(LABELS / "metadata.csv")}
    left_out = Counter()
    for r in _csv(INJECT / "metadata.csv"):
        body, src = r["body"], float(r["resolution_m_px"])
        if r["split"] != "train":
            continue
        if r["kind"] == "real-sprite":
            site = r["sprite_source"].split("/")[1]
            if loc_split.get(loc.get(site)) != "train":
                left_out[(body, loc.get(site))] += 1; continue
        if not fx.usable(src, body):
            skipped[(body, "synthetic")] += 1; continue
        a, nat = img(INJECT / r["file_name"]), np.asarray(Image.open(INJECT / r["natural_file"]).convert("L"))
        box = tuple(float(r[k]) for k in ("box_x_min", "box_y_min", "box_x_max", "box_y_max"))
        side = fx.source_side(src, body)
        w = fx.window(a, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side)
        if w is None:
            skipped[(body, "synthetic")] += 1; continue
        x0, y0 = w
        stem = Path(r["file_name"]).stem
        base = dict(split="train", scale_set=body, body=body, instrument=r["instrument"], landform=r["landform"],
                    frame_id=r["frame_id"], source_x0=x0, source_y0=y0, source_side_px=side, resolution_m_px=fx.target(body),
                    source_resolution_m_px=src, resample_factor=round(src / fx.target(body), 4),
                    incidence_deg=r["incidence_deg"], location_id="", utc_start="", source_url="")
        rows.append((dict(base, target="hardware", label=r["object_class"], source="synthetic", synthetic="yes",
                          object_id=r["hardware_id"], object=r["hardware_name"], mission=r["era"],
                          source_file=f"synthetic-injections/{r['file_name']}", note=f"{r['kind']} injection",
                          _name=f"synthetic_{stem}", **box_in_chip(box, x0, y0, side)),
                     fx.chip_at(a, x0, y0, side, src, body)))
        rows.append((dict(base, target="natural", label="natural-terrain", source="injection-twin", synthetic="no",
                          object_id="", object="", mission="", source_file=f"synthetic-injections/{r['natural_file']}",
                          note=f"clean twin of {stem}", _name=f"twin_{stem}"),
                     fx.chip_at(nat, x0, y0, side, src, body)))
    for (body, l), n in sorted(left_out.items()):
        print(f"   left out {n} {body} real-sprite injections cut from validation location {l}")


def terrain(rows, per_tile, img):
    rng = np.random.default_rng(SEED)
    for r in _csv(TERRAIN / "metadata.csv"):
        body = r["body"]
        cells = fx.grid(int(r["width_px"]), int(r["height_px"]))
        pick = rng.permutation(len(cells))[:per_tile]
        a = img(TERRAIN / r["file_name"])
        f = float(r["resample_factor"])
        for n in sorted(pick):
            x0, y0 = cells[n]
            stem = Path(r["file_name"]).stem
            rows.append((dict(split=r["split"], target="natural", label="natural-terrain", source="orbital-terrain",
                              synthetic="no", scale_set=body, body=body, instrument=r["instrument"], landform=r["landform"],
                              frame_id=r["frame_id"], source_file=f"terrain-fixed-scale/{r['file_name']}",
                              source_x0=x0, source_y0=y0, source_side_px=fx.CHIP, resolution_m_px=fx.target(body),
                              source_resolution_m_px=r["source_resolution_m_px"], resample_factor=f,
                              incidence_deg=r["incidence_deg"], lat=r["lat"], lon_east=r["lon_east"], utc_start=r["utc_start"],
                              note="cell of a fixed-scale terrain tile (coordinates in that tile)", source_url=r["source_url"],
                              _name=f"terrain_{stem}_{n}"),
                         a[y0:y0 + fx.CHIP, x0:x0 + fx.CHIP].copy()))


def earth(rows, img):
    if not (EARTH / "metadata.csv").exists():
        print("   no Earth hard negatives yet (xenarch_earth_negatives.py)"); return
    for r in _csv(EARTH / "metadata.csv"):
        rows.append((dict(split=r["split"], target="natural", label="earth-analogue", source="earth-analogue", synthetic="no",
                          scale_set=r["scale_set"], body="Earth", instrument=r["instrument"], landform=r["landform"],
                          object_id=r["site"], object=r["site_name"], frame_id=r["frame_id"],
                          source_file=f"earth-hard-negatives/chips/{r['file_name']}", source_x0=r["source_x0"],
                          source_y0=r["source_y0"], source_side_px=r["source_side_px"], resolution_m_px=r["resolution_m_px"],
                          source_resolution_m_px=r["source_resolution_m_px"], resample_factor=r["resample_factor"],
                          incidence_deg=r["incidence_deg"], lat=r["lat"], lon_east=r["lon_east"], utc_start=r["utc_start"],
                          note=r["note"], source_url=r["source_url"], _name=f"earth_{Path(r['file_name']).stem}"),
                     img(EARTH / "chips" / r["file_name"]).copy()))


def build(out, per_tile):
    rows, skipped, img = [], Counter(), Images()
    real_and_before(rows, skipped, img)
    synthetic(rows, skipped, img)
    terrain(rows, per_tile, img)
    earth(rows, img)
    for r, chip in rows:
        r["file_name"] = f"{r['scale_set'].lower()}/{r['label']}/{r.pop('_name')}.png"
        r["pixel_corr"], r["low_signal"] = round(fx.pixel_corr(chip), 3), fx.low_signal(chip, r["scale_set"])
    assert len({r["file_name"] for r, _ in rows}) == len(rows), "duplicate chip names"
    check_splits([r for r, _ in rows])
    for old in out.glob("*/*/*.png"):
        old.unlink()
    for r, chip in rows:
        (out / r["file_name"]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(chip).save(out / r["file_name"], optimize=True)
    order = HARDWARE + NATURAL
    rows.sort(key=lambda t: (t[0]["scale_set"] != "Moon", order.index(t[0]["label"]), SOURCES.index(t[0]["source"]), t[0]["file_name"]))
    fx.write_csv(out / "metadata.csv", [r for r, _ in rows], FIELDS)
    sheets(out, rows)
    dashboard(out, rows)
    summary(rows, skipped)


def check_splits(rows):
    """No frame, location or Earth site on both sides; synthetic only in train."""
    # a frame is checked among the terrain-type chips (a long NAC strip can also pass a hardware site 20 km away:
    # other ground, not a leak); hardware-site chips are checked by location, Earth chips by site
    checks = [("frame_id", ("orbital-terrain", "synthetic", "injection-twin")), ("location_id", ("real", "before-arrival")),
              ("object_id", ("earth-analogue",))]
    for key, sources in checks:
        sides = defaultdict(set)
        for r in rows:
            if r.get(key) and r["source"] in sources:
                sides[r[key]].add(r["split"])
        both = [k for k, s in sides.items() if len(s) > 1]
        assert not both, f"{key} in both splits: {both[:5]}"
    assert all(r["split"] == "train" for r in rows if r["source"] in ("synthetic", "injection-twin"))


def summary(rows, skipped):
    n = Counter((r["scale_set"], r["source"], r["split"]) for r, _ in rows)
    for s in ("Moon", "Mars"):
        tot = Counter(r["target"] for r, _ in rows if r["scale_set"] == s)
        print(f"{s} scale ({fx.target(s)} m/px): {tot['hardware']} hardware, {tot['natural']} natural")
        for src in SOURCES:
            t, v = n[(s, src, "train")], n[(s, src, "validation")]
            if t or v:
                print(f"  {src:<16} {t + v:5d}  (train {t}, validation {v})" + (f"  [{skipped[(s, src)]} left out: coarser than {fx.MAX_UPSAMPLE} x]" if skipped[(s, src)] else ""))


# ── contact sheets and dashboard data ───────────────────────────────────────
NAVY, MUTED, ORANGE = (12, 22, 40), (140, 150, 170), (240, 136, 78)


def _tile(chip, r, t):
    im = Image.fromarray(chip).resize((t, t), Image.LANCZOS).convert("RGB")
    if r.get("box_x_min") not in ("", None):
        s = t / fx.CHIP
        ImageDraw.Draw(im).rectangle([r["box_x_min"] * s, r["box_y_min"] * s, r["box_x_max"] * s, r["box_y_max"] * s], outline=ORANGE, width=1)
    return im


def sheets(out, rows, t=128, cols=10, cap=60):
    d = out / "contact-sheets"; d.mkdir(exist_ok=True)
    for old in d.glob("*.jpg"):
        old.unlink()
    font = bl._font(12)
    groups = defaultdict(list)
    for r, c in rows:
        groups[(r["scale_set"].lower(), r["label"])].append((r, c))
    for (s, label), items in groups.items():
        pick = items[::max(1, len(items) // cap)][:cap]
        im = Image.new("RGB", (cols * (t + 6) + 6, 34 + math.ceil(len(pick) / cols) * (t + 22)), NAVY); dr = ImageDraw.Draw(im)
        dr.text((6, 10), f"{s.upper()} SCALE ({fx.target(s)} m/px)   {label.upper()}   {len(items)} chips" + (f", {len(pick)} shown" if len(pick) < len(items) else ""), fill=ORANGE, font=font)
        for i, (r, c) in enumerate(pick):
            x, y = 6 + (i % cols) * (t + 6), 34 + (i // cols) * (t + 22)
            im.paste(_tile(c, r, t), (x, y))
            dr.text((x, y + t + 3), f"{r['source'][:10]} {r['split'][:5]}", fill=MUTED, font=bl._font(10))
        im.save(d / f"{s}_{label}.jpg", quality=86)
    # overview: per scale, 8 chips of each source
    blocks = [(s, src) for s in ("Moon", "Mars") for src in SOURCES if any(r["scale_set"] == s and r["source"] == src for r, _ in rows)]
    im = Image.new("RGB", (8 * (t + 6) + 220, 10 + len(blocks) * (t + 10)), NAVY); dr = ImageDraw.Draw(im)
    for j, (s, src) in enumerate(blocks):
        items = [(r, c) for r, c in rows if r["scale_set"] == s and r["source"] == src]
        y = 10 + j * (t + 10)
        dr.text((8, y + t // 2 - 14), f"{s.upper()}  {src.upper()}", fill=ORANGE, font=font)
        dr.text((8, y + t // 2 + 4), f"{len(items)} chips", fill=MUTED, font=bl._font(11))
        for i, (r, c) in enumerate(items[::max(1, len(items) // 8)][:8]):
            im.paste(_tile(c, r, t), (220 + i * (t + 6), y))
    im.save(d / "overview.jpg", quality=86)


def dashboard(out, rows, t=112, pool_sample=96):
    """dashboard/classifier.json (every chip + an even sample of the false-positive pool); thumbnails with the box in
    <out>/thumbs/, which the page reads through the dashboard/classifier-full link (not in git)."""
    d = out / "thumbs"; d.mkdir(exist_ok=True)
    link = DASH / "classifier-full"
    if not link.exists():
        link.symlink_to(Path("..") / out.relative_to(HERE))
    keep, out_rows = set(), []
    cols = ["file_name", "split", "target", "label", "source", "scale_set", "body", "instrument", "landform", "object",
            "location_id", "frame_id", "resolution_m_px", "source_resolution_m_px", "incidence_deg", "box_inside_frac",
            "box_confidence", "note"]
    for r, chip in rows:
        name = r["file_name"][:-4].replace("/", "_") + ".jpg"; keep.add(name)
        _tile(chip, r, t).save(d / name, quality=80)
        out_rows.append({"thumb": f"classifier-full/thumbs/{name}", **{c: r.get(c, "") for c in cols}})
    pool, pool_rows = [], []
    if (POOL / "metadata.csv").exists():
        pool = _csv(POOL / "metadata.csv")
        for b in ("Moon", "Mars"):
            rs = [r for r in pool if r["body"] == b]
            for r in rs[::max(1, len(rs) // (pool_sample // 2))][:pool_sample // 2]:
                name = "pool_" + r["file_name"][:-4].replace("/", "_") + ".jpg"; keep.add(name)
                Image.open(POOL / "chips" / r["file_name"]).resize((t, t), Image.LANCZOS).convert("RGB").save(d / name, quality=80)
                pool_rows.append({"thumb": f"classifier-full/thumbs/{name}", "file_name": r["file_name"], "body": b, "frame_id": r["frame_id"],
                                  "incidence_deg": r["incidence_deg"], "source_resolution_m_px": r["source_resolution_m_px"]})
    for old in d.glob("*.jpg"):
        if old.name not in keep:
            old.unlink()
    tiles = _csv(POOL / "tiles.csv") if (POOL / "tiles.csv").exists() else []
    pool_counts = {b: {"tiles": sum(r["body"] == b for r in tiles), "frames": len({r["frame_id"] for r in tiles if r["body"] == b}),
                       "chips": sum(r["body"] == b for r in pool),
                       "km2": round(sum(r["body"] == b for r in pool) * (fx.CHIP * fx.target(b) / 1000) ** 2, 1)}
                   for b in ("Moon", "Mars")}
    json.dump({"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
               "scales": {b: fx.target(b) for b in ("Moon", "Mars")}, "max_upsample": fx.MAX_UPSAMPLE,
               "hardware": HARDWARE, "natural": NATURAL, "sources": SOURCES, "rows": out_rows,
               "pool": {"counts": pool_counts, "sample": pool_rows}},
              (DASH / "classifier.json").open("w"), separators=(",", ":"))


if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else HERE / "data/classifier-set"
    per = int(sys.argv[sys.argv.index("--terrain-per-tile") + 1]) if "--terrain-per-tile" in sys.argv else 2
    build(out, per)
