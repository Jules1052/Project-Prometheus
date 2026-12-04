"""
Xenarch fixed scale: one ground resolution per body, so an object is the same number of pixels in every image.

The natural-terrain sets keep each frame's native resolution (LROC NAC 0.4-1.8 m/px, OHRC 0.23-0.26, HiRISE bin 2
0.5) and the hardware crops are sharper still on Mars (HiRISE RDR bin 1, 0.25 m/px). A detector or classifier fed
these mixed scales can learn "sharp = hardware". Every set built for classification (terrain below,
xenarch_classifier_set.py, xenarch_fpr_pool.py, xenarch_earth_negatives.py) uses the scales here:

  Moon  1.0 m/px   (LROC NAC median 0.88; OHRC is reduced ~4x)
  Mars  0.5 m/px   (HiRISE bin 2, the training tiles' native scale; bin-1 crops are halved)

Images are only reduced, or enlarged by at most MAX_UPSAMPLE (10 %): a source coarser than 1.1 x the target is left
out rather than invented. Resampling is Lanczos on floating-point values (PIL; its kernel widens with the reduction,
so it averages like a coarser pixel), then rounded back to 8 bit, with no new stretch.

This script builds the fixed-scale natural-terrain set from the native sets:
  LROC NAC tiles (data/lroc-nac-set)  each 1024² tile resampled whole (410-1126 px a side), tiles > 1.1 m/px left out
  OHRC (data/cache/ohrc scene images)  new 1024² tiles cut from the three scenes, each ~1 km (4,000-4,450 source px),
                                       same split per scene; the 0.25 m/px tiles are too small (~250 px) once reduced.
                                       Stretched 0.5-99.5 percentile like LROC / HiRISE (the native OHRC tiles are not),
                                       so contrast does not give the camera away
  HiRISE tiles (data/hirise-set)      already 0.5 m/px: copied unchanged
-> data/terrain-fixed-scale/<body>/<camera>/<landform>/<file>.png, one metadata.csv per body folder (Mk18 can take
   `--data data/terrain-fixed-scale/moon` directly) and an overall metadata.csv.

  .venv/bin/python xenarch_fixed_scale.py [--out data/terrain-fixed-scale]
  .venv/bin/python xenarch_hf.py terrain-fixed    publish to natural-terrain_training/fixed-scale_…
"""
import csv, shutil, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TARGET_M_PX = {"Moon": 1.0, "Mars": 0.5}
MAX_UPSAMPLE = 1.1
CHIP = 256
CAMERA_DIR = {"LROC NAC": "lroc-nac", "Chandrayaan-2 OHRC": "ohrc", "HiRISE RED": "hirise"}

FIELDS = ["file_name", "split", "body", "instrument", "landform", "sub_landform", "target", "frame_id", "lat", "lon_east",
          "channel", "incidence_deg", "emission_deg", "phase_deg", "resolution_m_px", "source_resolution_m_px", "resample_factor",
          "width_px", "height_px", "utc_start", "solar_longitude_ls", "source_file", "source_x0", "source_y0",
          "source_side_px", "source_url"]


# ── helpers shared by every fixed-scale set ─────────────────────────────────
def target(body):
    return TARGET_M_PX[body.capitalize()]


def usable(src_m_px, body):
    """True when a source at `src_m_px` reaches the body's scale without enlarging it by more than MAX_UPSAMPLE."""
    return float(src_m_px) <= target(body) * MAX_UPSAMPLE + 1e-9


def resample(a, src_m_px, dst_m_px, size=None):
    """uint8 image at src_m_px -> uint8 image at dst_m_px (or exactly `size` = (w, h)). Lanczos on float, no stretch."""
    h, w = a.shape
    f = float(src_m_px) / float(dst_m_px)
    size = size or (max(1, round(w * f)), max(1, round(h * f)))
    if size == (w, h):
        return a.copy()
    im = Image.fromarray(a.astype(np.float32)).resize(size, Image.LANCZOS)     # float32 -> mode F
    return np.clip(np.rint(np.asarray(im)), 0, 255).astype(np.uint8)


def source_side(src_m_px, body, out=CHIP):
    """Source pixels a side for an `out`-pixel chip at the body's scale."""
    return max(1, round(out * target(body) / float(src_m_px)))


def window(a, cx, cy, side):
    """Top-left corner of a `side`-pixel window centred on (cx, cy), shifted to stay inside `a`; None if `a` is smaller."""
    h, w = a.shape
    if side > w or side > h:
        return None
    return int(np.clip(round(cx - side / 2), 0, w - side)), int(np.clip(round(cy - side / 2), 0, h - side))


def chip_at(a, x0, y0, side, src_m_px, body, out=CHIP):
    """The `side`-pixel window at (x0, y0) resampled to `out` x `out` at the body's scale (exact output size)."""
    return resample(a[y0:y0 + side, x0:x0 + side], src_m_px, target(body), (out, out))


def grid(w, h, size=CHIP):
    """Top-left corners of the non-overlapping size x size cells that fit in w x h, the grid centred."""
    nx, ny = w // size, h // size
    ox, oy = (w - nx * size) // 2, (h - ny * size) // 2
    return [(ox + i * size, oy + j * size) for j in range(ny) for i in range(nx)]


# neighbour-pixel correlation below this = stretched noise (deep shadow, near-terminator, saturated or channel-edge
# strips), not terrain; thresholds set by looking at false-positive-pool chips on either side of them
LOW_SIGNAL_CORR = {"Moon": 0.6, "Mars": 0.45}


def pixel_corr(c):
    """Mean correlation of each pixel with its right and lower neighbour: ~0.9 for terrain, < 0.5 for stretched noise."""
    a = c.astype(np.float32) - c.mean()
    v = float((a * a).mean()) or 1.0
    return float(((a[:, 1:] * a[:, :-1]).mean() + (a[1:] * a[:-1]).mean()) / (2 * v))


def low_signal(c, body):
    return "yes" if pixel_corr(c) < LOW_SIGNAL_CORR[body.capitalize()] else "no"


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fields, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(rows)


# ── the fixed-scale natural-terrain set ─────────────────────────────────────
def _tile_rows(src_dir, set_name, out, rows, skipped):
    meta = list(csv.DictReader((src_dir / "metadata.csv").open()))
    for r in meta:
        body, cam = r["body"], CAMERA_DIR[r["instrument"]]
        src = float(r["resolution_m_px"])
        if not usable(src, body):
            skipped[cam] = skipped.get(cam, 0) + 1
            continue
        a = np.asarray(Image.open(src_dir / r["file_name"]).convert("L"))
        b = resample(a, src, target(body))
        rel = f"{cam}/{r['file_name']}"
        dest = out / body.lower() / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if b.shape == a.shape:
            shutil.copyfile(src_dir / r["file_name"], dest)
        else:
            Image.fromarray(b).save(dest, optimize=True)
        rows.append(dict(r, file_name=rel, resolution_m_px=target(body), source_resolution_m_px=src,
                         resample_factor=round(src / target(body), 4), width_px=b.shape[1], height_px=b.shape[0],
                         source_file=f"{set_name}/{r['file_name']}", source_x0=r.get("sample0", 0) or 0,
                         source_y0=r.get("line0", 0) or 0, source_side_px=max(a.shape)))


def _ohrc_rows(out, rows, tile=1024, cap=None):
    """1024² tiles at the Moon's scale cut from the three cached OHRC scene images on a centred grid.
    cap: at most this many tiles per scene, spread evenly over its grid (a finer scale makes 4× as many)."""
    from xenarch_ohrc_dataset import SCENES, MIRROR, LANDFORM, INSTRUMENT, label, geometry
    from xenarch_hf import split_of
    from xenarch_sun import moon_sun
    cache = HERE / "data/cache/ohrc"
    for scene in SCENES:
        raw, zpath = cache / f"{scene}.img", cache / f"{scene}.zip"
        if not raw.exists() or not zpath.exists():
            print(f"   OHRC scene {scene} not cached (run xenarch_ohrc_dataset.py first), skipped"); continue
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            xml = next(n for n in names if n.startswith("data/") and n.endswith(".xml"))
            grd = next(n for n in names if n.endswith(".csv") and "geometry/" in n)
            L, interp = label(z.read(xml)), geometry(z.read(grd).decode())
        a = np.memmap(raw, np.uint8, "r", shape=(L["lines"], L["samples"]))
        side = source_side(L["res"], "Moon", tile)
        kept, cells = 0, grid(L["samples"], L["lines"], side)
        if cap and len(cells) > cap:
            cells = [cells[i] for i in np.linspace(0, len(cells) - 1, cap).round().astype(int)]
        for x0, y0 in cells:
            t = np.asarray(a[y0:y0 + side, x0:x0 + side])
            if ((t <= 1) | (t >= 254)).mean() > 0.1 or t.std() < 6:      # the native set's rule: saturated, black or flat
                continue
            lo, hi = np.percentile(t, [0.5, 99.5])                         # the LROC / HiRISE stretch: no camera-specific contrast
            t = (np.clip((t.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
            b = resample(t, L["res"], target("Moon"), (tile, tile))
            rel = f"ohrc/{LANDFORM}/{scene[:31]}_{y0}_{x0}_{target('Moon'):g}m.png"
            (out / "moon" / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(b).save(out / "moon" / rel, optimize=True)
            lat, lon = interp(y0 + side / 2, x0 + side / 2)
            lat, lon = float(lat), float(lon) % 360
            rows.append(dict(file_name=rel, split=split_of(scene), body="Moon", instrument=INSTRUMENT, landform=LANDFORM,
                             target=scene, frame_id=scene, lat=f"{lat:.4f}", lon_east=f"{lon:.4f}",
                             incidence_deg=f"{moon_sun(L['utc'], lat, lon)[0]:.2f}", resolution_m_px=target("Moon"),
                             source_resolution_m_px=round(L["res"], 4), resample_factor=round(side / tile, 4),
                             width_px=tile, height_px=tile, utc_start=L["utc"], source_file=f"{scene}.img",
                             source_x0=x0, source_y0=y0, source_side_px=side, source_url=MIRROR + scene + ".zip"))
            kept += 1
        print(f"   OHRC {scene[:31]}: {kept} tiles of {side} source px")


def build(out, bodies=("moon", "mars"), ohrc_cap=None):
    if out.exists():
        shutil.rmtree(out)
    rows, skipped = [], {}
    if "moon" in bodies:
        _tile_rows(HERE / "data/lroc-nac-set", "lroc-nac-set", out, rows, skipped)
        _ohrc_rows(out, rows, cap=ohrc_cap)
    if "mars" in bodies:
        _tile_rows(HERE / "data/hirise-set", "hirise-set", out, rows, skipped)
    for body in bodies:
        write_csv(out / body / "metadata.csv", [r for r in rows if r["body"].lower() == body], FIELDS)
    write_csv(out / "metadata.csv", [dict(r, file_name=f"{r['body'].lower()}/{r['file_name']}") for r in rows], FIELDS)
    print(f"{len(rows)} tiles in {out}")
    for body in ("Moon", "Mars"):
        for cam in CAMERA_DIR.values():
            rs = [r for r in rows if r["body"] == body and r["file_name"].startswith(cam + "/")]
            if rs:
                fr = sorted({r["frame_id"] for r in rs})
                print(f"  {body} {cam:<9} {len(rs):4d} tiles from {len(fr)} frames at {target(body)} m/px "
                      f"(train {sum(r['split'] == 'train' for r in rs)}, validation {sum(r['split'] == 'validation' for r in rs)})")
    for cam, n in skipped.items():
        print(f"  left out: {n} {cam} tiles coarser than {MAX_UPSAMPLE} x the target")


if __name__ == "__main__":
    # default: both bodies at TARGET_M_PX into data/terrain-fixed-scale
    # --moon-m-px 0.5: the Moon alone at that scale into data/terrain-fixed-scale-moon-0.5m (only LROC NAC tiles of
    #   ≤ 0.55 m/px qualify; OHRC capped at 50 tiles a scene so its three polar scenes do not dominate the memory)
    arg = lambda f: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else None
    if arg("--moon-m-px"):
        TARGET_M_PX["Moon"] = float(arg("--moon-m-px"))
        build(Path(arg("--out") or HERE / f"data/terrain-fixed-scale-moon-{TARGET_M_PX['Moon']:g}m"), ("moon",),
              ohrc_cap=int(arg("--ohrc-cap") or 50))
    else:
        build(Path(arg("--out")) if arg("--out") else HERE / "data/terrain-fixed-scale")
