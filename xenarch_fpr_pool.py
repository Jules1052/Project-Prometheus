"""
Xenarch false-positive pool: unlabelled natural terrain that no model has seen, for measuring how often a detector
flags natural ground (false positives per chip and per km²).

The terrain sets were picked by landform; this pool is picked blindly, so it shows what a survey would meet:
  Moon  random points spread uniformly over the sphere (seeded). Over each, one LROC NAC CDR is chosen among those
        with emission <= 25 deg and <= 1.1 m/px (so it reaches the fixed 1.0 m/px scale): a random incidence bin,
        then the sharpest image in it. The 1024-line strip through the point gives the tile on the point plus one
        neighbour (xenarch_lroc_nac_dataset.fetch_tiles, same stretch as the training tiles).
  Mars  random bin-2 HiRISE observations from the RDR index (emission < 20 deg), the centre 1024 lines of the two
        halves of the centre CCD (RED5_0 / RED5_1, the next CCD out when missing; xenarch_hirise_dataset.fetch_tile).
Left out: every frame already used anywhere here (LROC NAC, OHRC, HiRISE terrain sets, the legacy set, every catalog
frame, so also the hardware crops and the injections' backgrounds); points / observations within 10 km (Moon) or 15 km
(Mars) of a catalogued object, a landing / impact site or an IAU Statio / astronaut-named feature, or within 5 km of a
terrain-set target. Hardware words in a HiRISE rationale exclude the observation, as in the training set.

Writes data/fpr-pool/
  tiles/<body>/<frame>_<k>.png        native resolution (Mk18 can read the folder: `--data data/fpr-pool/tiles/moon`)
  chips/<body>/<frame>_<k>_<n>.png    every 256² cell of the tile at the body's fixed scale (xenarch_fixed_scale)
  tiles.csv, metadata.csv (one row per chip), contact-sheet.jpg; split = test for every row (never train on these)
Chips are kept as a survey would meet them, shadows and all. `low_signal` = yes marks chips that are noise, not terrain
(deep shadow or near-terminator frames whose stretch blows up sensor noise; saturated or channel-edge HiRISE strips):
`pixel_corr`, the correlation of each pixel with its neighbours, is ~0.9 on terrain and below 0.6 (Moon) / 0.45 (Mars)
on those, thresholds set by looking at the chips on either side. `dark_frac` (share of pixels < 10 DN) and `chip_std`
(DN spread) are kept too. Report a false-positive rate with and without the low-signal chips.

  .venv/bin/python xenarch_fpr_pool.py [--moon 150] [--mars 150] [--tiles-per-frame 2] [--out data/fpr-pool]
  .venv/bin/python xenarch_fpr_pool.py --chips-only      rebuild chips / tables from the tiles already downloaded
  .venv/bin/python xenarch_hf.py fpr-pool                publish to natural-terrain_fpr-pool/
"""
import csv, math, re, sys, threading, time, urllib.error
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import xenarch_fixed_scale as fx
import xenarch_hirise_dataset as hi
import xenarch_lroc_nac_dataset as lr
from xenarch_live import LiveRun

HERE = Path(__file__).resolve().parent
SEED = 2026
NEAR_TARGET_KM = 5
TILE_FIELDS = ["file_name", "split", "body", "instrument", "frame_id", "channel", "picked_by", "lat", "lon_east",
               "incidence_deg", "emission_deg", "phase_deg", "resolution_m_px", "solar_longitude_ls", "utc_start",
               "line0", "sample0", "width_px", "height_px", "rationale", "source_url"]
CHIP_FIELDS = ["file_name", "split", "body", "instrument", "frame_id", "tile_file", "chip_x0", "chip_y0",
               "source_x0", "source_y0", "source_side_px", "resolution_m_px", "source_resolution_m_px", "resample_factor",
               "chip_std", "dark_frac", "pixel_corr", "low_signal", "incidence_deg", "emission_deg", "lat", "lon_east", "utc_start", "source_url"]

live, lock = None, threading.Lock()


def _log(msg):
    print(msg, flush=True)
    if live:
        with lock:
            live.log(msg)


def _csv(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def used_frames():
    """Every frame id any other set of the project already uses."""
    ids = set()
    for p in ["data/lroc-nac-set", "data/hirise-set", "data/ohrc-set", "data/xenarch-imagery"]:
        ids |= {r["frame_id"] for r in _csv(HERE / p / "metadata.csv")}
    for p in ["artifact-site-catalog/frames.csv", "artifact-site-catalog/mars_mission_frames.csv"]:
        ids |= {r["frame_id"] for r in _csv(HERE / p)}
    ids |= {re.sub(r"_(RED|IR|BG).*", "", p.stem) for p in (HERE / "data/xenarch-imagery/hirise_png").glob("*.png")}
    return ids


def sites(body):
    return [(float(r["lat"]), float(r["lon_east"])) for r in _csv(HERE / "artifact-site-catalog/sites.csv") if r["body"] == body]


def targets(*sets):
    pts = set()
    for p in sets:
        pts |= {(round(float(r["lat"]), 3), round(float(r["lon_east"]), 3)) for r in _csv(HERE / p / "metadata.csv") if r["lat"]}
    return list(pts)


# ── Moon ────────────────────────────────────────────────────────────────────
def moon(out, want, per_frame, used, rows, progress):
    names = lr.iau_names(HERE / "data/cache/iau_moon")
    keep_out = lr.HARDWARE + sites("Moon") + [(float(r["center_lat"]), float(r["center_lon"])) for r in names
                                               if r["type"] in ("Astronaut-named features", "Statio")]
    near = targets("data/lroc-nac-set", "data/ohrc-set")
    have = {r["frame_id"] for r in rows if r["body"] == "Moon"}
    draw = lambda g: (math.degrees(math.asin(2 * g.random() - 1)), 360 * g.random(), g.integers(len(lr.INCIDENCE_BINS)), g.random())
    # on a rerun, skip (without searching ODE again) every random point up to the last one already downloaded
    done_pts = {(r["lat"], r["lon_east"]) for r in rows if r["body"] == "Moon"}
    probe, tries = np.random.default_rng(SEED), 0
    for k in range(1, want * 8 + 1):
        la, lo_, _, _ = draw(probe)
        if (f"{la:.4f}", f"{lo_:.4f}") in done_pts:
            tries = k
    rng = np.random.default_rng(SEED)
    for _ in range(tries):
        draw(rng)
    if tries:
        _log(f"   Moon: resuming after random point {tries} ({len(have)} frames already here)")
    while len(have) < want and tries < want * 8:
        tries += 1
        lat, lon, bin_pick, pick_u = draw(rng)      # all four drawn every try: the same points on a rerun
        if min(lr.km_between((lat, lon), h) for h in keep_out) < lr.EXCLUDE_KM:
            continue
        if near and min(lr.km_between((lat, lon), t) for t in near) < NEAR_TARGET_KM:
            continue
        try:
            cands = [c for c in lr.nac_candidates(lat, lon, max_res=fx.target("Moon") * fx.MAX_UPSAMPLE) if c["product"] not in used]
        except Exception as e:
            _log(f"   ODE search failed at {lat:.2f} {lon:.2f}: {e}"); time.sleep(5); continue
        time.sleep(0.5)
        bins = [b for b in lr.INCIDENCE_BINS if any(b[0] <= c["inc"] < b[1] for c in cands)]
        if not bins:
            continue
        lo, hi_ = bins[int(bin_pick) % len(bins)]
        c = sorted((c for c in cands if lo <= c["inc"] < hi_), key=lambda c: (c["res"], c["emi"]))[0]
        if c["product"] in have:
            continue
        try:
            tiles = lr.fetch_tiles(c)[:per_frame]
        except Exception as e:
            _log(f"   download failed {c['product']}: {e}"); continue
        if not tiles:
            continue
        used.add(c["product"]); have.add(c["product"])
        (out / "tiles/moon").mkdir(parents=True, exist_ok=True)
        with lock:
            for (i, j, k), t in tiles:
                f = f"moon/{c['product']}_{k}.png"
                Image.fromarray(t).save(out / "tiles" / f, optimize=True)
                rows.append(dict(file_name=f, split="test", body="Moon", instrument="LROC NAC", frame_id=c["product"],
                                 picked_by="random point", lat=f"{lat:.4f}", lon_east=f"{lon:.4f}", incidence_deg=c["inc"],
                                 emission_deg=c["emi"], phase_deg=c["phase"], resolution_m_px=c["res"], utc_start=c["time"],
                                 line0=c["line0"] + i, sample0=c["sample0"] + j, width_px=t.shape[1], height_px=t.shape[0],
                                 source_url=c["url"]))
            fx.write_csv(out / "tiles.csv", rows, TILE_FIELDS)
        progress()
        _log(f"   Moon {len(have):3d}/{want}  {c['product']}  {lat:6.1f} {lon:6.1f}  i={c['inc']:.0f}  {c['res']:.2f} m/px")
        if live and len(have) % 5 == 0:
            with lock:
                live.samples([t / 255.0 for _, t in tiles[:1]])
        time.sleep(3)


# ── Mars ────────────────────────────────────────────────────────────────────
def mars(out, want, per_frame, used, rows, progress):
    keep_out = hi.HARDWARE + sites("Mars")
    near = targets("data/hirise-set")
    pool = [r for r in hi.read_index(HERE / "data/cache/hirise")
            if r["scale"] == 0.5 and r["emi"] < 20 and r["obs"] not in used and not hi.HARDWARE_WORDS.search(r["why"])
            and min(hi.km_between((r["lat"], r["lon"]), h) for h in keep_out) > hi.EXCLUDE_KM
            and min(hi.km_between((r["lat"], r["lon"]), t) for t in near) > NEAR_TARGET_KM]
    pool = list({r["obs"]: r for r in pool}.values())
    order = np.random.default_rng(SEED).permutation(len(pool))
    _log(f"   Mars: {len(pool)} eligible bin-2 observations, taking {want}")
    have = {r["frame_id"] for r in rows if r["body"] == "Mars"}
    for idx in order:
        if len(have) >= want:
            break
        o = pool[idx]
        if o["obs"] in have:
            continue
        got = []
        for ch in hi.CHANNELS:
            if len(got) >= per_frame:
                break
            try:
                tile, info = hi.fetch_tile(hi.edr_url(o["obs"], ch))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    _log(f"   download failed {o['obs']}_{ch}: {e}")
                continue
            except Exception as e:
                _log(f"   download failed {o['obs']}_{ch}: {e}"); continue
            if tile is not None:
                got.append((ch, tile, info))
            time.sleep(0.5)
        if not got:
            continue
        have.add(o["obs"])
        (out / "tiles/mars").mkdir(parents=True, exist_ok=True)
        with lock:
            for ch, t, info in got:
                f = f"mars/{o['obs']}_{ch}.png"
                Image.fromarray(t).save(out / "tiles" / f, optimize=True)
                rows.append(dict(file_name=f, split="test", body="Mars", instrument="HiRISE RED", frame_id=o["obs"],
                                 channel=ch, picked_by="random observation", lat=f"{o['lat']:.4f}", lon_east=f"{o['lon']:.4f}",
                                 incidence_deg=o["inc"], emission_deg=o["emi"], resolution_m_px=o["scale"],
                                 solar_longitude_ls=o["ls"], utc_start=o["time"], line0=info["line0"], sample0=0,
                                 width_px=t.shape[1], height_px=t.shape[0], rationale=o["why"], source_url=hi.edr_url(o["obs"], ch)))
            fx.write_csv(out / "tiles.csv", rows, TILE_FIELDS)
        progress()
        _log(f"   Mars {len(have):3d}/{want}  {o['obs']}  i={o['inc']:.0f}  {o['why'][:48]}")
        if live and len(have) % 5 == 0:
            with lock:
                live.samples([got[0][1] / 255.0])


# ── chips ───────────────────────────────────────────────────────────────────
def chips(out, rows):
    """Every 256² cell of every tile at the body's fixed scale; tiles coarser than the scale allows are skipped."""
    cdir = out / "chips"
    for old in cdir.glob("*/*.png"):
        old.unlink()
    crow = []
    for r in rows:
        body, src = r["body"], float(r["resolution_m_px"])
        if not fx.usable(src, body):
            continue
        a = np.asarray(Image.open(out / "tiles" / r["file_name"]).convert("L"))
        b = fx.resample(a, src, fx.target(body))
        f = src / fx.target(body)
        for n, (x0, y0) in enumerate(fx.grid(b.shape[1], b.shape[0])):
            name = f"{r['file_name'][:-4]}_{n}.png"
            (cdir / name).parent.mkdir(parents=True, exist_ok=True)
            c = b[y0:y0 + fx.CHIP, x0:x0 + fx.CHIP]
            Image.fromarray(c).save(cdir / name, optimize=True)
            crow.append(dict(file_name=name, split="test", body=body, instrument=r["instrument"], frame_id=r["frame_id"],
                             tile_file=f"tiles/{r['file_name']}", chip_x0=x0, chip_y0=y0, source_x0=round(x0 / f),
                             source_y0=round(y0 / f), source_side_px=round(fx.CHIP / f), resolution_m_px=fx.target(body),
                             source_resolution_m_px=src, resample_factor=round(f, 4), chip_std=round(float(c.std()), 1),
                             dark_frac=round(float((c < 10).mean()), 3), pixel_corr=round(fx.pixel_corr(c), 3),
                             low_signal=fx.low_signal(c, body), incidence_deg=r["incidence_deg"],
                             emission_deg=r["emission_deg"], lat=r["lat"], lon_east=r["lon_east"], utc_start=r["utc_start"],
                             source_url=r["source_url"]))
    fx.write_csv(out / "metadata.csv", crow, CHIP_FIELDS)
    sheet(out, crow)
    for body in ("Moon", "Mars"):
        t = [r for r in rows if r["body"] == body]
        c = [r for r in crow if r["body"] == body]
        km2 = len(c) * (fx.CHIP * fx.target(body) / 1000) ** 2
        low = sum(r["low_signal"] == "yes" for r in c)
        _log(f"   {body}: {len(t)} tiles from {len({r['frame_id'] for r in t})} frames -> {len(c)} chips "
             f"({km2:.1f} km² at {fx.target(body)} m/px), {low} low-signal")
    return crow


def sheet(out, crow, n=48, t=128, cols=12):
    """contact-sheet.jpg: an even sample of chips per body."""
    bodies = [b for b in ("Moon", "Mars") if any(r["body"] == b for r in crow)]
    im = Image.new("RGB", (cols * (t + 4) + 4, sum(28 + math.ceil(n / cols) * (t + 4) for _ in bodies)), (12, 22, 40))
    dr, y = ImageDraw.Draw(im), 0
    for b in bodies:
        rs = [r for r in crow if r["body"] == b]
        dr.text((6, y + 8), f"{b.upper()}  {len(rs)} chips at {fx.target(b)} m/px (even sample of {min(n, len(rs))})", fill=(240, 136, 78))
        y += 28
        for i, r in enumerate(rs[::max(1, len(rs) // n)][:n]):
            c = Image.open(out / "chips" / r["file_name"]).resize((t, t))
            im.paste(c.convert("RGB"), (4 + (i % cols) * (t + 4), y + (i // cols) * (t + 4)))
        y += math.ceil(n / cols) * (t + 4)
    im.save(out / "contact-sheet.jpg", quality=86)


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    global live
    out = Path(_arg("--out", HERE / "data/fpr-pool"))
    rows = _csv(out / "tiles.csv")
    if "--chips-only" in sys.argv:
        live = LiveRun(__file__, str(out), ["Chips"])
        try:
            live.step("Chips")
            crow = chips(out, rows)
            live.metric(tiles=len(rows), chips=len(crow))
            live.done()
        except BaseException as e:
            live.fail(e); raise
        return
    n_moon, n_mars, per = int(_arg("--moon", 150)), int(_arg("--mars", 150)), int(_arg("--tiles-per-frame", 2))
    live = LiveRun(__file__, str(out), ["Downloading Moon + Mars", "Chips"])
    try:
        live.step("Downloading Moon + Mars")
        used = used_frames()
        def progress():          # called by both threads; LiveRun writes one file
            with lock:
                live.progress(len({(r["body"], r["frame_id"]) for r in rows}), n_moon + n_mars, "frames")
        jobs = [threading.Thread(target=moon, args=(out, n_moon, per, used, rows, progress)),      # two servers: in parallel
                threading.Thread(target=mars, args=(out, n_mars, per, used, rows, progress))]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        live.step("Chips")
        crow = chips(out, rows)
        live.metric(tiles=len(rows), chips=len(crow))
        live.done()
    except BaseException as e:
        live.fail(e); raise


if __name__ == "__main__":
    main()
