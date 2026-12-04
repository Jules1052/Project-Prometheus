"""
Xenarch Mk18 tuning: which mix of PatchCore features, heat smoothing and the two hand-made cues (xenarch_mk18_cues.py:
contrast = bright body + black shadow down-sun, repeat = a line or two parallel lines) puts real hardware first?

Nothing is trained and no memory bank is rebuilt: the saved banks are reused, every scene's maps are cached, and the
search only re-weights cached maps, so hundreds of configurations take minutes.

  cache   PatchCore scene z of every scene for each bank (GPU), the cue maps (CPU), on two scene sets:
            real   the hardware scenes of --test (truth.json + metadata.csv with split = 10 km location split)
            inj    the calibrated injections (xenarch_inject.py) whose frame is not in the bank's memory, each 512² image
                   resampled to the body's m/px as a small scene, the object's box (object + shadow) as its truth
  search  every configuration of the grid on the cached maps. It is SELECTED only on the tuning half: real scenes at
          train locations + injections whose frame hash is even. Then it is REPORTED once on what selection never saw:
          real scenes at validation locations and the odd-hash injections. Baseline = Mk18 as it runs today
          (one feature set, no smoothing, no cues), scored the same way.

  .venv/bin/python xenarch_mk18_tune.py cache  --body moon [--test "Test data/all-crops/moon"] [--banks base,l1l2,dino | none]
          (--banks none: only the cue maps, CPU; rerun with the banks later, cached files are skipped)
  .venv/bin/python xenarch_mk18_tune.py search --body moon [--top 10]

Score: maps are compared on a 4-px grid (max-pooled), 30 hotspots one per 80 px, hardware box padded by 24 px, as in
xenarch_mk18_script.hardware_check. Metrics per scene set: share of scenes whose best object is hotspot #1 / in the top 3
(site-weighted for real scenes: each site counts once), and for injections the AUROC of the image's peak z, injected vs
its natural twin. Objective = mean of real top-3 (site-weighted) and injection top-3 on the tuning half.
Writes results/mk18_tune_<body>.csv (every configuration) and dashboard/mk18_tune.json.
"""
import csv
import hashlib
import itertools
import json
import multiprocessing
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from loguru import logger

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data/cache/mk18_tune"
INJ = HERE / "data/synthetic-injections"
POOL = 4                     # evaluation grid (px)
N_PEAKS, SPACING, PAD = 30, 40, 24
FEATS = ("base", "l1l2", "dino")
GRID = {"w_base": (0.0, 0.5, 1.0), "w_l1l2": (0.0, 0.5, 1.0), "w_dino": (0.0, 0.5, 1.0), "smooth_px": (0, 4, 8),
        "w_contrast": (0.0, 0.25, 0.5, 1.0), "w_repeat": (0.0, 0.25, 0.5)}
BANKS = {"moon": "data/models/xenarch_mk18_bank_moon-1m-{f}.pt", "mars": "data/models/xenarch_mk18_bank_mars-0.5m-{f}.pt"}
TERRAIN = {"moon": "data/terrain-fixed-scale/moon", "mars": "data/terrain-fixed-scale/mars"}


def _arg(flag, default, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def frame_half(frame_id):
    """0 = tuning half, 1 = report half: a fixed hash of the frame, so both halves are the same on every machine."""
    return int(hashlib.sha1(frame_id.encode()).hexdigest(), 16) % 2


# ── scene sets ────────────────────────────────────────────────────────────────────────────────────────────────
def real_scenes(test_dir):
    """[(key, image path, info, boxes)] of the hardware scenes of a test folder."""
    from xenarch_mk18_script import read_truth
    truth, info = read_truth(test_dir)
    return [(p.stem, p, info.get(p.stem, {}), truth[p.stem]) for p in sorted(Path(test_dir).glob("*.png")) if truth.get(p.stem)]


def memory_frames(body):
    rows = list(csv.DictReader((HERE / TERRAIN[body] / "metadata.csv").open()))
    return {r["frame_id"] for r in rows if r.get("split") == "train"}, {r["frame_id"]: r for r in rows}


def injection_scenes(body, m_px):
    """[(key, injected array, natural array, info, box)] at m_px: injections whose frame is not in memory."""
    from xenarch_fixed_scale import resample
    mem, frames = memory_frames(body)
    out = []
    for r in csv.DictReader((INJ / "metadata.csv").open()):
        src = float(r["resolution_m_px"])
        if r["body"].lower() != body or r["frame_id"] in mem or src > m_px * 1.1 + 1e-9:
            continue
        f = src / m_px
        inj, nat = (resample(np.asarray(Image.open(INJ / r[k]).convert("L"), np.float32), src, m_px) for k in ("file_name", "natural_file"))
        m = np.asarray(Image.open(INJ / r["mask_file"]))
        ys, xs = np.nonzero((m == 1) | (m == 2))
        if not len(xs):
            continue
        box = [int(xs.min() * f), int(ys.min() * f), int(np.ceil((xs.max() + 1) * f)), int(np.ceil((ys.max() + 1) * f))]
        fr = frames.get(r["frame_id"], {})
        info = {"frame_id": r["frame_id"], "incidence_deg": r["incidence_deg"], "lat": fr.get("lat", ""), "kind": r["kind"],
                "object_class": r["object_class"], "half": frame_half(r["frame_id"])}
        out.append((Path(r["file_name"]).stem, inj, nat, info, box))
    return out


# ── cache ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _pc_map(scorer, arr, inc):
    """PatchCore scene z of arr. A scene smaller than one chip (an injection from a sharper tile) is mirror-padded to
    a chip, scored, and cut back: the padding only gives the chip its context, it is never scored."""
    from xenarch_mk18_script import CHIP, scene_heat
    h, w = arr.shape
    if h < CHIP or w < CHIP:
        big = np.pad(arr, ((0, max(0, CHIP - h)), (0, max(0, CHIP - w))), mode="reflect")
        _, z, *_ = scene_heat(scorer, big, inc)
        z = z[:h, :w]
    else:
        _, z, *_ = scene_heat(scorer, arr, inc)
    return z.astype(np.float16)


def _cue_maps(arr, body, m_px, lat, inc):
    from xenarch_mk18_cues import scene_cues, scene_sun
    az = scene_sun(arr, body, lat, inc)
    c = scene_cues(arr, az, m_px)
    return {k: v.astype(np.float16) for k, v in c.items()}


def cache(body, test_dir, feats):
    from xenarch_mk18_cues import site_lat
    from xenarch_mk18_script import load_gray, load_scorer, folder_info
    _, m_px = folder_info(TERRAIN[body])
    lats = site_lat()
    real = real_scenes(test_dir)
    inj = injection_scenes(body, m_px)
    logger.info(f"{body}: {len(real)} real hardware scenes · {len(inj)} injections (frames not in memory) at {m_px} m/px")
    d = CACHE / body
    (d / "real").mkdir(parents=True, exist_ok=True); (d / "inj").mkdir(parents=True, exist_ok=True)
    # scene definitions, so search needs no images
    meta = {"real": {k: {"info": info, "boxes": boxes} for k, _, info, boxes in real},
            "inj": {k: {"info": info, "box": box} for k, _, _, info, box in inj}, "m_px": m_px, "test": str(test_dir)}
    (d / "scenes.json").write_text(json.dumps(meta))
    t0 = time.time()
    for k, p, info, _ in real:                                   # cues: CPU
        f = d / "real" / f"{k}.cues.npz"
        if not f.exists():
            inc = float(info["incidence_deg"]) if info.get("incidence_deg") else None
            np.savez_compressed(f, **_cue_maps(load_gray(p), body, m_px, lats.get(info.get("site_id")), inc))
    for k, a, n, info, _ in inj:
        f = d / "inj" / f"{k}.cues.npz"
        if not f.exists():
            lat = float(info["lat"]) if info.get("lat") else None
            inc = float(info["incidence_deg"]) if info.get("incidence_deg") else None
            np.savez_compressed(f, **{f"{tw}_{c}": v for tw, arr in (("inj", a), ("nat", n))
                                      for c, v in _cue_maps(arr, body, m_px, lat, inc).items()})
    logger.info(f"   cue maps cached ({time.time() - t0:.0f}s)")
    for feat in feats:                                           # PatchCore: GPU
        bank = HERE / BANKS[body].format(f=feat)
        scorer, ck = load_scorer(bank)
        t0 = time.time()
        for k, p, info, _ in real:
            f = d / "real" / f"{k}.{feat}.npy"
            if not f.exists():
                inc = float(info["incidence_deg"]) if info.get("incidence_deg") else None
                np.save(f, _pc_map(scorer, load_gray(p), inc))
        for k, a, n, info, _ in inj:
            f = d / "inj" / f"{k}.{feat}.npz"
            if not f.exists():
                inc = float(info["incidence_deg"]) if info.get("incidence_deg") else None
                np.savez_compressed(f, inj=_pc_map(scorer, a, inc), nat=_pc_map(scorer, n, inc))
        logger.info(f"   PatchCore {feat} ({bank.name}) cached ({time.time() - t0:.0f}s)")
        del scorer


# ── search ────────────────────────────────────────────────────────────────────────────────────────────────────
def _pool(a):
    """Max-pool a scene map to the POOL-px grid (invalid = -inf stays -inf)."""
    a = np.asarray(a, np.float32)
    h, w = (a.shape[0] // POOL) * POOL, (a.shape[1] // POOL) * POOL
    return a[:h, :w].reshape(h // POOL, POOL, w // POOL, POOL).max(axis=(1, 3))


def _smooth(z, px):
    if not px:
        return z
    from scipy import ndimage
    valid = np.isfinite(z)
    s = ndimage.gaussian_filter(np.where(valid, z, 0), px / POOL) / np.maximum(ndimage.gaussian_filter(valid.astype(np.float32), px / POOL), 1e-3)
    return np.where(valid, s, -np.inf)


def _rz(a):
    valid = np.isfinite(a)
    v = a[valid]
    med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-6
    return np.where(valid, (a - med) / mad, -np.inf)


def _peaks(z):
    out, zz, s = [], z.copy(), SPACING // POOL
    for _ in range(N_PEAKS):
        i = int(np.argmax(zz)); cy, cx = divmod(i, zz.shape[1])
        if not np.isfinite(zz[cy, cx]):
            break
        zz[max(0, cy - s):cy + s, max(0, cx - s):cx + s] = -np.inf
        out.append((cy, cx))
    return out


def _rank(z, boxes):
    """(best object's hotspot rank or None, its margin over the top natural spot) on the pooled map."""
    pad = PAD / POOL
    pb = [[b[0] / POOL, b[1] / POOL, b[2] / POOL, b[3] / POOL] for b in boxes]
    natural = np.isfinite(z).copy()
    for x0, y0, x1, y1 in pb:
        natural[max(0, int(y0 - pad)):int(np.ceil(y1 + pad)), max(0, int(x0 - pad)):int(np.ceil(x1 + pad))] = False
    top_nat = float(z[natural].max()) if natural.any() else -np.inf
    peaks = _peaks(z)
    best = (None, -np.inf)
    for x0, y0, x1, y1 in pb:
        sub = z[int(y0):max(int(np.ceil(y1)), int(y0) + 1), int(x0):max(int(np.ceil(x1)), int(x0) + 1)]
        peak = float(sub[np.isfinite(sub)].max()) if np.isfinite(sub).any() else -np.inf
        rank = next((k for k, (cy, cx) in enumerate(peaks, 1) if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad), None)
        m = peak - top_nat
        if m > best[1]:
            best = (rank, m)
    return best


def _combine(maps, cfg):
    z = None
    for key in FEATS:
        w = cfg.get(f"w_{key}", 0.0)
        if w and key in maps:
            t = w * _rz(_smooth(maps[key], cfg["smooth_px"]))
            z = t if z is None else z + t
    valid = np.isfinite(z)
    for key, w in (("contrast", cfg["w_contrast"]), ("repeat", cfg["w_repeat"])):
        if w and key in maps:
            z = z + w * np.where(valid, maps[key], 0)
    return z


def _load(body):
    d = CACHE / body
    meta = json.loads((d / "scenes.json").read_text())
    real, inj = [], []
    for k, s in meta["real"].items():
        m = {}
        for feat in FEATS:
            if (d / "real" / f"{k}.{feat}.npy").exists():
                m[feat] = _pool(np.load(d / "real" / f"{k}.{feat}.npy"))
        c = np.load(d / "real" / f"{k}.cues.npz")
        for key in c.files:
            m[key] = _pool(c[key])
        boxes = [b for n, b in s["boxes"].items()]
        real.append(dict(key=k, maps=m, boxes=boxes, split=s["info"].get("split", ""), site=s["info"].get("site_id", k)))
    for k, s in meta["inj"].items():
        pair = {}
        for tw in ("inj", "nat"):
            m = {}
            for feat in FEATS:
                f = d / "inj" / f"{k}.{feat}.npz"
                if f.exists():
                    m[feat] = _pool(np.load(f)[tw])
            c = np.load(d / "inj" / f"{k}.cues.npz")
            for key in c.files:
                if key.startswith(tw + "_"):
                    m[key[len(tw) + 1:]] = _pool(c[key])
            pair[tw] = m
        inj.append(dict(key=k, maps=pair, box=s["box"], half=s["info"]["half"], kind=s["info"]["kind"]))
    return real, inj


def _metrics(cfg, real, inj):
    from sklearn.metrics import roc_auc_score
    out = {}
    for name, sel in (("tune", lambda s: s["split"] == "train"), ("report", lambda s: s["split"] == "validation")):
        rs = [s for s in real if sel(s)]
        if rs:
            ranks = [(s["site"],) + _rank(_combine(s["maps"], cfg), s["boxes"]) for s in rs]
            by = {}
            for site, r, m in ranks:
                by.setdefault(site, []).append(r)
            out[f"real_{name}_n"] = len(rs)
            out[f"real_{name}_rank1"] = float(np.mean([r == 1 for _, r, _ in ranks]))
            out[f"real_{name}_top3"] = float(np.mean([r is not None and r <= 3 for _, r, _ in ranks]))
            out[f"real_{name}_rank1_site"] = float(np.mean([np.mean([r == 1 for r in v]) for v in by.values()]))
            out[f"real_{name}_top3_site"] = float(np.mean([np.mean([r is not None and r <= 3 for r in v]) for v in by.values()]))
    for name, half in (("tune", 0), ("report", 1)):
        js = [s for s in inj if s["half"] == half]
        if js:
            zi = [_combine(s["maps"]["inj"], cfg) for s in js]
            zn = [_combine(s["maps"]["nat"], cfg) for s in js]
            ranks = [_rank(z, [s["box"]])[0] for z, s in zip(zi, js)]
            out[f"inj_{name}_n"] = len(js)
            out[f"inj_{name}_rank1"] = float(np.mean([r == 1 for r in ranks]))
            out[f"inj_{name}_top3"] = float(np.mean([r is not None and r <= 3 for r in ranks]))
            peak = lambda z: float(z[np.isfinite(z)].max())
            out[f"inj_{name}_auroc"] = float(roc_auc_score([0] * len(zn) + [1] * len(zi), [peak(z) for z in zn] + [peak(z) for z in zi]))
    out["objective"] = 0.5 * (out.get("real_tune_top3_site", 0) + out.get("inj_tune_top3", 0))
    return out


_W = {}


def _eval(cfg):
    return {**cfg, **_metrics(cfg, _W["real"], _W["inj"])}


def search(body, top):
    real, inj = _load(body)
    have = set(real[0]["maps"])
    logger.info(f"{body}: {len(real)} real scenes ({sum(s['split'] == 'train' for s in real)} at train locations) · "
                f"{len(inj)} injections ({sum(s['half'] == 0 for s in inj)} in the tuning half) · maps {sorted(have)}")
    keys = list(GRID)
    configs = []
    for vals in itertools.product(*(GRID[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        ws = [cfg[f"w_{f}"] for f in FEATS]
        if any(w and f not in have for w, f in zip(ws, FEATS)) or not any(ws):
            continue
        if sum(w > 0 for w in ws) == 1 and max(ws) != 1.0:
            continue                                             # one feature set alone: weight 1 (the scale is free)
        configs.append(cfg)
    zero = {k: 0.0 for k in GRID} | {"smooth_px": 0}
    baselines = [zero | {f"w_{f}": 1.0} for f in FEATS if f in have]
    t0 = time.time()
    _W.update(real=real, inj=inj)
    with multiprocessing.get_context("fork").Pool(_arg("--workers", 8, int)) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_eval, configs, chunksize=4), 1):
            rows.append(r)
            if i % 50 == 0:
                logger.info(f"   {i}/{len(configs)} configurations ({time.time() - t0:.0f}s)")
    rows.sort(key=lambda r: -r["objective"])
    out_csv = HERE / f"results/mk18_tune_{body}.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    base_rows = [next(r for r in rows if all(r[k] == b[k] for k in b)) for b in baselines]
    show = [f"w_{f}" for f in FEATS if f in have] + ["smooth_px", "w_contrast", "w_repeat"]
    fmt = lambda r: (" ".join(f"{k} {r[k]:g}" for k in show) +
                     f" | TUNE real top3/site {r.get('real_tune_top3_site', 0):.0%} #1/site {r.get('real_tune_rank1_site', 0):.0%}"
                     f" inj top3 {r.get('inj_tune_top3', 0):.0%} | REPORT real top3/site {r.get('real_report_top3_site', 0):.0%}"
                     f" #1/site {r.get('real_report_rank1_site', 0):.0%} inj top3 {r.get('inj_report_top3', 0):.0%}"
                     f" AUROC {r.get('inj_report_auroc', 0):.3f}")
    logger.info("Baselines (Mk18 today, same scoring):")
    for r in base_rows:
        logger.info("   " + fmt(r))
    logger.info(f"Best {top} by the tuning objective (selected on TUNE only; REPORT = never used to choose):")
    for r in rows[:top]:
        logger.info("   " + fmt(r))
    dash = HERE / "dashboard/mk18_tune.json"
    allj = json.loads(dash.read_text()) if dash.exists() else {}
    allj[body] = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "grid": GRID, "baselines": base_rows, "best": rows[:top],
                  "n_configs": len(rows)}
    dash.write_text(json.dumps(allj, indent=1))
    logger.info(f"Wrote {out_csv} ({len(rows)} configurations) and {dash}")
    return rows, base_rows


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("cache", "search") or "--help" in sys.argv:
        print(__doc__); sys.exit(0)
    body = _arg("--body", "moon")
    if sys.argv[1] == "cache":
        cache(body, _arg("--test", f"Test data/all-crops/{body}"), [f for f in _arg("--banks", "base,l1l2").split(",") if f and f != "none"])
    else:
        search(body, _arg("--top", 10, int))
