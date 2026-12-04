"""
Real-hardware test scenes for Mk18's hardware check, one folder per body, at the body's fixed scale.

    .venv/bin/python xenarch_test_scenes.py [--body mars|moon|all] [--out "Test data"] [--per-site 1] [--m-px 0.5]

For every hardware site with at least one high-confidence COCO box (artifact-site-catalog/annotations/
boxes_coco.json), takes the crop(s) with the most high-confidence boxes, resamples them to TARGET_M_PX
(xenarch_fixed_scale: Moon 1.0, Mars 0.5 m/px; crops coarser than MAX_UPSAMPLE allows are left out) and writes
    <out>/<body>/<site>_<frame>.png
    <out>/<body>/truth.json   {scene: {"<category> (<confidence>)": [x0, y0, x1, y1]}}
    <out>/<body>/metadata.csv file_name, site_id, frame_id, incidence_deg, resolution_m_px, split (the trace-label
                              set's split of the scene's 10 km location: "validation" scenes were never seen by the
                              hotspot classifier, "train" ones were)
--m-px builds a scene set at another scale into <out>/<body>-<m>m (e.g. Moon at 0.5 m/px: "Test data/moon-0.5m").
Every box of the crop goes in truth.json, whatever its confidence, so a medium box is never counted as natural
terrain by the check. Score with:  xenarch_mk18_script.py --data data/terrain-fixed-scale/<body> --test "Test data/<body>"
These are test scenes only: no hardware crop is in any natural-terrain memory set.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import xenarch_fixed_scale as fs
from xenarch_fixed_scale import resample, target, usable

Image.MAX_IMAGE_PIXELS = None
COCO = Path("artifact-site-catalog/annotations/boxes_coco.json")
CROPS = Path("data/artifact-site-images")
RANK = {"high": 0, "medium": 1, "low": 2}
LABELS = Path("data/artifact-site-labels/metadata.csv")


def location_split():
    """{site_id: train | validation} from the trace-label set (split per 10 km location)."""
    if not LABELS.exists():
        return {}
    return {r["object_id"]: r["split"] for r in csv.DictReader(LABELS.open())}


def _arg(flag, default, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def build(body, out, per_site=1, m_px=None):
    if m_px:
        fs.TARGET_M_PX[body.capitalize()] = m_px
    coco = json.loads(COCO.read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)

    by_site = defaultdict(list)
    for iid, anns in by_img.items():
        im = imgs[iid]
        n_high = sum(a.get("confidence") == "high" for a in anns)
        if im["body"].lower() != body or not n_high or not usable(im["resolution_m_px"], body):
            continue
        by_site[im["site_id"]].append((-n_high, -sum(a["area"] for a in anns), im["file_name"], iid))

    dst = Path(out) / (f"{body}-{m_px:g}m" if m_px else body)
    splits, meta = location_split(), []
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.png"):
        old.unlink()
    truth = {"_about": "Known hardware in each scene as pixel boxes [x0, y0, x1, y1] at the body's fixed scale, from "
                       "the COCO boxes (confidence in the name). Built by xenarch_test_scenes.py; do not edit by hand."}
    for site in sorted(by_site):
        for *_, iid in sorted(by_site[site])[:per_site]:
            im = imgs[iid]
            f = float(im["resolution_m_px"]) / target(body)
            a = np.asarray(Image.open(CROPS / im["file_name"]).convert("L"))
            r = resample(a, im["resolution_m_px"], target(body))
            stem = f"{site}_{im['frame_id']}"
            Image.fromarray(r).save(dst / f"{stem}.png")
            boxes = {}
            for ann in sorted(by_img[iid], key=lambda a: RANK.get(a.get("confidence"), 3)):
                x, y, w, h = ann["bbox"]
                x0, y0 = int(np.floor(x * f)), int(np.floor(y * f))
                box = [x0, y0, max(x0 + 1, int(np.ceil((x + w) * f))), max(y0 + 1, int(np.ceil((y + h) * f)))]
                name, k = f"{cats[ann['category_id']]} ({ann.get('confidence', '?')})", 2
                while name in boxes:
                    name, k = f"{cats[ann['category_id']]} #{k} ({ann.get('confidence', '?')})", k + 1
                boxes[name] = box
            truth[stem] = boxes
            meta.append({"file_name": f"{stem}.png", "site_id": site, "frame_id": im["frame_id"],
                         "incidence_deg": im.get("incidence_deg", ""), "resolution_m_px": target(body),
                         "source_resolution_m_px": im["resolution_m_px"], "split": splits.get(site, "")})
    (dst / "truth.json").write_text(json.dumps(truth, indent=1))
    fs.write_csv(dst / "metadata.csv", meta, list(meta[0]) if meta else ["file_name"])
    n_obj = sum(len(v) for k, v in truth.items() if k != "_about")
    n_val = sum(r["split"] == "validation" for r in meta)
    print(f"{body}: {len(truth) - 1} scenes ({n_val} at validation locations), {n_obj} boxes at {target(body)} m/px -> {dst}/")


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__); sys.exit(0)
    which = _arg("--body", "mars")
    for b in (["moon", "mars"] if which == "all" else [which]):
        build(b, _arg("--out", "Test data"), _arg("--per-site", 1, int), _arg("--m-px", None, float))
