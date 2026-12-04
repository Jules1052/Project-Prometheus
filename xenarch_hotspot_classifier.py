"""
Hotspot classifier: is a PatchCore hotspot hardware or natural terrain? (the learned scorer on top of Mk18)

    .venv/bin/python xenarch_hotspot_classifier.py --body moon|mars [--bank PATH] [--jitter 3]

PatchCore finds what is unusual; on real scenes the most unusual spots are fresh craters and boulders, and a 4-px
lander scores no higher. This classifier looks only at the spots PatchCore proposes and learns the difference from
labelled examples:

  positives   hardware chips of the classifier set (data/classifier-set, train split: real boxes + synthetic
              injections), centred on the box, plus `--jitter` copies shifted by up to 12 px (a hotspot is rarely
              dead on the object)
  negatives   natural chips of the same set (orbital terrain, before-arrival, injection twins, Earth analogues),
              centred on their own PatchCore hotspots (the hard cases: what the detector would propose) and once
              at a random point; plus scene-level hard negatives: the top 30 PatchCore hotspots of every whole
              before-arrival crop (hardware sites imaged before landing) at a train location and the top 15 of up to
              120 memory terrain tiles, which is what the classifier has to reject in a real scene
  features    frozen ImageNet ResNet18, global-pooled over three centred windows (32, 64, 128 px at the body's
              fixed scale, each enlarged to 112 px) -> 1536 numbers
  model       standardised logistic regression; C picked by grouped 5-fold cross-validation on the train split
              (groups = 10 km location or frame), on average precision

Validation (never trained on): the set's validation split (whole 10 km locations held out) and the calibrated
injections of validation frames, each against natural chips at their hotspots. Saved to
data/models/xenarch_hotspot_clf_<body>.pt; Mk18 uses it with --classifier auto and reports p_hardware next to the
PatchCore score, never blended.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import xenarch_mk18_script as mk

CLS = Path("data/classifier-set")
CROPS = Path("data/artifact-site-images")
LABELS = Path("data/artifact-site-labels/metadata.csv")
NOT_NEGATIVE = {"mars/spirit/ESP_012787_1650.png"}     # labelled before_arrival but already shows Spirit (README)
WINDOWS = (32, 64, 128)
EMB = 112
WIN = 256
SEED = 7


def default_path(body):
    return Path("data/models") / f"xenarch_hotspot_clf_{body}.pt"


def default_bank(body):
    """The most recent base-feature Mk18 bank at the body's fixed scale (hard negatives come from it)."""
    from xenarch_fixed_scale import target
    cands = sorted(Path("data/models").glob(f"xenarch_mk18_bank_{body}-{target(body):g}m-*.pt"),
                   key=lambda p: (not p.stem.endswith("-base"), -p.stat().st_mtime))
    if not cands:
        raise SystemExit(f"no Mk18 bank for {body}: run xenarch_mk18_script.py --data data/terrain-fixed-scale/{body} first")
    return cands[0]


class Embedder:
    def __init__(self, device):
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        self.net, self.device = net.to(device).eval(), device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, wins, batch=64):
        """(N, 256, 256) normalised windows centred on the candidate -> (N, 1536)."""
        out = []
        for i in range(0, len(wins), batch):
            x = torch.from_numpy(np.stack(wins[i:i + batch])[:, None]).float().to(self.device)
            parts = []
            for w in WINDOWS:
                o = (WIN - w) // 2
                c = F.interpolate(x[..., o:o + w, o:o + w], size=(EMB, EMB), mode="bilinear", align_corners=False)
                parts.append(self.net((c.repeat(1, 3, 1, 1) - self.mean) / self.std))
            out.append(torch.cat(parts, 1).cpu())
        return torch.cat(out).numpy()


def window(arr, cy, cx, side=WIN):
    """side × side window of `arr` centred on (cy, cx), reflect-padded past the edges."""
    h = side // 2
    a = np.pad(arr, h, mode="reflect")
    return a[int(cy):int(cy) + side, int(cx):int(cx) + side]


def hotspots(maps, n=2, sep=3):
    """Pixel centres (cy, cx) of the n hottest interior patches of a (32, 32) map, at least `sep` patches apart."""
    m = mk.interior(maps).copy()
    out = []
    for _ in range(n):
        py, px = np.unravel_index(np.argmax(m), m.shape)
        if not np.isfinite(m[py, px]):
            break
        out.append(((py + mk.EDGE) * mk.PATCH + mk.PATCH // 2, (px + mk.EDGE) * mk.PATCH + mk.PATCH // 2))
        m[max(0, py - sep):py + sep + 1, max(0, px - sep):px + sep + 1] = -np.inf
    return out


class HotspotClassifier:
    def __init__(self, state, device):
        self.s, self.m_px, self.body = state, float(state["m_px"]), state["body"]
        self.emb = Embedder(device)

    @classmethod
    def load(cls, path, device=None):
        return cls(torch.load(path, weights_only=False, map_location="cpu"), device or mk.pick_device())

    def prob_features(self, X):
        z = (X - self.s["mean"]) / self.s["scale"]
        return 0.5 * (1 + np.tanh((z @ self.s["coef"] + self.s["intercept"]) / 2))        # stable sigmoid

    def prob(self, arr, centers, m_px=None):
        """P(hardware) at each (cy, cx) of a scene `arr` (raw grey values) at `m_px` (default: the classifier's)."""
        m_px = m_px or self.m_px
        side = max(8, round(WIN * self.m_px / m_px))
        wins = []
        for cy, cx in centers:
            w = window(arr, cy, cx, side).astype(np.float32)
            if side != WIN:
                w = np.asarray(Image.fromarray(w).resize((WIN, WIN), Image.LANCZOS), dtype=np.float32)
            wins.append(mk.normalize(w))
        return self.prob_features(self.emb(wins)) if wins else np.zeros(0)


def _rows(body, split):
    rows = [r for r in csv.DictReader((CLS / "metadata.csv").open())
            if r["scale_set"].lower() == body and r["split"] == split and r["low_signal"] != "yes"]
    return [r for r in rows if r["target"] == "hardware"], [r for r in rows if r["target"] == "natural"]


def _load(r):
    return np.asarray(Image.open(CLS / r["file_name"]).convert("L"), dtype=np.float32)


def build_examples(body, split, scorer, emb, jitter, rng):
    """Feature matrix, labels and CV groups: hardware centred (+ jittered), natural at hotspots + a random point."""
    pos, neg = _rows(body, split)
    wins, y, groups, kinds = [], [], [], []
    for r in pos:
        a = _load(r)
        cy = (float(r["box_y_min"]) + float(r["box_y_max"])) / 2
        cx = (float(r["box_x_min"]) + float(r["box_x_max"])) / 2
        for j in range(1 + (jitter if split == "train" else 0)):
            dy, dx = (0, 0) if j == 0 else rng.uniform(-12, 12, 2)
            wins.append(mk.normalize(window(a, cy + dy, cx + dx)))
            y.append(1); groups.append(r["location_id"] or r["frame_id"]); kinds.append(r["source"])
    chips = [mk.normalize(_load(r)) for r in neg]
    inc = [float(r["incidence_deg"]) if r["incidence_deg"] else np.nan for r in neg]
    maps = scorer.score_maps(chips, inc=inc)
    for r, a, m in zip(neg, chips, maps):
        g = r["location_id"] or r["frame_id"] or r["file_name"]
        for cy, cx in hotspots(m) + [tuple(rng.integers(40, WIN - 40, 2))]:
            wins.append(mk.normalize(window(a, cy, cx)))
            y.append(0); groups.append(g); kinds.append(r["source"])
    return emb(wins), np.array(y), np.array(groups), np.array(kinds)


def scene_negatives(body, split, m_px, scorer, emb, rng, terrain_tiles=120):
    """Windows at the top PatchCore hotspots of whole natural scenes: before-arrival crops whose 10 km location is in
    `split` (top 30 each) and, for train, memory terrain tiles of the fixed-scale set (top 15 each)."""
    from xenarch_fixed_scale import resample, usable
    loc = {r["object_id"]: r["split"] for r in csv.DictReader(LABELS.open())} if LABELS.exists() else {}
    scenes = []
    for r in csv.DictReader((CROPS / "metadata.csv").open()):
        if (r["label"] == "before_arrival" and r["body"].lower() == body and r["file_name"] not in NOT_NEGATIVE
                and loc.get(r["site_id"]) == split and usable(r["resolution_m_px"], body)):
            a = np.asarray(Image.open(CROPS / r["file_name"]).convert("L"))
            scenes.append((resample(a, r["resolution_m_px"], m_px).astype(np.float32),
                           float(r["incidence_deg"] or "nan"), r["frame_id"], 30))
    n_ba = len(scenes)
    if split == "train":
        d = Path(f"data/terrain-fixed-scale/{body}")
        rows = [r for r in csv.DictReader((d / "metadata.csv").open()) if r["split"] == "train"]
        for i in rng.permutation(len(rows))[:terrain_tiles]:
            r = rows[i]
            scenes.append((np.asarray(Image.open(d / r["file_name"]).convert("L"), np.float32),
                           float(r["incidence_deg"] or "nan"), r["frame_id"], 15))
    wins, groups = [], []
    for arr, inc, frame, n in scenes:
        if min(arr.shape) < mk.CHIP:
            continue
        _, z, *_ = mk.scene_heat(scorer, arr, inc)
        for cy, cx in mk.scene_peaks(z, n):
            wins.append(mk.normalize(window(arr, cy, cx)))
            groups.append(frame)
    print(f"   scene hard negatives ({split}): {n_ba} before-arrival crops + {len(scenes) - n_ba} terrain tiles "
          f"-> {len(wins)} hotspot windows")
    return (emb(wins) if wins else np.zeros((0, 512 * len(WINDOWS)))), np.array(groups)


def injection_examples(body, m_px, scorer, emb):
    """Validation-split calibrated injections centred on the object, and their natural twins at their hotspot."""
    train_frames = {r["frame_id"] for r in csv.DictReader((mk.INJECTIONS / "metadata.csv").open()) if r["split"] == "train"}
    inj = mk.injection_set(body, m_px, train_frames)
    if not inj:
        return None
    wins, y = [], []
    for c, m in zip(inj["injected"], inj["masks"]):
        ys, xs = np.where(m)
        wins.append(mk.normalize(window(c, ys.mean(), xs.mean()))); y.append(1)
    for c, mp in zip(inj["natural"], scorer.score_maps(inj["natural"], inc=inj["inc"])):
        cy, cx = hotspots(mp, 1)[0]
        wins.append(mk.normalize(window(c, cy, cx))); y.append(0)
    return emb(wins), np.array(y)


def report(name, y, p):
    auroc, ap = roc_auc_score(y, p), average_precision_score(y, p)
    print(f"   {name:<46} AUROC {auroc:.3f} · AUPRC {ap:.3f} (base rate {y.mean():.2f}) · "
          f"{int(y.sum())} hardware / {int((1 - y).sum())} natural")
    return {"auroc": float(auroc), "auprc": float(ap), "pos": int(y.sum()), "neg": int((1 - y).sum())}


def train(body, bank=None, jitter=3):
    from xenarch_fixed_scale import target
    rng = np.random.default_rng(SEED)
    device = mk.pick_device()
    bank = Path(bank) if bank else default_bank(body)
    scorer, _ = mk.load_scorer(bank, device)
    emb = Embedder(device)
    m_px = target(body)
    print(f"{body}: hard negatives from {bank} · features {WINDOWS} px windows at {m_px} m/px")

    X, y, g, kinds = build_examples(body, "train", scorer, emb, jitter, rng)
    Xs, gs = scene_negatives(body, "train", m_px, scorer, emb, rng)
    X, y, g = np.r_[X, Xs], np.r_[y, np.zeros(len(Xs), int)], np.r_[g, gs]
    kinds = np.r_[kinds, np.full(len(Xs), "scene-hotspot")]
    print(f"   train: {int(y.sum())} hardware windows, {int((1 - y).sum())} natural windows, {len(set(g))} groups")
    best = None
    for C in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        ps = np.zeros(len(y))
        for tr, te in GroupKFold(min(5, len(set(g)))).split(X, y, g):
            sc = StandardScaler().fit(X[tr])
            lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            ps[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        ap = average_precision_score(y, ps)
        print(f"   C {C:<6} grouped CV AUPRC {ap:.3f} · AUROC {roc_auc_score(y, ps):.3f}")
        if best is None or ap > best[1]:
            best = (C, ap)
    C = best[0]
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    state = {"body": body, "m_px": m_px, "windows": WINDOWS, "emb": EMB, "C": C, "bank": str(bank),
             "mean": sc.mean_, "scale": sc.scale_, "coef": lr.coef_[0], "intercept": float(lr.intercept_[0]),
             "n_train": {"hardware": int(y.sum()), "natural": int((1 - y).sum())}, "cv_auprc": float(best[1])}
    clf = HotspotClassifier(state, device)

    print(f"   validation (whole 10 km locations held out; natural windows at hotspots and random points):")
    Xv, yv, _, kv = build_examples(body, "validation", scorer, emb, 0, rng)
    pv = clf.prob_features(Xv)
    metrics = {"classifier_set_validation": report("classifier-set validation, all", yv, pv)}
    for src in sorted(set(kv[yv == 0])):
        sel = (yv == 1) | (kv == src)
        metrics[f"vs_{src}"] = report(f"  hardware vs {src}", yv[sel], pv[sel])
    Xsv, _ = scene_negatives(body, "validation", m_px, scorer, emb, rng)
    if len(Xsv):
        ps = clf.prob_features(Xsv)
        metrics["vs_scene_hotspots"] = report("  hardware vs scene hotspots (before-arrival)",
                                              np.r_[np.ones((yv == 1).sum()), np.zeros(len(ps))], np.r_[pv[yv == 1], ps])
    ie = injection_examples(body, m_px, scorer, emb)
    if ie:
        metrics["injections_validation"] = report("calibrated injections (validation frames) vs twins", ie[1],
                                                  clf.prob_features(ie[0]))
    state["validation"] = metrics
    out = default_path(body)
    torch.save(state, out)
    print(f"   saved {out} (C {C})")
    return state


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv or "--body" not in sys.argv:
        print(__doc__); sys.exit(0)
    arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    train(arg("--body"), arg("--bank"), int(arg("--jitter", 3)))
