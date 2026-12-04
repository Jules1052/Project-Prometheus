"""
Technosignature Detection: Xenarch Mk18 - PatchCore Edition
============================================================

What changed from Mk15:
✓ No VAE. Mk15's VAE rebuilt a blur of every chip, so its error was high on all natural
  texture and scored no better than a plain Gaussian blur (AUROC ≈ 0.51-0.56).
✓ PatchCore scoring: a pretrained ResNet18 describes every 8×8 patch (layer2 + layer3
  features); a memory bank keeps descriptions of natural terrain; a patch's anomaly score is
  its distance to the nearest remembered patch. Nothing is trained.
✓ Per-patch heatmap: anomalies are located inside the chip, not just flagged per chip.
✓ Held-out validation on whole images never seen by the memory bank, with two object
  strengths (subtle, as Mk15; obvious lander-sized blocks) + localisation check.
✓ Confidence = share of natural validation chips that score lower (a calibrated percentile).

Usage:
    python xenarch_mk18_script.py [--data DIR] [--test DIR] [--bank 30000] [--per-chip 24] [--hand 0]
                                  [--scene-z 6] [--reuse] [--backbone PATH]
                                  [--features base|l1l2|up2] [--sun-bins auto|E1,E2] [--classifier PATH|auto]
                                  [--heatmap-dir DIR] [--memory-frac 0.5] [--smooth-px 4 --contrast 1 --repeat 0]

    --data    one image folder, or several separated by commas (searched recursively). Each folder is split
              on its own, by source image (tiles of one image/observation never straddle memory and validation):
              the `split` column of its metadata.csv when it has one (fixed, the same on every machine), else
              a seeded 10% of the sources;
              AUROC is reported per folder, the first folder's being the headline number.
    --backbone ResNet18 weights fine-tuned by xenarch_mk18_finetune.py (default: ImageNet)
    --test    folder of test scenes (+ truth.json with known hardware boxes; xenarch_test_scenes.py builds
              "Test data/moon" and "Test data/mars" from the COCO boxes at the fixed scale)
    --reuse   rescan with the memory bank saved in data/models (skips building it)
              The bank is saved per data set: data/models/xenarch_mk18_bank_<first data folder name>.pt
    --scene-z flag a hotspot when it is this many robust σ above the rest of its own image

    --features base: layer2 + layer3, one feature per 8 px (default) · l1l2: layer1 + layer2, one per 4 px
              (finer: small objects are not averaged away) · up2: base on the chip enlarged 2×
              · dino / dino4: DINOv2 ViT-S/14 patch tokens (needs transformers), one per 8 / 4 px
    --sun-bins one memory bank per solar incidence range; each chip is scored against the bank of its own sun
              (incidence from metadata.csv). auto = tertiles of the memory images' incidence; or edges in degrees
    --classifier hotspot classifier from xenarch_hotspot_classifier.py (auto = the one for this body): every
              hotspot also gets p_hardware, reported next to the PatchCore score (never blended), and the hardware
              check ranks hotspots both ways
    --memory-frac build the memory from this random share of the memory frames (whole frames; validation, injections
              and test unchanged): a learning curve, to see whether more natural terrain would help
    --smooth-px / --contrast / --repeat  hotspots are ranked on the scene z smoothed by this Gaussian (px) plus the cue maps
              of xenarch_mk18_cues.py with these weights (contrast: bright body + black shadow down-sun; repeat: a line or two
              parallel lines). Picked by xenarch_mk18_tune.py; Moon best: --features dino --smooth-px 4 --contrast 1. Only the
              test scenes use them: the chip-level validation (AUROC) is PatchCore alone. 0 = off (default)
    --heatmap-dir write the scene heatmaps there instead of dashboard/heatmaps + results/mk18 (for big test sets)

    Validation: held-out natural chips from images the memory never saw, (a) with an obvious lander-sized block
    (sanity check) and (b) the calibrated injections of xenarch_inject.py whose frame is not in memory (the realistic
    test: AUROC against the same terrain without the object). Test scenes with truth.json get the real-hardware check.

    --hand sets how much the hand-crafted patch features (gradient, edge sharpness, contrast,
    edge straightness) count next to the CNN features; 0 turns them off.
"""

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

from xenarch_live import LiveRun

Image.MAX_IMAGE_PIXELS = None
CHIP = 256
PATCH = 8                      # layer2 stride: one feature per 8×8 pixels -> 32×32 map per chip
EDGE = 2                       # patches at a chip's border see zero padding, not terrain: ignore them
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SEED = 7


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ============================================
# 1. IMAGES -> CHIPS
# ============================================

def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def normalize(chip):
    """Robust [0, 1] stretch, same as Mk15's LunarDataset."""
    lo, hi = np.percentile(chip, [1, 99])
    return np.clip((chip - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def tile(arr, full=False, stride=CHIP):
    """Yield (y, x, chip). full=True also covers the right/bottom edge."""
    h, w = arr.shape
    if h < CHIP or w < CHIP:
        return
    ys, xs = list(range(0, h - CHIP + 1, stride)), list(range(0, w - CHIP + 1, stride))
    if full:
        ys += [h - CHIP] if ys[-1] != h - CHIP else []
        xs += [w - CHIP] if xs[-1] != w - CHIP else []
    for y in ys:
        for x in xs:
            yield y, x, arr[y:y + CHIP, x:x + CHIP]


def natural_chips(paths, on_image=None):
    """Normalized chips from natural-terrain images, skipping flat ones (as Mk15)."""
    for i, p in enumerate(paths, 1):
        if on_image:
            on_image(i, len(paths))
        try:
            arr = load_gray(p)
        except Exception as e:
            logger.warning(f"skip {p.name}: {e}")
            continue
        for _, _, c in tile(arr):
            if c.std() >= 5:
                yield normalize(c)


def incidence_of(folder):
    """{image path: solar incidence (deg)} from a folder's metadata.csv; empty when it has none."""
    meta = Path(folder) / "metadata.csv"
    if not meta.exists():
        return {}
    out = {}
    for r in csv.DictReader(meta.open()):
        try:
            out[Path(folder) / r["file_name"]] = float(r.get("incidence_deg") or "nan")
        except ValueError:
            pass
    return out


def folder_info(folder):
    """(body, m/px) of a fixed-scale folder from its metadata.csv, else (folder name, None)."""
    meta = Path(folder) / "metadata.csv"
    if meta.exists():
        rows = list(csv.DictReader(meta.open()))
        if rows and rows[0].get("body") and rows[0].get("resolution_m_px"):
            return rows[0]["body"].lower(), float(np.median([float(r["resolution_m_px"]) for r in rows]))
    return Path(folder).name.lower(), None


def natural_chips_inc(paths, inc, on_image=None):
    """(chip, incidence) pairs: natural_chips plus each image's solar incidence (nan when unknown)."""
    for i, p in enumerate(paths, 1):
        for c in natural_chips([p], on_image=on_image and (lambda *_: on_image(i, len(paths)))):
            yield c, inc.get(p, float("nan"))


INJECTIONS = Path("data/synthetic-injections")


def injection_set(body, m_px, memory_frames, limit=300):
    """Calibrated injections (xenarch_inject.py) of `body` whose frame is not in the memory, at `m_px`: a 256-px chip
    around each object, its natural twin (same terrain, no object), object + shadow mask, incidence. None if absent."""
    from xenarch_fixed_scale import resample, window
    meta = INJECTIONS / "metadata.csv"
    if m_px is None or not meta.exists():
        return None
    out = {"injected": [], "natural": [], "masks": [], "inc": []}
    for r in csv.DictReader(meta.open()):
        src = float(r["resolution_m_px"])
        if r["body"].lower() != body or r["frame_id"] in memory_frames or src > m_px * 1.1 + 1e-9:
            continue
        f = src / m_px
        ims = [resample(np.asarray(Image.open(INJECTIONS / r[k]).convert("L")), src, m_px)
               for k in ("natural_file", "file_name")]
        m = np.asarray(Image.open(INJECTIONS / r["mask_file"]))
        m = np.asarray(Image.fromarray(((m == 1) | (m == 2)).astype(np.uint8)).resize(ims[0].shape[::-1], Image.NEAREST)) > 0
        w = window(ims[0], float(r["x_center"]) * f, float(r["y_center"]) * f, CHIP)
        if w is None or not m.any():
            continue
        x0, y0 = w
        cut = lambda a: a[y0:y0 + CHIP, x0:x0 + CHIP]
        if not cut(m).any():
            continue
        out["natural"].append(normalize(cut(ims[0]).astype(np.float32)))
        out["injected"].append(normalize(cut(ims[1]).astype(np.float32)))
        out["masks"].append(cut(m))
        out["inc"].append(float(r["incidence_deg"] or "nan"))
        if len(out["masks"]) >= limit:
            break
    return out if out["masks"] else None


SOURCE_SUFFIX = re.compile(r"(_(RED|IR|BG)\d+_\d)(_[a-z0-9-]+)?$|^(M\d+[LRC][CE])_.*$")


def source_of(path):
    """Id of the image a file was cut from: tiles of one HiRISE observation (ESP_…_RED5_0) or of one
    LROC product (M…LC_target_k) share it, so a split by source keeps neighbours on one side.
    HiRISE tiles may end with their sub-landform (ESP_…_RED5_0_dunes)."""
    stem = re.sub(r"_browse$", "", Path(path).stem)
    m = SOURCE_SUFFIX.search(stem)
    if not m:
        return stem
    return m.group(4) if m.group(4) else stem[:m.start()]


def split_from_metadata(folder, imgs):
    """(validation, memory) from the `split` column of the folder's metadata.csv (the HF dataset's fixed split,
    chosen per source image), or None when the folder has none or it does not list every image."""
    meta = Path(folder) / "metadata.csv"
    if not meta.exists():
        return None
    split = {r["file_name"]: r.get("split") for r in csv.DictReader(meta.open())}
    rel = [str(p.relative_to(folder)) for p in imgs]
    if not all(split.get(r) in ("train", "validation") for r in rel):
        return None
    return ([p for p, r in zip(imgs, rel) if split[r] == "validation"],
            [p for p, r in zip(imgs, rel) if split[r] == "train"])


def split_by_source(imgs, frac, rng):
    """(validation, memory) lists with whole sources on one side; about `frac` of the sources validate."""
    groups = {}
    for p in imgs:
        groups.setdefault(source_of(p), []).append(p)
    keys = sorted(groups)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * frac)))
    return ([p for k in keys[:n_val] for p in groups[k]], [p for k in keys[n_val:] for p in groups[k]])


# ============================================
# 2. SYNTHETIC OBJECTS (validation only)
# ============================================

def inject_obvious(chip, rng):
    """Lander-sized solid block, 30-60 px, fully bright (sunlit) or fully dark (shadow)."""
    s = int(rng.integers(30, 60))
    cy, cx = (int(v) for v in rng.integers(s, CHIP - s, 2))
    mask = np.zeros_like(chip, dtype=bool)
    mask[cy - s // 2:cy + s // 2, cx - s // 3:cx + s // 3] = True
    out = chip.copy()
    out[mask] = float(rng.choice([0.0, 1.0]))
    return out, mask


# ============================================
# 3. HAND-CRAFTED PATCH FEATURES (Mk15's gradient / contrast / sharp-edge ideas)
# ============================================

HAND_NAMES = ("gradient", "edge_sharpness", "contrast", "edge_straightness")


def handcrafted(x):
    """(B, 1, 256, 256) -> (B, 4, 32, 32), one value per 8×8 patch:
    gradient = mean Sobel magnitude · edge_sharpness = max Sobel magnitude ·
    contrast = local std · edge_straightness = structure-tensor coherence (1 = one straight edge
    direction, as on a lander deck or a track; ~0 = texture pointing every way, as on regolith)."""
    k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device) / 8
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(xp, k.view(1, 1, 3, 3)), F.conv2d(xp, k.t().reshape(1, 1, 3, 3))
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)
    avg = lambda t: F.avg_pool2d(t, PATCH)
    jxx, jyy, jxy = avg(gx * gx), avg(gy * gy), avg(gx * gy)
    return torch.cat([
        avg(mag),
        F.max_pool2d(mag, PATCH),
        torch.sqrt(torch.clamp(avg(x * x) - avg(x) ** 2, min=1e-8)),
        torch.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-8),
    ], 1)


# ============================================
# 4. PATCHCORE SCORER
# ============================================

FEATURES = ("base", "l1l2", "up2", "dino", "dino4")
DINO = {"dino": 448, "dino4": 896}       # chip enlarged to this (14-px ViT patches = 8 or 4 chip px)
DINO_MODEL = "facebook/dinov2-small"
GRID = CHIP // PATCH                    # 32: score maps are always reported on the 8-px grid


class PatchCoreScorer:
    """Memory of natural-terrain patch features; anomaly = distance to the nearest known patch.
    features: base (layer2 + layer3, 8-px patches) · l1l2 (layer1 + layer2, 4-px) · up2 (base on the chip enlarged 2×).
    dino / dino4: DINOv2 ViT-S/14 last-layer patch tokens (L2-normalised: distance = cosine), chip enlarged to 448 /
    896 px so one token covers 8 / 4 chip px.
    Fine features (l1l2, up2, dino4) are compared at 4 px and their distance map max-pooled back to the 8-px grid.
    sun_edges: one memory bank per solar-incidence range; a chip of unknown incidence uses all of them."""

    def __init__(self, device, bank_size=30000, per_chip=24, proj_dim=128, hand_weight=0.0, backbone=None,
                 features="base", sun_edges=()):
        if features not in FEATURES:
            raise SystemExit(f"--features must be one of {FEATURES}")
        self.device, self.bank_size, self.per_chip, self.proj_dim = device, bank_size, per_chip, proj_dim
        self.hand_weight = hand_weight          # 0 = CNN features only
        self.features, self.sun_edges = features, [float(e) for e in sun_edges]
        self.hand_mu = self.hand_sd = None
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        self.net = torchvision.models.resnet18(weights=weights)
        if backbone:                            # fine-tuned on natural planetary chips (xenarch_mk18_finetune.py)
            state = torch.load(backbone, map_location="cpu", weights_only=False)
            self.net.load_state_dict(state.get("resnet18", state), strict=False)
        self.net = self.net.to(device).eval()
        if features in DINO:
            from transformers import AutoModel
            self.vit = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.bank = None                        # all memory (the union of the sun banks when there are several)
        self.banks = None                       # one bank per sun range, or None
        self.pool_size = 0
        self.live = None                        # optional LiveRun for coreset progress

    # ---- sun ranges
    def sun_bin(self, inc):
        """Index of the incidence range of each value (-1 when unknown or no ranges)."""
        inc = np.asarray(inc, dtype=np.float64)
        if not self.sun_edges:
            return np.full(inc.shape, -1)
        return np.where(np.isfinite(inc), np.searchsorted(self.sun_edges, inc, side="right"), -1)

    # ---- features
    @torch.no_grad()
    def describe(self, x):
        """Patch descriptors used for the nearest-neighbour search: CNN + weighted hand-crafted z-scores."""
        x = x.to(self.device)
        f = self.cnn_features(x)
        if not self.hand_weight:
            return f
        h = self.hand_z(x)
        return torch.cat([f, self.hand_weight * F.interpolate(h, size=f.shape[-2:], mode="nearest")], 1)

    @torch.no_grad()
    def hand_raw(self, x):
        return F.avg_pool2d(handcrafted(x.to(self.device)), 3, stride=1, padding=1)

    @torch.no_grad()
    def hand_z(self, x):
        """(B, 4, 32, 32) hand-crafted features as z-scores against natural terrain."""
        return (self.hand_raw(x) - self.hand_mu) / self.hand_sd

    @torch.no_grad()
    def cnn_features(self, x):
        """(B, 1, 256, 256) in [0, 1] -> (B, C, 32 or 64, 32 or 64), 3×3 local average."""
        x = x.to(self.device)
        if self.features in DINO:
            side = DINO[self.features]
            x = F.interpolate(x, size=(side, side), mode="bicubic", align_corners=False).clamp(0, 1)
            x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
            tok = self.vit(pixel_values=x).last_hidden_state[:, 1:]      # drop CLS: (B, (side/14)², 384)
            g = side // 14
            return F.normalize(tok, dim=-1).transpose(1, 2).reshape(x.shape[0], -1, g, g)
        if self.features == "up2":
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l1 = n.layer1(x)
        l2 = n.layer2(l1)
        if self.features == "l1l2":
            f = torch.cat([l1, F.interpolate(l2, size=l1.shape[-2:], mode="bilinear", align_corners=False)], 1)
        else:
            l3 = n.layer3(l2)
            f = torch.cat([l2, F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)], 1)
        return F.avg_pool2d(f, 3, stride=1, padding=1)

    # ---- memory
    def fit(self, items, batch=32):
        """items: (chip, incidence) pairs. Sample patches from every natural chip (4× as many on a fine grid, the
        same density), then keep a greedy coreset of `bank_size` per sun range (one range without sun_edges)."""
        g = torch.Generator().manual_seed(SEED)
        pool, incs, buf, n_chips = [], [], [], 0
        for c, inc in items:
            buf.append((c, inc))
            if len(buf) == batch:
                pool.append(self._sample(buf, g, incs)); n_chips += len(buf); buf = []
        if buf:
            pool.append(self._sample(buf, g, incs)); n_chips += len(buf)
        if not pool:
            raise SystemExit("Mk18: no natural chips to build the memory bank from")
        pool = torch.cat(pool)
        cnn, hand = pool[:, :-len(HAND_NAMES)], pool[:, -len(HAND_NAMES):]
        self.hand_mu = hand.mean(0).view(1, -1, 1, 1).to(self.device)
        self.hand_sd = (hand.std(0) + 1e-6).view(1, -1, 1, 1).to(self.device)
        pool = cnn
        if self.hand_weight:
            z = (hand - self.hand_mu.view(1, -1).cpu()) / self.hand_sd.view(1, -1).cpu()
            pool = torch.cat([cnn, self.hand_weight * z], 1)
        self.pool_size = len(pool)
        logger.info(f"   {n_chips} chips -> {len(pool):,} candidate patches -> coreset of {min(self.bank_size, len(pool)):,}"
                    + (f" per sun range (edges {self.sun_edges} deg)" if self.sun_edges else ""))
        if self.live:
            self.live.step("Building memory bank")
            self.live.log(f"{n_chips} chips -> {len(pool):,} candidate patches")
        if self.sun_edges:
            bins = torch.from_numpy(self.sun_bin(incs))
            if (bins < 0).any():
                raise SystemExit("Mk18 --sun-bins: some memory images have no incidence_deg in their metadata.csv")
            self.banks = []
            for k in range(len(self.sun_edges) + 1):
                sel = pool[bins == k]
                logger.info(f"   sun range {k}: {len(sel):,} candidate patches")
                self.banks.append(self._coreset(sel, g) if len(sel) else torch.zeros(0, pool.shape[1], device=self.device))
            self.bank = torch.cat(self.banks)
        else:
            self.bank = self._coreset(pool, g)
        return n_chips

    def _sample(self, buf, g, incs):
        x = torch.from_numpy(np.stack([c for c, _ in buf])[:, None]).to(self.device)
        f = self.cnn_features(x)
        h = F.interpolate(self.hand_raw(x), size=f.shape[-2:], mode="nearest")
        f = torch.cat([f, h], 1).flatten(2).transpose(1, 2).cpu()      # (B, patches, C + 4)
        n = self.per_chip * (f.shape[1] // (GRID * GRID))
        idx = torch.randint(0, f.shape[1], (f.shape[0], n), generator=g)
        incs += [inc for _, inc in buf for _ in range(n)]
        return torch.gather(f, 1, idx[..., None].expand(-1, -1, f.shape[2])).reshape(-1, f.shape[2])

    def _coreset(self, pool, g):
        """Greedy k-center on a random projection: keeps rare terrain types, not just the common ones."""
        if len(pool) <= self.bank_size:
            return pool.to(self.device)
        proj = torch.randn(pool.shape[1], self.proj_dim, generator=g).to(self.device) / self.proj_dim ** 0.5
        # the full pool stays in CPU memory; only its 128-d projection goes to the GPU (unified memory is tight)
        p = torch.cat([pool[i:i + 65536].to(self.device) @ proj for i in range(0, len(pool), 65536)])
        sq = (p * p).sum(1)                     # squared distances via |a|² - 2a·b + |b|²: no (N, d) temporary
        sel = [torch.tensor(0, device=self.device)]
        mind = sq - 2 * (p @ p[0]) + sq[0]
        for k in range(self.bank_size - 1):
            if self.live and k % 500 == 0:
                self.live.progress(k, self.bank_size, "patches kept")
            i = torch.argmax(mind)
            sel.append(i)
            mind = torch.minimum(mind, sq - 2 * (p @ p[i]) + sq[i])
        return pool[torch.stack(sel).cpu()].to(self.device)

    # ---- scoring
    def _bank(self, b, k=None):
        """Bank of sun range b (-1: all memory), cut to its first k-th share (the coreset's first k patches are
        themselves a k-coreset) when k is given."""
        bank = self.bank if b < 0 or self.banks is None or not len(self.banks[b]) else self.banks[b]
        if k is not None:
            bank = bank[:max(1, round(k * len(bank) / len(self.bank)))]
        return bank

    @torch.no_grad()
    def _maps(self, chips, bank, batch):
        out = []
        for i in range(0, len(chips), batch):
            f = self.describe(torch.from_numpy(np.stack(chips[i:i + batch])[:, None]))
            s = f.shape[-1]
            q = f.flatten(2).transpose(1, 2)
            d = torch.stack([torch.cdist(qi, bank).min(1).values for qi in q]).view(-1, 1, s, s)
            if s != GRID:
                d = F.max_pool2d(d, s // GRID)
            out.append(d[:, 0].cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, GRID, GRID), np.float32)

    @torch.no_grad()
    def score_maps(self, chips, batch=16, k=None, inc=None):
        """List of (256, 256) chips -> (N, 32, 32) nearest-neighbour distance per patch. inc: each chip's incidence
        (picks its sun bank); k: score against the first k patches of memory (memory-size curve)."""
        chips = list(chips)
        bins = self.sun_bin(inc if inc is not None else [np.nan] * len(chips))
        out = np.zeros((len(chips), GRID, GRID), np.float32)
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            out[idx] = self._maps([chips[i] for i in idx], self._bank(int(b), k), batch)
        return out

    def state(self):
        return {"bank": self.bank.cpu(), "banks": [b.cpu() for b in self.banks] if self.banks else None,
                "hand_mu": self.hand_mu.cpu(), "hand_sd": self.hand_sd.cpu(), "features": self.features,
                "sun_edges": self.sun_edges}

    def load_state(self, ck):
        self.bank = ck["bank"].to(self.device)
        self.banks = [b.to(self.device) for b in ck["banks"]] if ck.get("banks") else None
        self.hand_mu, self.hand_sd = ck["hand_mu"].to(self.device), ck["hand_sd"].to(self.device)


def load_scorer(path, device=None):
    """A PatchCoreScorer rebuilt from a saved bank (data/models/xenarch_mk18_bank_*.pt)."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    cfg = ck.get("config", {})
    sc = PatchCoreScorer(device or pick_device(), cfg.get("bank_size", 30000), cfg.get("per_chip", 24),
                         hand_weight=cfg.get("hand_weight", 0.0), backbone=cfg.get("backbone_weights"),
                         features=ck.get("features", cfg.get("features", "base")), sun_edges=ck.get("sun_edges") or ())
    sc.load_state(ck)
    return sc, ck


def interior(maps):
    """Drop the border patches of (N, 32, 32) maps."""
    return maps[..., EDGE:-EDGE, EDGE:-EDGE]


# ============================================
# 5. VALIDATION
# ============================================

def _on_object(m, mask):
    """Is the hottest patch of an interior map on the object (within one patch of its mask)?"""
    py, px = np.unravel_index(np.argmax(m), m.shape)
    ys, xs = np.where(mask)
    cy, cx = (py + EDGE) * PATCH + PATCH // 2, (px + EDGE) * PATCH + PATCH // 2
    return bool(ys.min() - PATCH <= cy <= ys.max() + PATCH and xs.min() - PATCH <= cx <= xs.max() + PATCH)


def _score_sets(scorer, val_chips, val_inc=None, inj=None, k=None):
    """Chip-level max scores: clean validation chips, the same chips with an obvious block (same blocks every call),
    and the calibrated injections with their natural twins."""
    rng = np.random.default_rng(SEED)
    clean_maps = interior(scorer.score_maps(val_chips, k=k, inc=val_inc))
    sets = {"clean_maps": clean_maps, "clean": clean_maps.max(axis=(1, 2))}
    doctored, masks = zip(*(inject_obvious(c, rng) for c in val_chips))
    sets["obvious"] = (interior(scorer.score_maps(list(doctored), k=k, inc=val_inc)), masks, sets["clean"])
    if inj:
        twin = interior(scorer.score_maps(inj["natural"], k=k, inc=inj["inc"])).max(axis=(1, 2))
        sets["injected"] = (interior(scorer.score_maps(inj["injected"], k=k, inc=inj["inc"])), inj["masks"], twin)
    return sets


def _auroc(sets, kind):
    """Object chips against their negatives: the clean chips (obvious) or the same terrain without the object
    (injected; a chip whose score the object does not change counts as a coin flip)."""
    maps, _, neg = sets[kind]
    s = maps.max(axis=(1, 2))
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(s))], np.r_[neg, s]))


def validate(scorer, val_chips, val_inc=None, inj=None, curve_ks=(1000, 2000, 5000, 10000, 20000), live=None):
    """AUROC / detection / localisation on held-out natural chips with an obvious block and on the calibrated
    injections, plus the same AUROC as the memory grows (Mk18's counterpart of a loss curve)."""
    full = _score_sets(scorer, val_chips, val_inc, inj)
    kinds = [k for k in ("obvious", "injected") if k in full]
    clean = full["clean"]
    threshold = float(np.percentile(clean, 95))              # flags 5% of natural chips by design
    out = {"threshold": threshold, "val_chips": len(val_chips), "injections": len(inj["masks"]) if inj else 0}
    for kind in kinds:
        maps, masks, _ = full[kind]
        s = maps.max(axis=(1, 2))
        out[f"auroc_{kind}"] = _auroc(full, kind)
        out[f"detect_{kind}"] = float((s > threshold).mean())
        out[f"locate_{kind}"] = float(np.mean([_on_object(m, mask) for m, mask in zip(maps, masks)]))
        logger.info(f"   {kind:<8} AUROC {out[f'auroc_{kind}']:.3f} · detected {out[f'detect_{kind}']:.0%} "
                    f"at 5% false alarms · hottest patch on the object {out[f'locate_{kind}']:.0%}"
                    + (f"  ({len(masks)} injections, frames not in memory)" if kind == "injected" else ""))
    if not inj:
        logger.warning("   no calibrated injections for this data set (needs data/synthetic-injections and a metadata.csv "
                       "with body + resolution_m_px): only the obvious-block sanity check ran")

    n = len(scorer.bank)
    out["curve"] = []
    for k in [k for k in curve_ks if k < n] + [n]:
        sets = full if k == n else _score_sets(scorer, val_chips, val_inc, inj, k=k)
        row = {"memory": int(k), **{f"auroc_{kind}": _auroc(sets, kind) for kind in kinds}}
        out["curve"].append(row)
        logger.info(f"   memory {k:>6,} patches · " + " · ".join(f"{kind} {row['auroc_' + kind]:.3f}" for kind in kinds))
        if live:
            live.metric(**row)
    return out, np.sort(clean)


# ============================================
# 6. DETECTION + HEATMAP
# ============================================

def _why(scorer, arr, cy, cx):
    """Hand-crafted feature z-scores (vs natural terrain) at one pixel, from a chip centred on it."""
    y0 = int(np.clip(cy - CHIP // 2, 0, arr.shape[0] - CHIP))
    x0 = int(np.clip(cx - CHIP // 2, 0, arr.shape[1] - CHIP))
    z = scorer.hand_z(torch.from_numpy(normalize(arr[y0:y0 + CHIP, x0:x0 + CHIP]))[None, None]).cpu().numpy()[0]
    py, px = min((cy - y0) // PATCH, CHIP // PATCH - 1), min((cx - x0) // PATCH, CHIP // PATCH - 1)
    return {n: float(z[k, py, px]) for k, n in enumerate(HAND_NAMES)}


def detect(scorer, image_path, clean_sorted, out_png, scene_z=6.0, n_peaks=30, spacing=40, inc=None, clf=None,
           m_px=None, truth=None, mix=None):
    """Score half-overlapping chips of a test image and stitch a heatmap from each chip's interior
    (border patches never count: they see padding, not terrain). Hotspots are ranked against the
    rest of the same scene — robust z = (score - scene median) / MAD — one per 80-px neighbourhood,
    so a different camera or resolution doesn't make the whole image look anomalous.
    inc: the scene's solar incidence (sun bank) · clf: hotspot classifier, adds p_hardware to every hotspot ·
    mix: {body, smooth_px, w_contrast, w_repeat, lat}: the scene z is smoothed and the cue maps of xenarch_mk18_cues are
    added (--smooth-px, --contrast, --repeat; weights from xenarch_mk18_tune.py) before hotspots are ranked."""
    arr = load_gray(image_path)
    h, w = arr.shape
    heat, z, med, mad, n_tiles = scene_heat(scorer, arr, inc)
    if mix and (mix["smooth_px"] or mix["w_contrast"] or mix["w_repeat"]):
        from xenarch_mk18_cues import mix_scene_z
        z = mix_scene_z(z, arr, mix["body"], m_px, mix["smooth_px"], mix["w_contrast"], mix["w_repeat"], mix.get("lat"), inc)
    valid = np.isfinite(heat)
    rows = []
    for cy, cx in scene_peaks(z, n_peaks, spacing):
        score = float(heat[cy, cx])
        rows.append({"chip": f"{Path(image_path).stem} · y{cy} x{cx}", "score": score, "scene_z": float(z[cy, cx]),
                     "confidence": float(np.searchsorted(clean_sorted, score) / len(clean_sorted)),
                     "anomaly": bool(z[cy, cx] >= scene_z), "hotspot": [cy, cx],
                     "why": _why(scorer, arr, cy, cx)})
    if clf is not None and rows:
        for r, p in zip(rows, clf.prob(arr, [r["hotspot"] for r in rows], m_px)):
            r["p_hardware"] = float(p)

    check = hardware_check(image_path, z, rows, truth)

    smooth = F.avg_pool2d(torch.from_numpy(np.where(valid, z, 0).astype(np.float32))[None, None], 9, stride=1,
                          padding=4, count_include_pad=False)[0, 0].numpy()
    alpha = np.clip((smooth - 2) / (scene_z - 2), 0, 1)          # 2σ: starts to glow · scene_z σ: full
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(arr, cmap="gray")
    ax.imshow(alpha, cmap="inferno", alpha=alpha * 0.85, vmin=0, vmax=1)
    for k, r in enumerate(rows[:10], 1):                          # numbered like the dashboard table
        cy, cx = r["hotspot"]
        col = "#f0884e" if r["anomaly"] else "#b2bdd2"
        ax.add_patch(plt.Circle((cx, cy), 18, fill=False, ec=col, lw=1.5))
        ax.text(cx + 21, cy - 12, str(k), color=col, fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return rows, {"image": Path(image_path).name, "median": med, "mad": mad, "tiles": n_tiles,
                  **({"hardware_check": check} if check else {})}


def scene_heat(scorer, arr, inc=None):
    """Per-pixel anomaly of a whole scene from half-overlapping chips (interiors only) and its robust scene z.
    -> (heat, z, median, MAD, number of chips)."""
    tiles = list(tile(arr, full=True, stride=CHIP // 2))
    maps = scorer.score_maps([normalize(c) for _, _, c in tiles], inc=[inc if inc is not None else np.nan] * len(tiles))
    heat = np.full(arr.shape, -np.inf, dtype=np.float32)
    b = EDGE * PATCH
    for (y, x, _), m in zip(tiles, maps):
        region = (slice(y + b, y + CHIP - b), slice(x + b, x + CHIP - b))
        heat[region] = np.maximum(heat[region], np.kron(interior(m), np.ones((PATCH, PATCH), np.float32)))
    valid = np.isfinite(heat)
    med = float(np.median(heat[valid]))
    mad = float(1.4826 * np.median(np.abs(heat[valid] - med))) + 1e-8
    return heat, np.where(valid, (heat - med) / mad, -np.inf), med, mad, len(tiles)


def scene_peaks(z, n_peaks=30, spacing=40):
    """(cy, cx) of the n hottest spots of a scene z map, one per 2·spacing-px neighbourhood."""
    out, zz = [], z.copy()
    for _ in range(n_peaks):
        cy, cx = (int(v) for v in np.unravel_index(np.argmax(zz), zz.shape))
        if not np.isfinite(zz[cy, cx]):
            break
        zz[max(0, cy - spacing):cy + spacing, max(0, cx - spacing):cx + spacing] = -np.inf
        out.append((cy, cx))
    return out


def read_truth(test_dir):
    """(boxes per scene stem, scene info per stem) from a test folder's truth.json and metadata.csv
    (incidence_deg, resolution_m_px, split = the label set's split of the scene's 10 km location)."""
    tj, meta = Path(test_dir) / "truth.json", Path(test_dir) / "metadata.csv"
    truth = {k: v for k, v in json.loads(tj.read_text()).items() if not k.startswith("_")} if tj.exists() else {}
    info = {Path(r["file_name"]).stem: r for r in csv.DictReader(meta.open())} if meta.exists() else {}
    return truth, info


def hardware_check(image_path, z, rows, truth=None, pad=24):
    """Known hardware (truth boxes): each object's peak scene z, its hotspot rank, and its margin over the most
    anomalous natural spot (everything outside the boxes padded by `pad` px). margin > 0: the object is hotter than
    any natural feature in the scene. With p_hardware on the hotspots, the same rank and margin by classifier."""
    if truth is None:
        truth_path = Path(image_path).parent / "truth.json"
        truth = json.loads(truth_path.read_text()) if truth_path.exists() else {}
    boxes = truth.get(Path(image_path).stem)
    if not boxes:
        return None
    natural = np.isfinite(z).copy()
    for x0, y0, x1, y1 in boxes.values():
        natural[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = False
    top_natural = float(z[natural].max())
    inside = lambda r, bx: bx[0] - pad <= r["hotspot"][1] <= bx[2] + pad and bx[1] - pad <= r["hotspot"][0] <= bx[3] + pad
    on_any = [any(inside(r, bx) for bx in boxes.values()) for r in rows]
    by_p = sorted(range(len(rows)), key=lambda i: -rows[i].get("p_hardware", 0)) if rows and "p_hardware" in rows[0] else None
    top_natural_p = max((rows[i]["p_hardware"] for i in range(len(rows)) if not on_any[i]), default=0.0) if by_p else None
    out = {"top_natural_z": top_natural, "objects": {}}
    for name, bx in boxes.items():
        x0, y0, x1, y1 = bx
        peak = float(np.nanmax(np.where(np.isfinite(z[y0:y1, x0:x1]), z[y0:y1, x0:x1], np.nan)))
        rank = next((k for k, r in enumerate(rows, 1) if inside(r, bx)), None)
        o = {"peak_z": peak, "margin": peak - top_natural, "rank": rank}
        msg = f"   CHECK {name}: {peak:.1f}σ · margin over top natural spot {peak - top_natural:+.1f}σ · " \
              f"hotspot rank {rank if rank else '> ' + str(len(rows))}"
        if by_p:
            ps = [rows[i]["p_hardware"] for i in range(len(rows)) if inside(rows[i], bx)]
            o["clf_rank"] = next((k for k, i in enumerate(by_p, 1) if inside(rows[i], bx)), None)
            o["clf_p"] = max(ps) if ps else None
            o["clf_margin"] = (max(ps) - top_natural_p) if ps else None
            msg += (f" · classifier rank {o['clf_rank']} (p {o['clf_p']:.2f}, best natural {top_natural_p:.2f})"
                    if ps else " · classifier: not among the hotspots")
        out["objects"][name] = o
        logger.info(msg)
    return out


def hardware_summary(scenes, label=""):
    """Across all scenes with truth boxes: per scene, is its best object the scene's #1 hotspot, in the top 3,
    hotter than every natural spot (margin > 0)? Scene-level, so a site with many boxes counts once. With a
    classifier, the same by p_hardware (hotspots re-ranked; an object outside the hotspots is a miss)."""
    checks = [sc["hardware_check"] for sc in scenes if sc.get("hardware_check")]
    if not checks:
        return None
    n = len(checks)
    best = [max(c["objects"].values(), key=lambda o: o["margin"]) for c in checks]
    out = {"scenes": n,
           "rank1": sum(o["rank"] == 1 for o in best) / n,
           "top3": sum(o["rank"] is not None and o["rank"] <= 3 for o in best) / n,
           "top15": sum(o["rank"] is not None and o["rank"] <= 15 for o in best) / n,
           "margin_pos": sum(o["margin"] > 0 for o in best) / n,
           "median_margin": float(np.median([o["margin"] for o in best]))}
    sites = [sc.get("site") for sc in scenes if sc.get("hardware_check")]
    by_site = {}
    if all(sites) and len(set(sites)) < n:                       # several scenes per site: weight each site once
        for s_, o in zip(sites, best):
            by_site.setdefault(s_, []).append(o)
        out["sites"] = len(by_site)
        out["rank1_by_site"] = float(np.mean([np.mean([o["rank"] == 1 for o in v]) for v in by_site.values()]))
        out["top3_by_site"] = float(np.mean([np.mean([o["rank"] is not None and o["rank"] <= 3 for o in v])
                                             for v in by_site.values()]))
    logger.info(f"   HARDWARE{label} {n} scenes · PatchCore: best object is hotspot #1 in {out['rank1']:.0%} · "
                f"top 3 {out['top3']:.0%} · top 15 {out['top15']:.0%} · hotter than all natural spots "
                f"{out['margin_pos']:.0%} · median margin {out['median_margin']:+.1f}σ"
                + (f" · per site ({out['sites']}, each weighted once): #1 {out['rank1_by_site']:.0%} · "
                   f"top 3 {out['top3_by_site']:.0%}" if by_site else ""))
    if "clf_rank" in next(iter(checks[0]["objects"].values())):
        ranks = [min((o["clf_rank"] for o in c["objects"].values() if o.get("clf_rank")), default=None) for c in checks]
        margins = [max((o["clf_margin"] for o in c["objects"].values() if o.get("clf_margin") is not None), default=None)
                   for c in checks]
        out.update({"clf_rank1": sum(r == 1 for r in ranks) / n,
                    "clf_top3": sum(r is not None and r <= 3 for r in ranks) / n,
                    "clf_margin_pos": sum(m is not None and m > 0 for m in margins) / n})
        if by_site:
            rs = {}
            for s_, r in zip(sites, ranks):
                rs.setdefault(s_, []).append(r)
            out["clf_rank1_by_site"] = float(np.mean([np.mean([r == 1 for r in v]) for v in rs.values()]))
            out["clf_top3_by_site"] = float(np.mean([np.mean([r is not None and r <= 3 for r in v]) for v in rs.values()]))
        logger.info(f"   HARDWARE{label} {n} scenes · classifier re-rank: best object #1 in {out['clf_rank1']:.0%} · "
                    f"top 3 {out['clf_top3']:.0%} · above every natural hotspot {out['clf_margin_pos']:.0%}"
                    + (f" · per site: #1 {out['clf_rank1_by_site']:.0%} · top 3 {out['clf_top3_by_site']:.0%}"
                       if by_site else ""))
    return out


# ============================================
# 7. RUN LOG (read by dashboard/index.html)
# ============================================

def save_run_record(record, path=Path("dashboard") / "runs.json"):
    runs = json.loads(path.read_text()) if path.exists() else []
    runs.append(record)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(runs, indent=1))
    logger.info(f"Run record saved: {path}")


# ============================================
# 8. MAIN PIPELINE
# ============================================

def _arg(flag, default, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main(live=None):
    started = datetime.now()
    config = {
        "chip_size": CHIP,
        "backbone": "resnet18 · " + {"base": "layer2+layer3", "l1l2": "layer1+layer2", "up2": "layer2+layer3 · 2× input",
                              "dino": f"{DINO_MODEL} · 448 px", "dino4": f"{DINO_MODEL} · 896 px"}[
            _arg("--features", "base")] + (" · fine-tuned" if "--backbone" in sys.argv else ""),
        "backbone_weights": _arg("--backbone", None),
        "features": _arg("--features", "base"),
        "sun_bins": _arg("--sun-bins", None),
        "bank_size": _arg("--bank", 30000, int),
        "per_chip": _arg("--per-chip", 24, int),
        "scene_z": _arg("--scene-z", 6.0, float),       # flag hotspots this many σ above their own scene
        "smooth_px": _arg("--smooth-px", 0.0, float),    # scene z smoothing before ranking (xenarch_mk18_tune.py)
        "w_contrast": _arg("--contrast", 0.0, float),    # weight of the contrast cue (bright body + shadow down-sun)
        "w_repeat": _arg("--repeat", 0.0, float),        # weight of the repeat cue (line / parallel lines: tracks)
        "hand_weight": _arg("--hand", 0.0, float),       # 0: validation showed they hurt (0.922 -> 0.869 -> 0.793)
        "val_frac": 0.10,
        "val_chips": 150,
        "device": pick_device(),
    }
    train_dir, test_dir = _arg("--data", "training data"), _arg("--test", "Test data")
    logger.info("=" * 70)
    logger.info("XENARCH Mk18: PATCHCORE ANOMALY DETECTION")
    logger.info("=" * 70)

    # 1. Split each folder by source image, so validation chips come from images the memory never saw
    folders = [d for d in train_dir.split(",") if d]
    body, m_px = folder_info(folders[0])
    config.update(body=body, m_px=m_px)
    train_imgs, val_sets, n_val_imgs, inc = [], {}, 0, {}
    for d in folders:
        imgs = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)
        if not imgs:
            raise SystemExit(f"Mk18: no images in '{d}'")
        inc.update(incidence_of(d))
        rng = np.random.default_rng(SEED)
        fixed = split_from_metadata(d, imgs)
        val_d, train_d = fixed or split_by_source(imgs, config["val_frac"], rng)
        chips = list(natural_chips_inc(val_d, inc))
        rng.shuffle(chips)
        val_sets[Path(d).name] = chips[:config["val_chips"]]
        train_imgs += train_d
        n_val_imgs += len(val_d)
        logger.info(f"   {d}: {len(train_d)} memory images · {len(val_d)} validation images "
                    f"({'split from metadata.csv' if fixed else 'split by source here'}) "
                    f"({len(val_sets[Path(d).name])} chips)")
    val_chips = [c for c, _ in val_sets[Path(folders[0]).name]]
    val_inc = [i for _, i in val_sets[Path(folders[0]).name]]

    sun = config["sun_bins"]
    if sun == "auto":
        mem_inc = np.array([inc.get(p, np.nan) for p in train_imgs], dtype=float)
        sun_edges = [round(float(v), 1) for v in np.nanpercentile(mem_inc, [100 / 3, 200 / 3])]
    else:
        sun_edges = [float(v) for v in sun.split(",")] if sun else []
    config["sun_edges"] = sun_edges
    logger.info(f"Configuration: {json.dumps(config, indent=2)}")

    memory_frames = set()
    for d in folders:
        meta = Path(d) / "metadata.csv"
        if meta.exists():
            names = {str(p.relative_to(d)) for p in train_imgs if Path(d) in p.parents}
            memory_frames |= {r["frame_id"] for r in csv.DictReader(meta.open()) if r["file_name"] in names}
    inj = injection_set(body, m_px, memory_frames)

    frac = _arg("--memory-frac", 1.0, float)               # learning curve: memory from a share of the frames
    config["memory_frac"] = frac
    if frac < 1:
        frame_of = {}
        for d in folders:
            meta = Path(d) / "metadata.csv"
            if meta.exists():
                frame_of.update({Path(d) / r["file_name"]: r["frame_id"] for r in csv.DictReader(meta.open())})
        groups = sorted({frame_of.get(q, q.stem) for q in train_imgs})
        keep = set(np.random.default_rng(SEED + 1).permutation(groups)[:max(1, round(frac * len(groups)))])
        n_before = len(train_imgs)
        train_imgs = [q for q in train_imgs if frame_of.get(q, q.stem) in keep]
        logger.info(f"   --memory-frac {frac:g}: memory from {len(keep)} of {len(groups)} frames "
                    f"({len(train_imgs)} of {n_before} images)")

    if live:
        live.samples(val_chips[:12])
        live.log(f"{len(train_imgs)} memory images · {n_val_imgs} validation images · "
                 + " · ".join(f"{k} {len(v)} chips" for k, v in val_sets.items())
                 + (f" · {len(inj['masks'])} calibrated injections" if inj else ""))
    logger.info(f"\n[STEP 1/4] {len(train_imgs)} memory images · {n_val_imgs} validation images · "
                f"{len(inj['masks']) if inj else 0} calibrated injections (frames not in memory)")

    # 2. Memory bank of natural terrain
    logger.info(f"\n[STEP 2/4] Building the memory bank on {config['device']}...")
    scorer = PatchCoreScorer(config["device"], config["bank_size"], config["per_chip"],
                             hand_weight=config["hand_weight"], backbone=config["backbone_weights"],
                             features=config["features"], sun_edges=sun_edges)
    scorer.live = live
    tag = f"{body}-{m_px:g}m" if m_px else re.sub(r"[^A-Za-z0-9-]+", "-", Path(folders[0]).name)
    tag += f"-{config['features']}" + ("-sun" if sun_edges else "") + (f"-mem{frac:g}" if frac < 1 else "")
    bank_path = Path("data") / "models" / f"xenarch_mk18_bank_{tag}.pt"
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    if "--reuse" in sys.argv and bank_path.exists():             # rescan with the saved memory, no rebuild
        if live:
            live.step("Loading memory bank")
        ck = torch.load(bank_path, weights_only=False)
        scorer.load_state(ck)
        n_train, scorer.pool_size = ck.get("train_chips", 0), ck.get("pool_patches", 0)
        logger.info(f"   reusing {bank_path} ({len(scorer.bank):,} patches)")
    else:
        if live:
            live.step("Reading memory images")
        n_train = scorer.fit(natural_chips_inc(train_imgs, inc,
                                               on_image=live and (lambda i, n: live.progress(i, n, "images"))))

    # 3. Validation
    logger.info("\n[STEP 3/4] Validating on held-out natural chips (obvious block) and calibrated injections...")
    if live:
        live.step("Validation")
    val, clean_sorted = validate(scorer, val_chips, val_inc, inj, live=live)
    val["per_set"] = {}
    if len(val_sets) > 1:
        for name, items in val_sets.items():
            sets = _score_sets(scorer, [c for c, _ in items], [i for _, i in items])
            val["per_set"][name] = {"chips": len(items), "auroc_obvious": _auroc(sets, "obvious")}
            logger.info(f"   {name:<20} AUROC obvious {val['per_set'][name]['auroc_obvious']:.3f}  ({len(items)} chips)")
    torch.save({"train_chips": n_train, "pool_patches": scorer.pool_size, **scorer.state(),
                "config": config, "validation": val, "clean_scores": clean_sorted}, bank_path)
    logger.info(f"   Memory bank saved: {bank_path}")

    # 4. Detection on the test images
    clf = None
    clf_arg = _arg("--classifier", None)
    if clf_arg:
        from xenarch_hotspot_classifier import HotspotClassifier, default_path
        clf_path = default_path(body) if clf_arg == "auto" else Path(clf_arg)
        clf = HotspotClassifier.load(clf_path, config["device"])
        config["classifier"] = str(clf_path)
        logger.info(f"   hotspot classifier: {clf_path} (trained at {clf.m_px} m/px)")
    logger.info("\n[STEP 4/4] Scanning test images...")
    run_id = started.strftime("%Y-%m-%d %H:%M")
    rows, heatmaps, scenes = [], [], []
    truth, scene_info = read_truth(test_dir)
    site_lats = {}
    if config["w_contrast"]:                                       # sun azimuth of each scene: latitude + incidence + shading
        from xenarch_mk18_cues import site_lat
        site_lats = site_lat()
    tests = sorted(q for q in Path(test_dir).glob("*") if q.suffix.lower() in EXTS)
    if live:
        live.step("Scanning test images")
    for k, p in enumerate(tests, 1):
        if live:
            live.progress(k, len(tests), "images")
        info = scene_info.get(p.stem, {})
        s_inc = float(info["incidence_deg"]) if info.get("incidence_deg") else None
        s_mpx = float(info["resolution_m_px"]) if info.get("resolution_m_px") else m_px
        name = f"mk18_{started:%Y%m%d_%H%M%S}_{p.stem.replace(' ', '_')}.png"
        heat_dir = Path(_arg("--heatmap-dir", Path("dashboard") / "heatmaps"))
        heat_dir.mkdir(parents=True, exist_ok=True)
        mix = {"body": body, "smooth_px": config["smooth_px"], "w_contrast": config["w_contrast"],
               "w_repeat": config["w_repeat"], "lat": site_lats.get(info.get("site_id"))}
        found, scene = detect(scorer, p, clean_sorted, heat_dir / name, config["scene_z"],
                              inc=s_inc, clf=clf, m_px=s_mpx, truth=truth or None, mix=mix)
        scene["split"] = info.get("split", "")
        scene["site"] = info.get("site_id", "")
        rows += found
        scenes.append(scene)
        if "--heatmap-dir" in sys.argv:                            # kept out of the dashboard and results/
            continue
        heatmaps.append(f"heatmaps/{name}")
        Path("results/mk18").mkdir(parents=True, exist_ok=True)
        (Path("results/mk18") / f"heatmap_{p.stem.replace(' ', '_')}.png").write_bytes((heat_dir / name).read_bytes())
    rows.sort(key=lambda r: -r["scene_z"])
    summary = hardware_summary(scenes)
    if summary and any(sc.get("split") for sc in scenes):
        held = hardware_summary([sc for sc in scenes if sc.get("split") == "validation"],
                                " (validation locations: never seen by the classifier)")
        if held:
            summary["validation_locations"] = held

    for rank, r in enumerate(rows[:10], 1):
        logger.info(f"   Rank {rank}: {r['chip']}  {r['scene_z']:.1f}σ above scene  score {r['score']:.3f}"
                    + (f"  p_hardware {r['p_hardware']:.2f}" if "p_hardware" in r else "")
                    + f"{'  FLAGGED' if r['anomaly'] else ''}")

    save_run_record({
        "kind": "patchcore",
        "id": run_id,
        "script": Path(__file__).name,
        "data": train_dir,
        "train_chips": n_train,
        "test_chips": sum(sc["tiles"] for sc in scenes),
        "minutes": round((datetime.now() - started).total_seconds() / 60, 1),
        "config": config,
        "epochs": [],
        "patchcore": {**val, "bank_size": int(len(scorer.bank)), "pool_patches": scorer.pool_size,
                      "scene_z": config["scene_z"], "scenes": scenes, "reused_bank": "--reuse" in sys.argv,
                      **({"hardware_summary": summary} if summary else {})},
        "heatmaps": heatmaps,
        "performance": {
            "anomalies": int(sum(r["anomaly"] for r in rows)),
            "high_confidence": int(sum(r["confidence"] > 0.8 for r in rows)),
            "mean_confidence": float(np.mean([r["confidence"] for r in rows])) if rows else 0.0,
            "top": rows[:10],
        },
    })
    logger.info("\n" + "=" * 70)
    logger.info(f"XENARCH Mk18 COMPLETE · heatmaps in dashboard/heatmaps and results/mk18")
    logger.info("=" * 70)


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__); sys.exit(0)
    live = LiveRun(__file__, _arg("--data", "training data"),
                   (["Loading memory bank"] if "--reuse" in sys.argv else ["Reading memory images", "Building memory bank"])
                   + ["Validation", "Scanning test images"])
    try:
        main(live)
        live.done()
    except BaseException as e:
        live.fail(e)
        raise
