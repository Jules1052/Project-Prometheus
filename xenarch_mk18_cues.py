"""
Xenarch Mk18 cues: two hand-made scene maps for what PatchCore's memory of natural patches describes poorly. They are
added to the PatchCore scene z with weights chosen by xenarch_mk18_tune.py, never used alone.

  contrast  hardware is a bright body with a black shadow right behind it, away from the sun: a positive-relief
            dipole, brighter and darker than a boulder's (real bodies saturate, real shadows sit at DN 0). Craters have
            the order reversed (their shadow lies on the sun side), so the cue is oriented by the scene's sun azimuth.
            Score at a pixel: sqrt(bright z here x strongest dark z within `reach` px down-sun).
  repeat    tracks and footpaths are not a blob but the same small thing repeated along a line. A thin-line filter
            (mean high-pass over an L-px segment minus its two flanks, so a step edge such as a crater rim or a shadow
            border scores ~0), in 12 orientations, and for wheel tracks the same line repeated at the vehicle's gauge
            across it (two parallel lines of the same sign). Score = the strongest orientation.

Every map is a robust z against the rest of its own scene (median / MAD), like the PatchCore heat, so the three can be
summed. Inputs are raw scene DN at the body's fixed scale (xenarch_fixed_scale.TARGET_M_PX).

  from xenarch_mk18_cues import scene_cues
  cues = scene_cues(arr, sun_az_deg, m_px)      # {"contrast": z map, "repeat": z map}
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

SITES = Path(__file__).resolve().parent / "artifact-site-catalog/sites.csv"
HP_SIGMA_M = 5.0            # high-pass: what is smaller than ~10 m stands out from the terrain's slow shading
SHADOW_REACH_M = 12.0       # how far down-sun the shadow of a body is looked for (real tips p90: Moon 31 px at 0.5 m)
LINE_M = 12.0               # segment length of the line filter (tracks run for tens of metres)
GAUGES_M = (1.8, 2.8)       # wheel spacing to look for: Apollo LRV 1.8 m, Curiosity / Perseverance 2.8 m
N_THETA = 12


def robust_z(a, valid=None):
    """(a - median) / (1.4826 MAD) over the valid pixels."""
    v = a[valid] if valid is not None else a.ravel()
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med))) + 1e-6
    return (a - med) / mad


def highpass_z(arr, m_px):
    """Scene high-pass in robust z units: a light denoise, minus the shading of the terrain at ~HP_SIGMA_M."""
    g = ndimage.gaussian_filter(np.asarray(arr, np.float32), 0.7)
    return robust_z(g - ndimage.gaussian_filter(g, HP_SIGMA_M / m_px))


def contrast_map(arr, sun_az_deg, m_px, hp=None):
    """Bright-then-dark-down-sun dipole score (positive relief: a body and its cast shadow). sun_az_deg: azimuth toward
    the sun in image degrees (0 = +x, 90 = +y, down), as xenarch_inject.sun_azimuth gives it."""
    z = highpass_z(arr, m_px) if hp is None else hp
    bright, dark = np.clip(z, 0, None), np.clip(-z, 0, None)
    t = math.radians(sun_az_deg)
    ux, uy = -math.cos(t), -math.sin(t)                     # away from the sun: where the shadow falls
    reach = max(2, int(round(SHADOW_REACH_M / m_px)))
    down = np.zeros_like(dark)
    for d in range(1, reach + 1):                           # dark value d px down-sun of each pixel
        down = np.maximum(down, ndimage.shift(dark, (-d * uy, -d * ux), order=1, mode="constant", cval=0.0))
    s = np.sqrt(bright * down)
    return ndimage.maximum_filter(s, 3)                     # body and shadow are one spot, not a pixel


def _line_kernel(theta, length):
    """Normalised 1-px line of `length` px through the centre at angle theta (anti-aliased by 4x sampling)."""
    h = length // 2 + 1
    k = np.zeros((2 * h + 1, 2 * h + 1), np.float32)
    for s in np.linspace(-length / 2, length / 2, 4 * length):
        x, y = h + s * math.cos(theta), h + s * math.sin(theta)
        x0, y0 = int(math.floor(x)), int(math.floor(y)); fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= y0 + dy < k.shape[0] and 0 <= x0 + dx < k.shape[1]:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def repeat_map(arr, m_px, hp=None):
    """Thin straight-ish line (one track or path) or two parallel lines of the same sign at a wheel gauge."""
    z = highpass_z(arr, m_px) if hp is None else hp
    L = max(5, int(round(LINE_M / m_px)))
    flank = max(2.0, 1.5 / m_px)                             # px either side: wider than a track, narrower than a crater
    gauges = [g / m_px for g in GAUGES_M if g / m_px >= 3.0]   # below 3 px the two lines are one
    best = np.zeros_like(z)
    for theta in np.linspace(0, math.pi, N_THETA, endpoint=False):
        A = signal.fftconvolve(z, _line_kernel(theta, L), mode="same")
        nx, ny = -math.sin(theta), math.cos(theta)           # across the line
        side = lambda a, d: ndimage.shift(a, (d * ny, d * nx), order=1, mode="nearest")
        R = A - 0.5 * (side(A, flank) + side(A, -flank))     # ridge, not step: ~0 on an edge
        line = np.abs(R) * math.sqrt(L)
        for g in gauges:
            p, q = side(R, g / 2), side(R, -g / 2)
            pair = np.maximum(np.minimum(p, q), np.minimum(-p, -q)) * math.sqrt(2 * L)
            line = np.maximum(line, pair)
        best = np.maximum(best, line)
    return best


def scene_cues(arr, sun_az_deg, m_px, valid=None):
    """{"contrast", "repeat"}: robust z maps of the two cues over the scene (valid: pixels to normalise on)."""
    hp = highpass_z(arr, m_px)
    out = {"repeat": repeat_map(arr, m_px, hp)}
    if sun_az_deg is not None:
        out["contrast"] = contrast_map(arr, sun_az_deg, m_px, hp)
    return {k: robust_z(v, valid) for k, v in out.items()}


def mix_scene_z(z, arr, body, m_px, smooth_px=0.0, w_contrast=0.0, w_repeat=0.0, lat=None, incidence=None):
    """The scene z Mk18 ranks hotspots on, mixed as xenarch_mk18_tune.py chose: PatchCore z smoothed (Gaussian, px) and
    re-normalised over the valid pixels, plus the cue maps with their weights. Invalid pixels (-inf) stay invalid."""
    valid = np.isfinite(z)
    out = np.where(valid, z, 0.0).astype(np.float32)
    if smooth_px:
        out = ndimage.gaussian_filter(out, smooth_px) / np.maximum(ndimage.gaussian_filter(valid.astype(np.float32), smooth_px), 1e-3)
        out = robust_z(out, valid)
    if w_contrast or w_repeat:
        az = scene_sun(arr, body, lat, incidence) if w_contrast else None
        cues = scene_cues(arr, az, m_px)
        out = out + w_contrast * cues.get("contrast", 0.0) + w_repeat * cues["repeat"]
    return np.where(valid, out, -np.inf)


def site_lat():
    """{site_id: latitude} from the artifact-site catalog (for the geometric sun azimuth)."""
    return {r["site_id"]: float(r["lat"]) for r in csv.DictReader(SITES.open()) if r.get("lat")}


def scene_sun(arr, body, lat=None, incidence=None):
    """Azimuth toward the sun (image deg) of a scene, from its shading and, when known, latitude + incidence."""
    from xenarch_inject import sun_azimuth
    return sun_azimuth(np.asarray(arr, np.float32), body.capitalize(), lat, incidence)[0]
