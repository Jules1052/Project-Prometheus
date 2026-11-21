"""
Xenarch Earth hard negatives: natural landforms on Earth that look built (straight edges, regular patterns, blocky
shadows), to teach a hardware-vs-natural classifier what it must not flag.

  dunes             barchan / transverse / star dune fields (regular crests, sharp slip faces)
  polygonal_ground  mounded patterned ground (Mima mounds). Large periglacial / desiccation polygons were looked for
                    at ten US sites and not found at NAIP scale: Arctic ice-wedge polygons are outside NAIP (gap)
  playas            playa crusts and margins: bright, flat, faintly patterned
  mesas_buttes      mesas, buttes, hoodoos and badlands (bright blocks with long hard shadows)
  joint_sets        sandstone fins and grabens cut by parallel joints (straight, evenly spaced lines)

Source: USDA NAIP aerial photography (public domain) through Microsoft Planetary Computer's open STAC API (no account;
read-only SAS tokens are fetched from its token endpoint). The newest image over each site is used; NAIP is 0.3 m
(newest flights in some states) or 0.6 m. Each window is read straight from the cloud GeoTIFF (no full download):
the red band (closest to the HiRISE RED and LROC NAC passbands), stretched 0.5-99.5 percentile like the orbital
tiles, then resampled to the fixed scales of xenarch_fixed_scale:
  moon-scale  256 m window -> 256² at 1.0 m/px
  mars-scale  the centre 128 m -> 256² at 0.5 m/px, only when NAIP is <= 0.55 m (no more than 10 % enlargement)
Windows are spread at random (seeded per site) within each site's radius, at least one window apart. Sites are
wilderness or park interiors chosen to avoid roads and buildings; every chip was looked at (contact-sheet.jpg):
sites showing vehicle tracks or roads in most windows (Alvord playa, Beartooth Plateau, Valley of the Gods) were
dropped, and single chips with a road, trail, parking lot or fence are listed in DROP. NAIP gives only the date: incidence_deg is the Sun at local solar noon that
day (xenarch_sun), the lowest it can be; NAIP flies near mid-day, so true incidence is a little higher. The Sun is
always high (incidence ~15-50 deg) and from the south: unlike most lunar frames, so these are negatives of shape
more than of lighting.

`split`: one validation site per landform (the lowest hash of its id), the others train.

  .venv/bin/python xenarch_earth_negatives.py [--per-site 12] [--out data/earth-hard-negatives]
  -> chips/<scale>/<landform>/<site>_<n>.png, metadata.csv, contact-sheet.jpg
"""
import csv, hashlib, json, math, sys, time, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import xenarch_fixed_scale as fx
from xenarch_sun import earth_sun, solar_noon_utc

HERE = Path(__file__).resolve().parent
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
WINDOW_M = 256                        # moon-scale chip side on the ground
SEED = 7

# (landform, site id, description, lat, lon east, radius km)
SITES = [
    ("dunes", "white-sands", "White Sands dune field, NM (gypsum barchans and parabolics)", 32.81, -106.30, 2.0),
    ("dunes", "great-sand-dunes", "Great Sand Dunes, CO (star and reversing dunes)", 37.745, -105.555, 1.2),
    ("dunes", "north-algodones", "North Algodones Dunes Wilderness, CA (no vehicles)", 33.10, -115.24, 2.0),
    ("dunes", "kelso", "Kelso Dunes, Mojave National Preserve, CA", 34.90, -115.72, 1.0),
    ("dunes", "mesquite-flat", "Mesquite Flat dunes, Death Valley, CA", 36.62, -117.105, 0.8),
    ("polygonal_ground", "mima-mounds", "Mima Mounds Natural Area Preserve, WA (mounded patterned ground)", 46.905, -123.048, 0.5),
    ("playas", "smoke-creek", "Smoke Creek Desert playa margin, NV", 40.55, -119.75, 3.0),
    ("playas", "lake-lucero", "Lake Lucero playa, White Sands, NM", 32.69, -106.42, 1.0),
    ("mesas_buttes", "factory-butte", "Factory Butte badlands, UT", 38.44, -110.89, 1.5),
    ("mesas_buttes", "goblin-valley", "Goblin Valley hoodoos, UT", 38.57, -110.705, 0.5),
    ("mesas_buttes", "bisti", "Bisti / De-Na-Zin Wilderness hoodoos, NM", 36.26, -108.25, 0.8),
    ("mesas_buttes", "painted-desert", "Painted Desert Wilderness badlands, Petrified Forest, AZ", 35.07, -109.80, 1.0),
    ("joint_sets", "fiery-furnace", "Fiery Furnace sandstone fins, Arches, UT", 38.744, -109.556, 0.4),
    ("joint_sets", "devils-garden", "Devils Garden fins, Arches, UT", 38.785, -109.595, 0.6),
    ("joint_sets", "needles-grabens", "Needles grabens and joints, Canyonlands, UT", 38.10, -109.86, 1.0),
    ("joint_sets", "coyote-buttes", "Coyote Buttes jointed Navajo sandstone, AZ", 36.996, -112.006, 0.8),
    ("joint_sets", "east-zion-slickrock", "East Zion jointed slickrock, UT", 37.24, -112.90, 0.6),
]
# chips seen to show a road, trail, fence line, building or parking lot (or forest only) on the 2026-11-18 review
DROP = {f"{site}_{n:02d}" for site, ns in {
    "mima-mounds": [1, 3, 4, 5, 6, 7, 8], "smoke-creek": [0, 3, 4, 9], "factory-butte": [4, 8, 9, 11],
    "goblin-valley": [0, 4, 8], "bisti": [1, 3, 5, 8, 9, 11], "painted-desert": [3, 5, 7, 9, 11],
    "devils-garden": [4, 11], "needles-grabens": [8], "coyote-buttes": [8]}.items() for n in ns}

FIELDS = ["file_name", "split", "body", "instrument", "landform", "site", "site_name", "scale_set", "frame_id", "lat",
          "lon_east", "resolution_m_px", "source_resolution_m_px", "resample_factor", "incidence_deg", "sun_azimuth_deg",
          "utc_start", "source_x0", "source_y0", "source_side_px", "source_url", "note"]


def _json(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"User-Agent": "xenarch-dataset/1.0", "Content-Type": "application/json"})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            if k == 4:
                raise
            time.sleep(5 * 2 ** k)


_token = {"t": "", "at": 0.0}


def signed(href):
    if time.time() - _token["at"] > 1800:
        _token.update(t=_json(TOKEN)["token"], at=time.time())
    return f"{href}?{_token['t']}"


def newest_item(lat, lon):
    """Newest NAIP item over the point; the sharpest when two share the newest year."""
    feats = _json(STAC, {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": 20})["features"]
    feats = [f for f in feats if "image" in f["assets"]]
    if not feats:
        return None
    return max(feats, key=lambda f: (f["properties"]["datetime"][:4], -f["properties"].get("gsd", 1)))


def read_window(item, lat, lon, side_m):
    """Red band of a side_m x side_m window centred on (lat, lon), with its pixel corner and pixel size; None if not
    wholly inside the image."""
    import rasterio
    from rasterio.warp import transform as warp
    from rasterio.windows import Window
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(signed(item["assets"]["image"]["href"])) as ds:
            xs, ys = warp("EPSG:4326", ds.crs, [lon], [lat])
            gsd = abs(ds.transform.a)
            side = round(side_m / gsd)
            col, row = ~ds.transform * (xs[0], ys[0])
            c0, r0 = round(col - side / 2), round(row - side / 2)
            if c0 < 0 or r0 < 0 or c0 + side > ds.width or r0 + side > ds.height:
                return None
            a = ds.read(1, window=Window(c0, r0, side, side)).astype(np.float32)
    if (a == 0).mean() > 0.01:                # nodata collar
        return None
    lo, hi = np.percentile(a, [0.5, 99.5])
    if hi - lo < 4:
        return None
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), c0, r0, gsd


def offset(lat, lon, dn_km, de_km):
    return lat + dn_km / 111.32, lon + de_km / (111.32 * math.cos(math.radians(lat)))


def split_for(sites):
    out = {}
    for lf in sorted({s[0] for s in sites}):
        ids = sorted((s[1] for s in sites if s[0] == lf), key=lambda i: hashlib.md5(i.encode()).hexdigest())
        out.update({i: ("validation" if k == 0 else "train") for k, i in enumerate(ids)})
    return out


def build(out, per_site):
    rows, splits = [], split_for([s for s in SITES if s[1] not in DROP])
    for lf, sid, name, lat, lon, rkm in SITES:
        if sid in DROP:
            continue
        rng = np.random.default_rng([SEED, int(hashlib.md5(sid.encode()).hexdigest()[:8], 16)])   # per site: stable
        offs = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(400)]
        item = newest_item(lat, lon)
        if not item:
            print(f"   {sid}: no NAIP image"); continue
        date = item["properties"]["datetime"][:10]
        noon = solar_noon_utc(date, lon)
        inc, az = earth_sun(noon, lat, lon)
        centres, n = [], 0
        for u, v in offs:
            if n >= per_site:
                break
            dn, de = u * rkm, v * rkm
            if dn * dn + de * de > rkm * rkm or any((dn - a) ** 2 + (de - b) ** 2 < (WINDOW_M / 1000) ** 2 for a, b in centres):
                continue
            plat, plon = offset(lat, lon, dn, de)
            try:
                got = read_window(item, plat, plon, WINDOW_M)
            except Exception as e:
                print(f"   {sid}: read failed ({type(e).__name__}: {str(e)[:80]})"); continue
            if got is None:
                continue
            a, c0, r0, gsd = got
            centres.append((dn, de))
            stem = f"{sid}_{n:02d}"
            href = item["assets"]["image"]["href"]
            base = dict(split=splits[sid], body="Earth", instrument="NAIP (red band)", landform=lf, site=sid, site_name=name,
                        frame_id=item["id"], lat=f"{plat:.5f}", lon_east=f"{plon:.5f}", source_resolution_m_px=gsd,
                        incidence_deg=f"{inc:.1f}", sun_azimuth_deg=f"{az:.0f}", utc_start=date, source_url=href,
                        note="incidence at local solar noon on the flight date")
            moon_chip = fx.resample(a, gsd, 1.0, (fx.CHIP, fx.CHIP))
            f = f"moon-scale/{lf}/{stem}.png"
            (out / "chips" / f).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(moon_chip).save(out / "chips" / f, optimize=True)
            rows.append(dict(base, file_name=f, scale_set="Moon", resolution_m_px=1.0, resample_factor=round(gsd / 1.0, 4),
                             source_x0=c0, source_y0=r0, source_side_px=a.shape[0]))
            if fx.usable(gsd, "Mars"):
                s = round(WINDOW_M / 2 / gsd); o = (a.shape[0] - s) // 2
                mars_chip = fx.resample(a[o:o + s, o:o + s], gsd, 0.5, (fx.CHIP, fx.CHIP))
                f = f"mars-scale/{lf}/{stem}.png"
                (out / "chips" / f).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mars_chip).save(out / "chips" / f, optimize=True)
                rows.append(dict(base, file_name=f, scale_set="Mars", resolution_m_px=0.5, resample_factor=round(gsd / 0.5, 4),
                                 source_x0=c0 + o, source_y0=r0 + o, source_side_px=s))
            n += 1
        print(f"   {lf:<17} {sid:<20} {item['id']}  {gsd:.1f} m  i={inc:.0f}  {n} windows  ({splits[sid]})", flush=True)
    rows = [r for r in rows if Path(r["file_name"]).stem not in DROP]
    fx.write_csv(out / "metadata.csv", rows, FIELDS)
    sheet(out, rows)
    print(f"{len(rows)} chips in {out}: " + ", ".join(f"{s}-scale {sum(r['scale_set'] == s for r in rows)}" for s in ("Moon", "Mars")))


def sheet(out, rows, t=112, cols=12):
    """contact-sheet.jpg: every moon-scale chip, one row block per site, labelled."""
    rs = [r for r in rows if r["scale_set"] == "Moon"]
    sites = list(dict.fromkeys(r["site"] for r in rs))
    per = {s: [r for r in rs if r["site"] == s] for s in sites}
    hgt = sum(20 + math.ceil(len(per[s]) / cols) * (t + 4) for s in sites)
    im = Image.new("RGB", (cols * (t + 4) + 4, hgt + 4), (12, 22, 40)); dr = ImageDraw.Draw(im); y = 4
    for s in sites:
        dr.text((6, y + 4), f"{per[s][0]['landform'].upper()}  {s}  ({per[s][0]['split']})", fill=(240, 136, 78)); y += 20
        for i, r in enumerate(per[s]):
            im.paste(Image.open(out / "chips" / r["file_name"]).resize((t, t)).convert("RGB"), (4 + (i % cols) * (t + 4), y + (i // cols) * (t + 4)))
        y += math.ceil(len(per[s]) / cols) * (t + 4)
    im.save(out / "contact-sheet.jpg", quality=86)


if __name__ == "__main__":
    o = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else HERE / "data/earth-hard-negatives"
    if o.exists():
        import shutil; shutil.rmtree(o / "chips", ignore_errors=True)
    build(o, int(sys.argv[sys.argv.index("--per-site") + 1]) if "--per-site" in sys.argv else 12)
