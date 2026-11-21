"""
Where the Sun is, for frames whose archive label does not say (Chandrayaan-2 OHRC; NAIP aerial photos on Earth).

Moon: the selenographic position of the Sun (the sub-solar point) from Meeus, Astronomical Algorithms ch. 25 / 47 / 53:
low-precision Sun, main terms of the Moon (they enter only through the small Earth-Moon parallax term), optical
libration formulas with the Sun's selenocentric direction; physical libration and nutation (< 0.05 deg) are left out.
Checked against the incidence ODE gives for the LROC NAC terrain tiles: `python xenarch_sun.py` prints the error.

Earth: the NOAA solar-position equations (declination, equation of time), good to ~0.1 deg.

  incidence_deg, sun_azimuth_deg = moon_sun("2020-02-29T07:39:31Z", lat, lon_east)
  incidence_deg, sun_azimuth_deg = earth_sun("2022-06-04T19:00:00Z", lat, lon_east)
Azimuth is measured from north through east (degrees, where the light comes from).
"""
import math
from datetime import datetime, timezone

D = math.radians


def julian_day(utc):
    """ISO time ('2020-02-29T07:39:31.2111Z', with or without zone) or datetime -> Julian Day (UTC; TT - UTC ~ 69 s is
    0.01 deg of lunar rotation, ignored)."""
    if isinstance(utc, str):
        s = utc.strip().rstrip("Z").replace(" ", "T")
        head, _, frac = s.partition(".")
        utc = datetime.fromisoformat(head[:19]).replace(microsecond=int((frac[:6] + "000000")[:6]) if frac[:1].isdigit() else 0)
    if utc.tzinfo:
        utc = utc.astimezone(timezone.utc).replace(tzinfo=None)
    return (utc - datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0


def _sun_ecliptic(T):
    """Apparent geocentric ecliptic longitude of the Sun (deg) and Earth-Sun distance (km), Meeus ch. 25."""
    L0 = 280.46646 + 36000.76983 * T + 0.0003032 * T * T
    M = 357.52911 + 35999.05029 * T - 0.0001537 * T * T
    e = 0.016708634 - 0.000042037 * T
    C = ((1.914602 - 0.004817 * T) * math.sin(D(M)) + (0.019993 - 0.000101 * T) * math.sin(D(2 * M))
         + 0.000289 * math.sin(D(3 * M)))
    nu = M + C
    R = 1.000001018 * (1 - e * e) / (1 + e * math.cos(D(nu)))
    omega = 125.04 - 1934.136 * T
    lam = L0 + C - 0.00569 - 0.00478 * math.sin(D(omega))
    return lam % 360, R * 149597870.7


def subsolar_moon(utc):
    """(latitude, east longitude) of the sub-solar point on the Moon, degrees."""
    T = (julian_day(utc) - 2451545.0) / 36525
    Lp = 218.3164477 + 481267.88123421 * T
    Dm = 297.8501921 + 445267.1114034 * T
    M = 357.5291092 + 35999.0502909 * T
    Mp = 134.9633964 + 477198.8675055 * T
    F = 93.2720950 + 483202.0175233 * T
    Om = 125.0445479 - 1934.1362891 * T
    s = lambda x: math.sin(D(x))
    lam = Lp + 6.289 * s(Mp) + 1.274 * s(2 * Dm - Mp) + 0.658 * s(2 * Dm) + 0.214 * s(2 * Mp) - 0.186 * s(M) - 0.114 * s(2 * F)
    beta = 5.128 * s(F) + 0.281 * s(Mp + F) + 0.278 * s(Mp - F) + 0.173 * s(2 * Dm - F)
    dist = 385000.56 - 20905 * math.cos(D(Mp)) - 3699 * math.cos(D(2 * Dm - Mp)) - 2956 * math.cos(D(2 * Dm))
    lam0, R = _sun_ecliptic(T)
    # direction of the Sun seen from the Moon (Meeus ch. 53, selenographic position of the Sun)
    lamH = lam0 + 180 + dist / R * 57.296 * math.cos(D(beta)) * s(lam0 - lam)
    betH = dist / R * beta
    I = 1.54242
    W = lamH - Om
    A = math.degrees(math.atan2(s(W) * math.cos(D(betH)) * math.cos(D(I)) - s(betH) * s(I), math.cos(D(W)) * math.cos(D(betH))))
    lon = (A - F) % 360
    lat = math.degrees(math.asin(-s(W) * math.cos(D(betH)) * s(I) - s(betH) * math.cos(D(I))))
    return lat, lon


def angles(sub_lat, sub_lon, lat, lon):
    """Incidence (deg from the vertical) and azimuth (deg from north through east, toward the Sun) at (lat, lon)."""
    p, q, dl = D(lat), D(sub_lat), D(sub_lon - lon)
    cos_i = math.sin(q) * math.sin(p) + math.cos(q) * math.cos(p) * math.cos(dl)
    inc = math.degrees(math.acos(max(-1.0, min(1.0, cos_i))))
    az = math.degrees(math.atan2(math.cos(q) * math.sin(dl), math.cos(p) * math.sin(q) - math.sin(p) * math.cos(q) * math.cos(dl)))
    return inc, az % 360


def moon_sun(utc, lat, lon_east):
    return angles(*subsolar_moon(utc), lat, lon_east)


def subsolar_earth(utc):
    """(latitude, east longitude) of the sub-solar point on Earth (NOAA equations)."""
    jd = julian_day(utc)
    T = (jd - 2451545.0) / 36525
    lam, _ = _sun_ecliptic(T)
    eps = 23.439291 - 0.0130042 * T
    dec = math.degrees(math.asin(math.sin(D(eps)) * math.sin(D(lam))))
    ra = math.degrees(math.atan2(math.cos(D(eps)) * math.sin(D(lam)), math.cos(D(lam)))) % 360
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360       # Greenwich mean sidereal time, deg
    return dec, (ra - gmst + 180) % 360 - 180


def earth_sun(utc, lat, lon_east):
    return angles(*subsolar_earth(utc), lat, lon_east)


def solar_noon_utc(date, lon_east):
    """UTC datetime of local solar noon on `date` (YYYY-MM-DD) at a longitude (equation of time within ~1 min)."""
    d = datetime.fromisoformat(str(date)[:10])
    n = d.timetuple().tm_yday
    b = D(360 / 365 * (n - 81))
    eot_min = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    from datetime import timedelta
    return d + timedelta(hours=12 - lon_east / 15 - eot_min / 60)


if __name__ == "__main__":
    import csv, statistics
    rows = list(csv.DictReader(open("data/lroc-nac-set/metadata.csv")))
    err = []
    for r in rows:
        inc, _ = moon_sun(r["utc_start"], float(r["lat"]), float(r["lon_east"]))
        err.append(inc - float(r["incidence_deg"]))
    a = [abs(e) for e in err]
    print(f"LROC NAC tiles: {len(err)}; incidence error vs ODE: median {statistics.median(a):.2f} deg, "
          f"90th pct {sorted(a)[int(0.9 * len(a))]:.2f} deg, max {max(a):.2f} deg, mean signed {statistics.mean(err):+.2f} deg")
    # Earth: solar zenith at local noon on the June solstice at the Tropic of Cancer should be ~0
    print("Earth check, noon zenith 2024-06-20 at 23.44 N:", round(earth_sun(solar_noon_utc("2024-06-20", 0), 23.44, 0)[0], 2))
