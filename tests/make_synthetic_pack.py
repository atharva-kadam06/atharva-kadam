"""Build a small fake pack with known injected faults (for testing checker.py only).

Usage: python tests/make_synthetic_pack.py <out_folder>

The stations sit in Colorado (lon ~ -105) on purpose: there the sunlit hours straddle UTC
midnight, which is the case that broke the first version of the sun-position clock check.
The injected faults (and the regressions they guard against) are listed in EXPECTED.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from checker import cos_zenith, clear_sky_ghi  # noqa: E402

rng = np.random.default_rng(1)
out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_pack")
(out / "data").mkdir(parents=True, exist_ok=True)
(out / "gps").mkdir(exist_ok=True)

stations = [("S01", 39.70, -105.00, 1600), ("S02", 39.75, -104.90, 1650), ("S03", 39.60, -105.10, 1700),
            ("S04", 39.80, -104.95, 1620), ("S05", 39.65, -104.85, 1580), ("S06", 39.72, -105.05, 1610),
            ("S07", 39.68, -104.92, 1640), ("S08", 39.77, -105.08, 1660)]
pd.DataFrame(stations, columns=["station_id", "lat", "lon", "elevation_m"]).assign(
    logger_interval_s=600).to_csv(out / "stations.csv", index=False)

N = 144 * 21
idx = pd.date_range("2025-03-01", periods=N, freq="10min")
ph = 2 * np.pi * (((idx.hour + idx.minute / 60).values - 21) / 24)   # temp peaks ~21 UTC (afternoon, MT)
base_t = 8 + 9 * np.cos(ph)
storm = np.zeros(N); storm[1000:1006] = 2.0                           # shared storm
drizzle = np.zeros(N); drizzle[2000:2011] = 0.2                       # 11 identical tips: REAL, must not flag
cloud_afternoon = np.ones(N)                                          # shared afternoon cloud on 3 days
for d0 in (6, 7, 12, 13, 17):
    s0 = 144 * d0 + 120
    cloud_afternoon[s0:s0 + 40] = 0.5                                 # weather shared by ALL stations


def checksum(body):
    x = 0
    for c in body:
        x ^= ord(c)
    return f"{x:02X}"


for sid, lat, lon, elev in stations:
    cz = cos_zenith(idx, lat, lon)
    p0 = 1013.25 * (1 - 2.25577e-5 * elev) ** 5.25588
    d = pd.DataFrame({
        "timestamp_utc": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "temp_c": base_t + rng.normal(0, .3, N) - (elev - 1600) * 0.0065,
        "rh_pct": np.clip(60 - 2 * (base_t - 8) + rng.normal(0, 1, N), 5, 95),
        "pressure_hpa": p0 + 4 * np.sin(np.arange(N) / 500) + rng.normal(0, .1, N),
        "wind_kmh": np.abs(rng.normal(8, 3, N)) + 0.1,
        "wind_dir_deg": rng.uniform(0, 360, N),
        "rain_mm": storm + drizzle + (rng.random(N) < .01) * 0.2,
        "ghi_wm2": np.clip(clear_sky_ghi(cz) * rng.uniform(.85, 1, N) * cloud_afternoon, 0, None),
    })
    gps_shift = pd.Series(0, index=idx)   # seconds the LOGGER clock differs from true UTC

    if sid == "S02":
        d.loc[500:1100, "temp_c"] += 3.5                                 # small steady offset -> correct
    if sid == "S03":
        d.loc[300:420, "temp_c"] = round(d.loc[300, "temp_c"], 1)        # flatline 2 h
        d.loc[900:905, "rh_pct"] = 113                                   # rh far above range
        d = pd.concat([d, d.iloc[1500:1503]]).sort_values("timestamp_utc", kind="stable")
    if sid == "S04":
        d.loc[1200, "rain_mm"] = 80                                      # lone burst, no neighbour rain
    if sid == "S05":
        d.loc[1400:1402, "temp_c"] = -999                                # sentinel
        d.loc[1600:2000, "rh_pct"] = 100 + rng.uniform(0, 3, 401)        # pinned/saturated 2.8 days
    if sid == "S01":
        d.loc[2400:2480, "rh_pct"] -= 25                                 # big humidity offset -> exclude
    if sid == "S08":
        d = d.drop(index=range(900, 1100))                               # 33 h gap (pressure artefact trap)
    if sid == "S07":
        d = pd.concat([d, d.iloc[432:576]])                              # one day replayed at end of file
    if sid == "S06":
        # logger clock reset to UTC-6 after a "battery swap" at row 1500
        shift = pd.Timedelta(hours=-6)
        t = pd.to_datetime(d["timestamp_utc"])
        t.iloc[1500:] = t.iloc[1500:] + shift
        d["timestamp_utc"] = t.dt.strftime("%Y-%m-%d %H:%M:%S")
        for d0 in (14, 15, 18):                                          # station-specific cloud, post-fault
            s0 = 144 * d0 + 60
            d.loc[s0:s0 + 50, "ghi_wm2"] *= 0.4
        gps_shift.iloc[1500:] = -6 * 3600
    d.to_csv(out / "data" / f"{sid}.csv", index=False)

    lines = []
    for k in range(0, N, 6):                                             # hourly GPS fixes
        t = idx[k]
        lt = t + pd.Timedelta(seconds=int(gps_shift.iloc[k]))
        la, lo = abs(lat), abs(lon)
        body = (f"GPRMC,{t:%H%M%S}.00,A,{int(la) * 100 + (la - int(la)) * 60:09.4f},N,"
                f"{int(lo) * 100 + (lo - int(lo)) * 60:010.4f},W,0.0,0.0,{t:%d%m%y},,,A")
        lines.append(f"{lt:%Y-%m-%d %H:%M:%S},${body}*{checksum(body)}")
    (out / "gps" / f"{sid}.nmea").write_text("\n".join(lines) + "\n")

(out / "maintenance_log.md").write_text(
    "# Log\n- 2025-03-11 S06: battery swapped, logger rebooted.\n")

EXPECTED = """
EXPECTED (see run_tests below)
 S06  all        clock behind GPS ~6 h from 2025-03-11 -> ONE 'correct' flag; no night-sun / spike noise
 S07  all        identical duplicate rows (1 day replayed) -> 'correct'; NO week-long 'clock jumped backwards'
 S05  rh_pct     pinned above 100% ~2.8 days -> ONE 'exclude' row (no fragments, no 'subtract 50')
 S01  rh_pct     -25 offset -> 'exclude' (too large to correct)
 S02  temp_c     +3.5 offset -> 'correct'
 S03  temp flat, rh 113, dup rows;  S04 lone 80 mm rain; S05 -999 sentinel;  S08 gap
 NONE of: clock-vs-sun on shared cloudy days, rain-repeat flags, pressure offsets caused by S08's gap
"""
print(EXPECTED)