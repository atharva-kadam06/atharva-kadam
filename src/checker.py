#!/usr/bin/env python3
"""
checker.py - data-quality checker for a weather-station data pack.

Usage (one command, run from anywhere; flags.csv lands in the CURRENT directory):

    python src/checker.py <pack_folder>

Pack layout (as described in the assignment):
    stations.csv                 station metadata (id, lat, lon, elevation, interval)
    data/<station_id>.csv        timestamp_utc,temp_c,rh_pct,pressure_hpa,wind_kmh,
                                 wind_dir_deg,rain_mm,ghi_wm2
    gps/<station_id>.nmea        "<logger timestamp>,<NMEA sentence>"  ($GPRMC / $GPGGA)
    maintenance_log.md           optional free text, only used to annotate notes

Output: flags.csv with columns
    station_id, channel, start_utc, end_utc, issue, action, note
    channel in {a column name, all, metadata}; action in {exclude, correct, keep}

Design rules
  * Nothing is hardcoded per station. Thresholds are physical limits, or are scaled
    from the data itself (robust MAD), or from the station's own metadata.
  * Every check is wrapped so one bad file never stops the run.
  * Flags are grouped into runs (one row per episode, not per sample).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg", "rain_mm", "ghi_wm2"]
FLAG_COLS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]
TS_FMT = "%Y-%m-%d %H:%M"
SENTINELS = {-999.0, -9999.0, -999.9, -99999.0, 9999.0, 99999.0, -32768.0, 32767.0, 65535.0}

# Physical limits: (hard_low, hard_high). Values outside are impossible for a surface station.
HARD_LIMITS = {
    "temp_c": (-60.0, 60.0),
    "pressure_hpa": (300.0, 1090.0),
    "wind_kmh": (0.0, 250.0),
    "wind_dir_deg": (0.0, 360.0),
    "rain_mm": (0.0, 100.0),  # per logger interval
}
# Cross-station thresholds: (sustained offset floor, isolated spike floor)
CROSS = {
    "temp_c": (2.0, 6.0),
    "rh_pct": (8.0, 25.0),
    "pressure_hpa": (3.0, 5.0),
    "ghi_ratio": (0.25, None),  # ghi / clear-sky
}


# --------------------------------------------------------------------------- helpers
class Flags:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, sid, channel, start, end, issue, action, note):
        assert action in ("exclude", "correct", "keep")
        self.rows.append(dict(
            station_id=sid, channel=channel,
            start_utc=pd.Timestamp(start).strftime(TS_FMT),
            end_utc=pd.Timestamp(end).strftime(TS_FMT),
            issue=issue, action=action, note=note))

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=FLAG_COLS)
        if df.empty:
            return df
        return df.drop_duplicates().sort_values(
            ["station_id", "start_utc", "channel"]).reset_index(drop=True)


def warn(msg):
    print(f"[checker] {msg}", file=sys.stderr)


def bool_runs(mask, max_gap=0, min_len=1):
    """Consecutive True runs of a boolean array -> list of (i0, i1) inclusive.
    Runs separated by <= max_gap False samples are merged."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s + 1) >= min_len]


def mad_sigma(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def merge_times(times, gap):
    """Merge sorted timestamps closer than `gap` into (start, end, n) episodes."""
    times = sorted(times)
    out = []
    for t in times:
        if out and (t - out[-1][1]) <= gap:
            out[-1][1] = t
            out[-1][2] += 1
        else:
            out.append([t, t, 1])
    return [tuple(x) for x in out]


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------- solar geometry (NOAA)
def solar_terms(index: pd.DatetimeIndex):
    """Return (equation_of_time_min, declination_rad) for UTC timestamps."""
    doy = index.dayofyear.values
    hour = index.hour.values + index.minute.values / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return eqt, decl


def cos_zenith(index: pd.DatetimeIndex, lat, lon):
    eqt, decl = solar_terms(index)
    minutes = index.hour.values * 60 + index.minute.values + index.second.values / 60.0
    tst = minutes + eqt + 4.0 * lon  # true solar time, minutes
    ha = np.radians(tst / 4.0 - 180.0)
    phi = math.radians(lat)
    return math.sin(phi) * np.sin(decl) + math.cos(phi) * np.cos(decl) * np.cos(ha)


def clear_sky_ghi(cosz):
    """Haurwitz clear-sky model (W/m2). Simple, no inputs needed."""
    c = np.clip(cosz, 1e-3, None)
    g = 1098.0 * c * np.exp(-0.057 / c)
    return np.where(cosz > 0, g, 0.0)


def solar_noon_utc_minutes(date: pd.Timestamp, lon):
    eqt, _ = solar_terms(pd.DatetimeIndex([date + pd.Timedelta(hours=12)]))
    return 720.0 - 4.0 * lon - float(eqt[0])


# --------------------------------------------------------------------------- loading
def _find_col(cols, *needles):
    for n in needles:
        for c in cols:
            if n in c.lower():
                return c
    return None


def read_stations(pack: Path) -> dict:
    out = {}
    p = pack / "stations.csv"
    if not p.exists():
        warn("stations.csv missing - solar and metadata checks will be skipped")
        return out
    df = pd.read_csv(p)
    idc = _find_col(df.columns, "station_id", "station", "id") or df.columns[0]
    latc, lonc = _find_col(df.columns, "lat"), _find_col(df.columns, "lon")
    elc = _find_col(df.columns, "elev", "alt", "height")
    ivc = _find_col(df.columns, "interval", "period", "log")
    for _, r in df.iterrows():
        sid = str(r[idc]).strip()

        def num(c):
            try:
                return float(r[c]) if c else None
            except (TypeError, ValueError):
                return None
        out[sid] = dict(lat=num(latc), lon=num(lonc), elev=num(elc),
                        interval_s=_parse_interval(r[ivc]) if ivc else None)
    return out


def _parse_interval(v):
    m = re.search(r"(\d+(?:\.\d+)?)", str(v))
    if not m:
        return None
    n = float(m.group(1))
    s = str(v).lower()
    if "min" in s:
        return n * 60
    if "sec" in s or s.endswith("s"):
        return n
    return n * 60 if n <= 60 else n


class StationData:
    def __init__(self, sid, meta):
        self.sid, self.meta = sid, meta
        self.iv = 600  # seconds
        self.raw = None    # grid-indexed numeric frame
        self.clean = None  # raw with excluded values set to NaN
        self.cosz = None
        self.clear = None

    @property
    def has_pos(self):
        return self.meta.get("lat") is not None and self.meta.get("lon") is not None

    def t(self, i):
        return self.raw.index[i]


def load_station(path: Path, meta: dict, flags: Flags):
    sid = path.stem
    sd = StationData(sid, meta)
    df = pd.read_csv(path)
    tcol = _find_col(df.columns, "timestamp", "time", "date") or df.columns[0]
    ts = pd.to_datetime(df[tcol], errors="coerce", utc=True).dt.tz_localize(None)
    for c in CHANNELS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- unparseable timestamps (reported with neighbouring valid times)
    bad = ts.isna().values
    if bad.any():
        prev = ts.ffill().bfill()
        nxt = ts.bfill().ffill()
        for i0, i1 in bool_runs(bad, max_gap=0):
            flags.add(sid, "all", prev.iloc[i0], nxt.iloc[i1], "unparseable timestamp", "exclude",
                      f"{i1 - i0 + 1} row(s) with timestamp that cannot be parsed; times shown are "
                      f"the neighbouring valid rows.")
    df = df.loc[~bad].copy()
    ts = ts.loc[~bad]
    if df.empty:
        warn(f"{sid}: no valid rows")
        return None

    # --- sentinel / missing-value codes
    for c in CHANNELS:
        m = df[c].isin(SENTINELS).values
        if m.any():
            tt = ts[m]
            for a, b, n in merge_times(list(tt), pd.Timedelta(minutes=30)):
                flags.add(sid, c, a, b, "missing-value sentinel", "exclude",
                          f"{n} sample(s) equal a placeholder code such as -999/9999, not a measurement.")
            df.loc[m, c] = np.nan

    # --- backward clock jumps (file order)
    d = ts.diff().dt.total_seconds().values
    for i in np.flatnonzero(d < 0):
        flags.add(sid, "all", ts.iloc[i], ts.iloc[i - 1], "clock jumped backwards", "exclude",
                  f"Timestamp goes back {abs(d[i]) / 60:.0f} min in file order; the overlapped span "
                  f"is ambiguous (repeated or shifted clock).")

    # --- duplicates
    df["_ts"] = ts.values
    dup = ts.duplicated(keep=False).values
    if dup.any():
        sub = df.loc[dup]
        nun = sub.groupby("_ts")[CHANNELS].nunique(dropna=False).max(axis=1)
        conflict = set(nun[nun > 1].index)
        same = set(nun[nun <= 1].index)
        for tag, tset, action, txt in (
                ("conflicting duplicate timestamps", conflict, "exclude",
                 "same timestamp appears with different values; cannot tell which is right."),
                ("identical duplicate rows", same, "correct", "exact repeated rows; drop the copies.")):
            for a, b, n in merge_times(list(tset), pd.Timedelta(minutes=30)):
                flags.add(sid, "all", a, b, tag, action, f"{n} duplicated timestamp(s): {txt}")
        for t in conflict:  # drop ambiguous rows entirely
            df = df[df["_ts"] != t]
    df = df.drop_duplicates(subset="_ts", keep="first").sort_values("_ts")
    ts = pd.DatetimeIndex(df["_ts"])

    # --- interval, gaps, off-grid
    diffs = np.diff(ts.values).astype("timedelta64[s]").astype(float)
    iv = float(np.median(diffs)) if len(diffs) else 600.0
    iv = max(iv, 1.0)
    sd.iv = int(round(iv))
    mi = meta.get("interval_s")
    if mi and abs(mi - iv) > 1:
        flags.add(sid, "metadata", ts[0], ts[-1], "logger interval disagrees with metadata", "keep",
                  f"stations.csv says {mi:.0f}s but the data steps by {iv:.0f}s; used {iv:.0f}s.")
    gapmask = diffs > 1.5 * iv
    for i in np.flatnonzero(gapmask):
        missing = int(round(diffs[i] / iv)) - 1
        if missing >= 3:
            flags.add(sid, "all", ts[i] + pd.Timedelta(seconds=iv), ts[i + 1] - pd.Timedelta(seconds=iv),
                      "data gap", "exclude",
                      f"{missing} consecutive samples missing ({missing * iv / 3600:.1f} h); do not interpolate.")
    off = np.asarray((ts - ts.floor(f"{sd.iv}s")).total_seconds()) > 1
    if off.mean() > 0.02:
        for i0, i1 in bool_runs(off, max_gap=3, min_len=6):
            flags.add(sid, "all", ts[i0], ts[i1], "timestamps off the logging grid", "correct",
                      f"{(off[i0:i1 + 1]).sum()} rows not on {sd.iv}s boundaries; snapped to nearest slot.")

    # --- regular grid
    df.index = ts.round(f"{sd.iv}s")
    df = df[~df.index.duplicated(keep="first")]
    grid = pd.date_range(df.index.min(), df.index.max(), freq=f"{sd.iv}s")
    sd.raw = df[CHANNELS].reindex(grid)
    sd.clean = sd.raw.copy()
    if sd.has_pos:
        sd.cosz = cos_zenith(grid, meta["lat"], meta["lon"])
        sd.clear = clear_sky_ghi(sd.cosz)

    # --- channels that are absent / empty
    for c in CHANNELS:
        if sd.raw[c].notna().sum() == 0:
            flags.add(sid, c, grid[0], grid[-1], "channel empty or missing", "exclude",
                      "no numeric values in the whole file for this channel.")
    return sd


# --------------------------------------------------------------------------- per-station checks
def flag_mask(flags, sd, ch, mask, issue, action, note_fn, max_gap=2, min_len=1, blank=True):
    """Turn a boolean mask on the grid into run flags. Optionally NaN them in sd.clean."""
    mask = np.asarray(mask, dtype=bool)
    for i0, i1 in bool_runs(mask, max_gap=max_gap, min_len=min_len):
        seg = sd.raw[ch].iloc[i0:i1 + 1]
        flags.add(sd.sid, ch, sd.t(i0), sd.t(i1), issue, action, note_fn(seg, i1 - i0 + 1))
    if blank and action == "exclude":
        sd.clean.loc[mask, ch] = np.nan


def check_ranges(sd: StationData, flags: Flags):
    r = sd.raw
    for ch, (lo, hi) in HARD_LIMITS.items():
        if ch == "rain_mm":
            continue  # handled with neighbours in check_rain
        v = r[ch].values
        m = (v < lo) | (v > hi)
        flag_mask(flags, sd, ch, m, "physically impossible value", "exclude",
                  lambda s, n, lo=lo, hi=hi: f"{n} sample(s), range {s.min():.1f} to {s.max():.1f}; "
                                             f"outside plausible {lo:g} to {hi:g}.")
    # humidity
    v = r["rh_pct"].values
    flag_mask(flags, sd, "rh_pct", (v > 100) & (v <= 105), "rh slightly above 100%", "correct",
              lambda s, n: f"{n} sample(s) up to {s.max():.1f}%; sensor over-read, clip to 100.", blank=False)
    flag_mask(flags, sd, "rh_pct", (v > 105) | (v < 0), "rh outside 0-100%", "exclude",
              lambda s, n: f"{n} sample(s), range {s.min():.1f} to {s.max():.1f}%.")
    # negative rain
    v = r["rain_mm"].values
    flag_mask(flags, sd, "rain_mm", v < 0, "negative rain", "exclude",
              lambda s, n: f"{n} sample(s) below zero (min {s.min():.2f}).")

    # pressure vs elevation (metadata consistency)
    el = sd.meta.get("elev")
    p = sd.clean["pressure_hpa"].dropna()
    if el is not None and len(p) > 100:
        expected = 1013.25 * (1 - 2.25577e-5 * el) ** 5.25588
        dev = float(p.median() - expected)
        if abs(dev) > 25:
            flags.add(sd.sid, "metadata", p.index[0], p.index[-1],
                      "pressure inconsistent with station elevation", "keep",
                      f"median {p.median():.0f} hPa vs ~{expected:.0f} expected at {el:.0f} m "
                      f"(diff {dev:+.0f}); wrong elevation or sea-level-reduced pressure. "
                      f"Fine for relative checks, not for absolute comparison.")

    # sunlight vs sun position
    if sd.cosz is not None:
        g = r["ghi_wm2"].values
        cz = sd.cosz
        flag_mask(flags, sd, "ghi_wm2", (g < -10), "negative sunlight", "exclude",
                  lambda s, n: f"{n} sample(s), min {s.min():.0f} W/m2.")
        night = (cz < -0.1) & (g > 25)
        flag_mask(flags, sd, "ghi_wm2", night, "sunlight reading at night", "exclude",
                  lambda s, n: f"{n} sample(s) up to {s.max():.0f} W/m2 with the sun well below the horizon; "
                               f"sensor fault, light leak, or clock error.", max_gap=3)
        over = (cz > 0.05) & (g > 1.3 * sd.clear + 60)
        flag_mask(flags, sd, "ghi_wm2", over, "sunlight above clear-sky maximum", "exclude",
                  lambda s, n: f"{n} sample(s) up to {s.max():.0f} W/m2, above what the sun's position "
                               f"allows (clear sky + 30%).")


def _neighbours_flat(others, ch, a, b):
    vals = []
    for o in others:
        s = o.clean[ch].loc[a:b].dropna()
        if len(s) >= 0.5 * max(1, len(o.clean.loc[a:b])):
            vals.append(float(s.max() - s.min()) <= 1e-9)
    return vals


def check_flatlines(sd: StationData, flags: Flags, others):
    iv = sd.iv
    n_of = lambda hours: max(3, int(math.ceil(hours * 3600 / iv)))
    r = sd.raw
    wind = r["wind_kmh"].values

    # (channel, eligible mask, hours, issue)
    specs = [
        ("temp_c", np.ones(len(r), bool), 3, "temperature flatlined"),
        ("rh_pct", r["rh_pct"].values < 99.5, 4, "humidity flatlined"),
        ("rh_pct", r["rh_pct"].values >= 99.5, 24, "humidity stuck at saturation"),
        ("pressure_hpa", np.ones(len(r), bool), 6, "pressure flatlined"),
        ("wind_kmh", wind > 0, 3, "wind speed flatlined"),
        ("wind_kmh", wind == 0, 24, "wind speed stuck at zero"),
        ("wind_dir_deg", wind > 0, 3, "wind direction flatlined"),
        ("rain_mm", r["rain_mm"].values > 0, 1, "rain gauge repeating same non-zero value"),
    ]
    if sd.cosz is not None:
        specs.append(("ghi_wm2", sd.cosz > 0.15, 1, "daytime sunlight flatlined"))

    for ch, elig, hours, issue in specs:
        v = r[ch].values
        ok = elig & ~np.isnan(v)
        if not ok.any():
            continue
        # group id changes whenever value changes, sample missing, or not eligible
        same = np.r_[False, (v[1:] == v[:-1]) & ok[1:] & ok[:-1]]
        gid = np.cumsum(~same)
        minlen = n_of(hours)
        for g in np.unique(gid[ok]):
            idx = np.flatnonzero((gid == g) & ok)
            if len(idx) < minlen:
                continue
            a, b = sd.t(idx[0]), sd.t(idx[-1])
            val = v[idx[0]]
            nb = _neighbours_flat(others, ch, a, b)
            if len(nb) >= 2 and np.mean(nb) >= 0.5:
                flags.add(sd.sid, ch, a, b, issue + " (shared with neighbours)", "keep",
                          f"constant {val:g} for {len(idx) * iv / 3600:.1f} h, but most other stations are "
                          f"also flat then, so likely real weather.")
                continue
            flags.add(sd.sid, ch, a, b, issue, "exclude",
                      f"value {val:g} unchanged for {len(idx) * iv / 3600:.1f} h "
                      f"({len(idx)} samples)" +
                      ("; neighbours vary normally." if len(nb) >= 2 else "."))
            sd.clean.iloc[idx, sd.clean.columns.get_loc(ch)] = np.nan


# --------------------------------------------------------------------------- network checks
def check_rain(stations: dict, flags: Flags):
    for sd in stations.values():
        rain = sd.raw["rain_mm"]
        per = rain.values
        win = max(1, int(3600 / sd.iv))
        hour = rain.rolling(win, min_periods=1).sum().values
        burst = (per > 30) | (hour > 100)
        if not np.nansum(burst):
            continue
        others = [o for k, o in stations.items() if k != sd.sid]
        for i0, i1 in bool_runs(np.nan_to_num(burst).astype(bool), max_gap=win):
            a, b = sd.t(i0), sd.t(i1)
            w0, w1 = a - pd.Timedelta(hours=2), b + pd.Timedelta(hours=1)
            seen = sum(1 for o in others if (o.raw["rain_mm"].loc[w0:w1] > 0).any())
            peak, tot = np.nanmax(per[i0:i1 + 1]), np.nansum(per[i0:i1 + 1])
            hard = peak > HARD_LIMITS["rain_mm"][1]
            if seen >= 1 and not hard:
                flags.add(sd.sid, "rain_mm", a, b, "extreme rain burst, corroborated", "keep",
                          f"peak {peak:.1f} mm/interval, {tot:.0f} mm total; {seen} other station(s) "
                          f"also recorded rain in the window.")
            else:
                flags.add(sd.sid, "rain_mm", a, b, "implausible rain burst", "exclude",
                          f"peak {peak:.1f} mm/interval, {tot:.0f} mm in the burst; "
                          f"{'above physical limit' if hard else 'no other station saw rain'} "
                          f"(possible tipping-bucket fault or knock).")
                m = np.zeros(len(per), bool)
                m[i0:i1 + 1] = True
                sd.clean.loc[m, "rain_mm"] = np.nan


def _wide(stations, ch):
    cols = {}
    for sid, sd in stations.items():
        if ch == "ghi_ratio":
            if sd.cosz is None:
                continue
            s = sd.clean["ghi_wm2"] / np.where(sd.clear > 1, sd.clear, np.nan)
            s[sd.cosz < 0.3] = np.nan
        else:
            s = sd.clean[ch]
        cols[sid] = s
    return pd.DataFrame(cols) if cols else pd.DataFrame()


def _runs_on_index(mask, index, max_gap, min_len):
    return [(index[a], index[b], a, b) for a, b in bool_runs(mask, max_gap, min_len)]


def check_cross_station(stations: dict, flags: Flags):
    if len(stations) < 4:
        warn("fewer than 4 stations: cross-station checks are unreliable, skipped")
        return
    for ch, (shift_floor, spike_floor) in CROSS.items():
        wide = _wide(stations, ch)
        if wide.shape[1] < 4:
            continue
        for sid in wide.columns:
            iv = stations[sid].iv
            per_h = 3600.0 / iv
            r = wide[sid] - wide.drop(columns=sid).median(axis=1)
            if r.notna().sum() < 24 * per_h:
                continue
            base = float(r.median())
            win = int(24 * per_h)
            roll = r.rolling(win, center=True, min_periods=win // 2).median()
            d = roll - base
            sigma = mad_sigma(d)
            thr = max(shift_floor, 5 * sigma)
            mask = (d.abs() > thr).fillna(False).values
            small = r.rolling(int(3 * per_h), center=True, min_periods=int(1.5 * per_h)).median() - base
            fine = (small.abs() > 0.6 * thr).fillna(False).values

            for a, b, i0, i1 in _runs_on_index(mask, r.index, int(6 * per_h), int(12 * per_h)):
                # refine edges using the shorter window
                lo, hi = i0, i1
                while lo > 0 and fine[lo - 1]:
                    lo -= 1
                while hi < len(fine) - 1 and fine[hi + 1]:
                    hi += 1
                seg = r.iloc[lo:hi + 1]
                off = float(seg.median() - base)
                spread = mad_sigma(seg)
                label = {"ghi_ratio": "sunlight (vs clear-sky)", "temp_c": "temperature",
                         "rh_pct": "humidity", "pressure_hpa": "pressure"}[ch]
                col = "ghi_wm2" if ch == "ghi_ratio" else ch
                hrs = (hi - lo + 1) / per_h
                if ch != "ghi_ratio" and spread < thr:
                    flags.add(sid, col, r.index[lo], r.index[hi], f"{label} offset vs network", "correct",
                              f"reads {off:+.2f} vs median of other stations for {hrs:.0f} h with steady "
                              f"spread; subtract {off:.2f} (check against a reference before trusting).")
                else:
                    flags.add(sid, col, r.index[lo], r.index[hi], f"{label} drifting/offset vs network",
                              "exclude",
                              f"deviates {off:+.2f} from other stations for {hrs:.0f} h and is not a "
                              f"constant offset; cannot be corrected safely.")
                    stations[sid].clean.loc[r.index[lo]:r.index[hi], col] = np.nan

            # isolated spikes
            if spike_floor is None:
                continue
            sm = r - r.rolling(int(6 * per_h), center=True, min_periods=int(3 * per_h)).median()
            sthr = max(spike_floor, 8 * mad_sigma(sm))
            sm_mask = (sm.abs() > sthr).fillna(False).values
            rain = stations[sid].raw["rain_mm"]
            for a, b, i0, i1 in _runs_on_index(sm_mask, r.index, 1, 1):
                if i1 - i0 + 1 > int(1 * per_h):
                    continue  # long episodes belong to the step check
                val = float(sm.iloc[i0:i1 + 1].iloc[np.argmax(np.abs(sm.iloc[i0:i1 + 1].values))])
                wet = (rain.loc[a - pd.Timedelta(hours=1):b + pd.Timedelta(hours=1)] > 0).any()
                if ch == "temp_c" and val < 0 and wet:
                    flags.add(sid, ch, a, b, "sudden temperature drop with rain", "keep",
                              f"{val:+.1f} vs neighbours coinciding with rain at this station: "
                              f"typical storm cooling, likely real.")
                else:
                    flags.add(sid, ch, a, b, f"isolated {ch} spike vs neighbours", "exclude",
                              f"{val:+.1f} away from the local trend of the other stations, "
                              f"lasting {(i1 - i0 + 1) * iv / 60:.0f} min.")
                    stations[sid].clean.loc[a:b, ch] = np.nan


def check_solar_timing(stations: dict, flags: Flags):
    """Clock check without GPS: centroid of daily sunlight vs computed solar noon."""
    for sd in stations.values():
        if not sd.has_pos or sd.cosz is None:
            continue
        g = sd.clean["ghi_wm2"]
        day_idx = g.index.normalize()
        rows = []
        for day, gd in g.groupby(day_idx):
            m = (sd.cosz[(day_idx == day)] > 0.05)
            if m.sum() < 0.6 * (86400 / sd.iv) * 0.3 or gd.isna().mean() > 0.2:
                continue
            clear = sd.clear[(day_idx == day)]
            ratio = np.nansum(gd.values) / max(np.nansum(clear), 1e-6)
            if ratio < 0.6:  # cloudy day: centroid is biased
                continue
            gg = np.nan_to_num(gd.values)
            minutes = gd.index.hour.values * 60 + gd.index.minute.values
            cen = float((minutes * gg).sum() / gg.sum())
            rows.append((day, cen - solar_noon_utc_minutes(day, sd.meta["lon"])))
        if len(rows) < 3:
            continue
        s = pd.Series(dict(rows))
        bad = (s.abs() > 30).values
        days = s.index
        for i0, i1 in bool_runs(bad, max_gap=0, min_len=2):
            seg = s.iloc[i0:i1 + 1]
            if seg.groupby(np.sign(seg)).ngroups > 1:
                continue
            off = float(seg.median())
            flags.add(sd.sid, "all", days[i0], days[i1] + pd.Timedelta(hours=23, minutes=50),
                      "clock inconsistent with sun position", "correct",
                      f"on clear days the sunlight peak is {off:+.0f} min from computed solar noon "
                      f"({len(seg)} days); timestamps look shifted by about {-off:.0f} min "
                      f"({-off / 60:.1f} h).")


# --------------------------------------------------------------------------- GPS
def nmea_checksum_ok(sentence: str) -> bool:
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return False
    body, _, cs = s[1:].partition("*")
    try:
        want = int(cs[:2], 16)
    except ValueError:
        return False
    x = 0
    for ch in body:
        x ^= ord(ch)
    return x == want


def _ddmm(v, hemi):
    if not v:
        return None
    deg = int(float(v) // 100)
    val = deg + (float(v) - deg * 100) / 60.0
    return -val if hemi in ("S", "W") else val


def parse_gps(path: Path):
    recs, n_bad = [], []
    for line in path.read_text(errors="replace").splitlines():
        if "," not in line:
            continue
        ts_s, _, sent = line.partition(",")
        lt = pd.to_datetime(ts_s.strip(), errors="coerce", utc=True)
        if pd.isna(lt):
            continue
        lt = lt.tz_localize(None)
        sent = sent.strip()
        if not nmea_checksum_ok(sent):
            n_bad.append(lt)
            continue
        f = sent[1:sent.index("*")].split(",")
        kind = f[0][-3:]
        try:
            if kind == "RMC" and len(f) > 9 and f[2] == "A" and f[1] and f[9]:
                hh, mm, ss = int(f[1][0:2]), int(f[1][2:4]), float(f[1][4:])
                dd, mo, yy = int(f[9][0:2]), int(f[9][2:4]), int(f[9][4:6])
                year = 2000 + yy if yy < 80 else 1900 + yy
                gps = pd.Timestamp(year, mo, dd, hh, mm) + pd.Timedelta(seconds=ss)
                recs.append(dict(logger=lt, kind="RMC", gps=gps,
                                 lat=_ddmm(f[3], f[4]), lon=_ddmm(f[5], f[6]), alt=np.nan))
            elif kind == "GGA" and len(f) > 9 and f[6] not in ("", "0"):
                recs.append(dict(logger=lt, kind="GGA", gps=pd.NaT, lat=_ddmm(f[2], f[3]),
                                 lon=_ddmm(f[4], f[5]),
                                 alt=float(f[9]) if f[9] else np.nan))
        except (ValueError, IndexError):
            n_bad.append(lt)
    return pd.DataFrame(recs), n_bad


def check_gps(pack: Path, sid: str, meta: dict, flags: Flags, interval_s: int):
    p = pack / "gps" / f"{sid}.nmea"
    if not p.exists():
        return
    df, bad = parse_gps(p)
    total = len(df) + len(bad)
    if total and len(bad) / total > 0.05:
        flags.add(sid, "metadata", min(bad), max(bad), "GPS sentences failing checksum", "keep",
                  f"{len(bad)} of {total} sentences fail the NMEA checksum; ignored them. "
                  f"Weather data itself is not affected.")
    if df.empty:
        return
    rmc = df[df.kind == "RMC"].copy()

    # --- clock offset
    if not rmc.empty:
        rmc["off"] = (rmc["logger"] - rmc["gps"]).dt.total_seconds()
        tol = 120.0
        huge = rmc["off"].abs() > 86400
        if huge.any():
            a, b = rmc.loc[huge, "logger"].min(), rmc.loc[huge, "logger"].max()
            flags.add(sid, "metadata", a, b, "GPS date wrong (rollover or bad fix)", "keep",
                      f"{huge.sum()} RMC sentence(s) are more than a day away from the logger date; "
                      f"clock cannot be verified from GPS in that span.")
        rm = rmc[~huge].reset_index(drop=True)
        bad_off = (rm["off"].abs() > tol).values
        for i0, i1 in bool_runs(bad_off, max_gap=2, min_len=3):
            seg = rm.iloc[i0:i1 + 1]["off"]
            med, sd_ = float(seg.median()), float(seg.std() if len(seg) > 1 else 0)
            hours = med / 3600
            tz = f" (about {hours:+.1f} h: timezone/DST-like)" if abs(hours - round(hours * 2) / 2) < 0.05 else ""
            if sd_ < 60:
                flags.add(sid, "all", rm["logger"].iloc[i0], rm["logger"].iloc[i1],
                          "logger clock offset from GPS", "correct",
                          f"logger is {med:+.0f} s ahead of GPS UTC{tz} over {len(seg)} fixes; "
                          f"subtract {med:.0f} s from timestamps.")
            else:
                flags.add(sid, "all", rm["logger"].iloc[i0], rm["logger"].iloc[i1],
                          "logger clock drifting vs GPS", "exclude",
                          f"offset varies from {seg.min():.0f} to {seg.max():.0f} s over {len(seg)} "
                          f"fixes; no single correction fits.")
        # slow drift without crossing tolerance
        if len(rm) > 50 and not bad_off.any():
            days = (rm["logger"] - rm["logger"].iloc[0]).dt.total_seconds() / 86400
            if days.iloc[-1] > 2:
                slope = np.polyfit(days, rm["off"], 1)[0]
                if abs(slope) > 20:
                    flags.add(sid, "all", rm["logger"].iloc[0], rm["logger"].iloc[-1],
                              "logger clock drift", "correct",
                              f"clock gains {slope:+.0f} s/day relative to GPS; apply linear correction.")

    # --- position vs metadata and position jumps
    pos = df.dropna(subset=["lat", "lon"])
    if len(pos) >= 5:
        mlat, mlon = float(pos["lat"].median()), float(pos["lon"].median())
        dist = np.array([haversine_km(mlat, mlon, a, b) for a, b in zip(pos["lat"], pos["lon"])])
        far = dist > 1.0
        for i0, i1 in bool_runs(far, max_gap=2, min_len=6):
            flags.add(sid, "metadata", pos["logger"].iloc[i0], pos["logger"].iloc[i1],
                      "GPS position jumped away from usual location", "keep",
                      f"{dist[i0:i1 + 1].max():.1f} km from the station's usual fix; station moved "
                      f"or fixes are bad. Check for a step in the weather channels.")
        if meta.get("lat") is not None and meta.get("lon") is not None:
            dm = haversine_km(mlat, mlon, meta["lat"], meta["lon"])
            if dm > 2.0:
                flags.add(sid, "metadata", pos["logger"].iloc[0], pos["logger"].iloc[-1],
                          "stations.csv coordinates disagree with GPS", "correct",
                          f"median GPS fix is {dm:.1f} km from stations.csv "
                          f"({mlat:.4f}, {mlon:.4f}); solar checks use stations.csv, so recheck them.")
        alt = df["alt"].dropna()
        if meta.get("elev") is not None and len(alt) > 5:
            da = float(alt.median() - meta["elev"])
            if abs(da) > 100:
                flags.add(sid, "metadata", df["logger"].iloc[0], df["logger"].iloc[-1],
                          "GPS altitude disagrees with metadata elevation", "keep",
                          f"GPS median {alt.median():.0f} m vs {meta['elev']:.0f} m in stations.csv "
                          f"(GPS altitude is rough, but {da:+.0f} m is large).")


# --------------------------------------------------------------------------- maintenance log
def load_log(pack: Path):
    p = pack / "maintenance_log.md"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        d = re.search(r"\d{4}-\d{2}-\d{2}", line)
        if not d:
            continue
        out.append((pd.Timestamp(d.group(0)), line.strip(" -*|#\t")))
    return out


def annotate(flags_df: pd.DataFrame, log, known_ids):
    if flags_df.empty or not log:
        return flags_df
    notes = []
    for _, r in flags_df.iterrows():
        s, e = pd.Timestamp(r.start_utc), pd.Timestamp(r.end_utc)
        hits = []
        for d, text in log:
            if s - pd.Timedelta(days=1) <= d <= e + pd.Timedelta(days=1):
                ids = [i for i in known_ids if re.search(rf"\b{re.escape(i)}\b", text)]
                if r.station_id in ids:
                    hits.append(text[:110])
        notes.append(r.note + (f" Log: {' | '.join(hits[:2])}" if hits else ""))
    flags_df = flags_df.copy()
    flags_df["note"] = notes
    return flags_df


# --------------------------------------------------------------------------- main
def run(pack: Path) -> pd.DataFrame:
    flags = Flags()
    meta = read_stations(pack)
    files = sorted((pack / "data").glob("*.csv"))
    if not files:
        raise SystemExit(f"No data/*.csv found under {pack}")
    stations = {}
    for f in files:
        sid = f.stem
        try:
            sd = load_station(f, meta.get(sid, {}), flags)
            if sd is not None:
                stations[sid] = sd
        except Exception as ex:  # keep going on one broken file
            warn(f"{sid}: failed to load ({ex!r})")
            flags.add(sid, "all", "1970-01-01", "1970-01-01", "file could not be read", "exclude", repr(ex)[:150])
    # per-station checks, then network checks
    for sid, sd in stations.items():
        others = [o for k, o in stations.items() if k != sid]
        for name, fn in (("ranges", lambda: check_ranges(sd, flags)),
                         ("flatlines", lambda: check_flatlines(sd, flags, others)),
                         ("gps", lambda: check_gps(pack, sid, sd.meta, flags, sd.iv))):
            try:
                fn()
            except Exception as ex:
                warn(f"{sid}: {name} check failed ({ex!r})")
    for name, fn in (("rain", check_rain), ("cross-station", check_cross_station),
                     ("solar timing", check_solar_timing)):
        try:
            fn(stations, flags)
        except Exception as ex:
            warn(f"{name} check failed ({ex!r})")
    out = annotate(flags.frame(), load_log(pack), set(stations) | set(meta))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Weather-station data-pack checker")
    ap.add_argument("pack", help="folder containing stations.csv, data/, gps/")
    ap.add_argument("--out", default="flags.csv", help="output file (default: ./flags.csv)")
    args = ap.parse_args(argv)
    pack = Path(args.pack)
    if not pack.is_dir():
        raise SystemExit(f"{pack} is not a folder")
    df = run(pack)
    df.to_csv(args.out, index=False, columns=FLAG_COLS)
    warn(f"wrote {len(df)} flags to {args.out}")
    if len(df):
        warn("\n" + df.groupby(["issue", "action"]).size().to_string())


if __name__ == "__main__":
    main()