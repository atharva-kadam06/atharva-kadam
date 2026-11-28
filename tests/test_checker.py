"""Regression test: python tests/test_checker.py   (builds a synthetic pack, runs the checker, asserts)."""
import subprocess, sys, tempfile
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
import checker  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    pack = Path(tmp) / "pack"
    subprocess.run([sys.executable, str(root / "tests" / "make_synthetic_pack.py"), str(pack)],
                   check=True, capture_output=True)
    f = checker.run(pack)

def has(sid, issue, action=None, channel=None):
    m = (f.station_id == sid) & f.issue.str.contains(issue)
    if action: m &= f.action == action
    if channel: m &= f.channel == channel
    return bool(m.any())

def count(**kw):
    m = pd.Series(True, index=f.index)
    for k, v in kw.items():
        m &= f[k].str.contains(v)
    return int(m.sum())

checks = {
    "S06 clock behind GPS (correct)":            has("S06", "clock offset from GPS", "correct"),
    "S06 clock also seen via sun position":      has("S06", "sun position", "correct"),
    "S06 no night-sun / spike knock-on noise":   count(station_id="S06", issue="night|clear-sky|daytime|isolated|vs network") == 0,
    "S06 restart reported once (no jump/gap twins)": not has("S06", "backwards") and not has("S06", "data gap"),
    "S07 replayed day = identical dup (correct)": has("S07", "identical duplicate", "correct"),
    "S07 no week-long backward-jump exclude":    not has("S07", "backwards"),
    "S05 humidity pinned = exactly one row":     count(station_id="S05", channel="rh_pct") == 1 and has("S05", "pinned", "exclude"),
    "S01 big rh offset is exclude, not correct": has("S01", "network", "exclude", "rh_pct"),
    "S02 small temp offset is correct":          has("S02", "temperature offset", "correct", "temp_c"),
    "S03 temp flatline":                         has("S03", "temperature flatlined", "exclude"),
    "S03 rh above range":                        has("S03", "rh outside", "exclude"),
    "S04 lone rain burst excluded":              has("S04", "implausible rain", "exclude"),
    "S05 sentinel":                              has("S05", "sentinel", "exclude"),
    "S08 gap":                                   has("S08", "data gap", "exclude"),
    "no rain-repeat flags":                      count(issue="rain gauge repeating") == 0,
    "no pressure offsets from S08's gap":        count(issue="pressure offset") == 0,
    "no sun-clock flags on shared-cloud days":   count(issue="sun position") == 1,
}
bad = [k for k, ok in checks.items() if not ok]
for k, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + k)
sys.exit(1 if bad else 0)