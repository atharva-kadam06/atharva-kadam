*Name:* Atharva B. Kadam 
| *Email:* atharva0215@gmail.com 
| Run: `python src/checker.py data/raw`
 
Video: https://drive.google.com/file/d/1jeRSbfvYx3p2YP98xBj7toB55nfTiK-x/view?usp=sharing


# Weather Station Data Quality Checker

Aeron Systems – AI Research Engineer Intern assignment.

## Purpose

A volunteer network of weather stations sends in six weeks of 10-minute readings, GPS sentences and maintenance notes. Nobody has checked them. This checker reads a data pack, finds the problems that look real, and writes one row per problem to `flags.csv`, so the network coordinator can decide which data is good enough for the climate summary and where to send the technician.

## What the checker does

Each check works from physical limits, the data itself or `stations.csv`. Nothing is hardcoded per station, so it can run on another pack in the same format.

| Area | Checks |
|---|---|
| **Timestamps** | Unparseable timestamps, duplicate timestamps (identical rows vs conflicting values), backward clock jumps, data gaps of 3+ missing samples, timestamps off the logging grid, logger interval vs `stations.csv` |
| **Missing values** | Placeholder codes (e.g. -999, 9999), empty channels |
| **Physical limits** | Impossible temperature, pressure, wind speed/direction, humidity outside 0–100%, humidity pinned above 100%, negative rain, sunlight at night or above a clear-sky model, pressure inconsistent with station elevation |
| **Flatlines** | Runs of identical values per channel, ignoring expected zeros (no rain, night-time sunlight, calm wind). A run that most other stations share is kept as real. |
| **Rain bursts** | Very large bursts are kept only if a neighbouring station also recorded rain |
| **Cross-station** | Each station vs the median of the others: sustained offsets or drift (temperature, humidity, pressure, sunlight) and isolated spikes. Needs at least 4 stations. |
| **Clocks and GPS** | NMEA checksum, `$GPRMC` time vs logger time (offset and drift), GPS position and altitude vs `stations.csv`, and a sunlight-peak vs solar-noon clock check |
| **Maintenance log** | If `maintenance_log.md` exists, nearby log lines are appended to a flag's note. It is not used to create flags. |

After the checks, a clean-up step removes flags that are consequences of another flag (for example sunlight flags inside a shifted-clock period) and reports a logger restart once instead of three times.

## Technologies

Python 3 with `pandas` and `numpy`, plus the standard library (`argparse`, `pathlib`, `re`, `math`, `sys`). Install them with `requirements.txt`.

## Project structure

```
Aeron-Assignment/
├── README.md
├── DECISIONS.md          written by me
├── report.html           one-page network health report
├── flags.csv             checker output for the assignment pack
├── requirements.txt
├── src/
│   └── checker.py        the checker
├── tests/
│   ├── make_synthetic_pack.py   builds a small fake pack with known faults
│   └── test_checker.py          runs the checker on that pack and asserts the expected flags
├── ai_logs/              exports of AI chats
└── data/raw/             input pack (not committed)
```

## Setup and run (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/checker.py data/raw
```

The pack folder is the single required argument. `flags.csv` is written to the folder you run the command from. Use `--out <file>` to choose another name. If `flags.csv` is locked (for example open in Excel), the checker writes `flags_new.csv` instead and says so.

To run the tests:

```powershell
python tests/test_checker.py
```

### Expected pack layout

```
<pack>/
├── stations.csv            station id, coordinates, elevation, logger interval
├── data/<station_id>.csv   timestamp_utc, temp_c, rh_pct, pressure_hpa, wind_kmh,
│                           wind_dir_deg, rain_mm, ghi_wm2
├── gps/<station_id>.nmea   "<logger timestamp>,<NMEA sentence>"
└── maintenance_log.md      optional
```

## Output: `flags.csv`

One row per problem episode.

| Column | Meaning |
|---|---|
| `station_id` | Station, e.g. `S03` |
| `channel` | A data column (e.g. `temp_c`), `all` (every channel, usually a clock or timestamp problem), or `metadata` |
| `start_utc`, `end_utc` | Start and end of the problem, `YYYY-MM-DD HH:MM`. These are times as they appear in the file (logger time). |
| `issue` | A few words describing the problem |
| `action` | `exclude`, `correct` or `keep` (below) |
| `note` | Evidence in a sentence or two. For `correct`, it says how to correct. |

**Actions**

- **`exclude`**: the values are impossible, ambiguous or unexplained, and nothing safe recovers them. Leave them out of the summary.
- **`correct`**: the error is known and repeatable (duplicate rows, a steady clock shift, a small constant offset), so it can be fixed. The note says how.
- **`keep`**: it looks odd but another source suggests it is real, or it concerns metadata only and does not change the weather values.

When the checker cannot tell `correct` from `exclude`, it chooses `exclude`.

## Input data is not modified

The checker only reads the pack. The only file it writes is `flags.csv` (or `flags_new.csv`), in the folder where it is run. The pack is not committed to this repository.

## Limitations and what I did not get to

- Thresholds (flatline lengths, correction limits, rain burst size, etc.) were set from general physical reasoning, not tuned on this data. They are constants near the top of `src/checker.py`.
- There is no step-change check for wind speed or direction, and no check for rain under-catch (for example a blocked funnel).
- Cross-station checks need at least 4 stations and assume most stations are healthy.
- Maintenance-log lines are only attached to notes. They are not parsed for meaning.
- A GPS-based clock correction is reported in the note, but the checker does not apply it to the data.
- The tests use a synthetic pack, built with the checker's own solar formulas. They are a regression check, not proof of accuracy on real data.
