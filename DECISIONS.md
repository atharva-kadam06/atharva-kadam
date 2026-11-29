## Aeron Systems AI Research Engineer Intern Assignment

#### Name: Atharva B. Kadam \| email id: atharva0215@gmail.com

#### 1.  *Technician Visit Decision:* 
    I would send the technician to S03 first
    because its temperature readings show repeated problems, an
    80.2-hour flatline at 6.5°C, two readings of 85°C, and two unusual
    drops compared with neighboring stations. One-hour inspection:

    -   0--10 min: Compare temperature with a calibrated thermometer.
    -   10--25 min: Inspect sensor cables and connectors.
    -   25--35 min: Check the radiation shield and sensor placement.
    -   35--50 min: Test or replace the sensor if necessary.
    -   50--60 min: Record findings and verify readings.

    Second choice:
    S06. Its battery failed, the logger restarted, and
    its clock became approximately six hours behind GPS. I would inspect
    the battery, logger and GPS synchronization. S08 is another concern,
    but its missing data appears related to a SIM data-plan issue, so I
    would check connectivity remotely first.

#### 2.  *Least Certain Flag:* 
    I consider the S02 humidity offset the least
    certain flag. Its readings were approximately 19.5 % points higher
    than other stations for 18 hours. However, local weather, elevation
    and microclimate could explain this difference. I would verify it
    using a calibrated humidity instrument and a suitable reference
    station before concluding that the sensor is faulty.

#### 3.  *AI Mistakes: During development, I identified two issues:*

    1)  The initial checker generated false humidity and pressure flags
        at S03 and S07 because S05's faulty humidity readings distorted
        the network median. I used AI-assisted analysis to identify the
        dependency, exclude S05's affected period from the comparison
        and rerun the checker. The false flags disappeared.
    2)  An earlier patch also contained a bug. I identified it during
        testing, corrected the logic and reran the checker. The output
        reduced from 160 rows to 19, with the remaining findings
        requiring raw-data verification.

#### 4.  *Automating 500 Stations:*

    -   I would automate missing-data detection, duplicate detection,
        basic range checks.

    -   I would require human review before changing station
        coordinates, correcting clock or excluding unusual weather
        readings. Original data must never be overwritten, and every
        decision should have an audit trail.

    -   I would never allow the system to overwrite original
        measurements or silently apply uncertain corrections. Every flag
        should retain its evidence, reason, action and audit history. I
        would also introduce monitoring for failed checks and periodic
        reviews of detection thresholds. This would make the system
        safer and easier to maintain across 500 stations.

#### 5.  *Manual Solar Noon Calculation for S04:*

    For S04 on 20 March 2025, the longitude from "stations.csv" is
    −105.146° (West). Using the approximate equation of time of −8.16
    minutes, based on the NOAA solar calculation method:

    Formula:

    UTC solar noon = 720 − (4 × longitude) − equation of time = 720 − (4
    × −105.146) − (−8.16) = 720 + 420.584 + 8.16 = 1148.744 minutes
    1148.744 ÷ 60 = 19.1457 hours Therefore, the estimated solar noon is
    approximately 19:09 UTC on 20 March 2025.
