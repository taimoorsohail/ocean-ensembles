#!/usr/bin/env python3
"""After an IAF member run that blew up (NaNs), add a short-time-step window to the shared storm table, so the
next try steps through the trouble more carefully. Used by hold_members.sh, iaf_member_job.sh and the Gadi
iaf_pair_job.pbs.

    python3 add_storm_window.py <run log> <storm table>

The table (outputs/IAF_logs/storm_windows.txt) has one window per line, read by IAF_sxtdeg_member.jl:
    <first day> <end day> <time step in minutes>   # why
for example  1961-09-01 1961-09-20 15  # NaN at ...
A member uses the smallest time step of all the windows that contain the model date, and 45 minutes outside.

The new window runs from a few days before the run's restart date to 8 days after the blow-up, at
  * 15 minutes if the run was at 45 minutes,
  * half the time step it had if it was already inside a window (but never below 5 minutes).
Exit status 0 when the run blew up and a window now covers it (try again), 1 otherwise (do not).
"""
import re
import sys
from datetime import datetime, timedelta

REFERENCE = datetime(1958, 1, 1)   # model time zero (iaf_reference_date)
NORMAL_STEP = 45.0                 # minutes
FIRST_STORM_STEP = 15.0
SHORTEST_STEP = 5.0

log_file, table_file = sys.argv[1], sys.argv[2]
text = open(log_file, errors="replace").read()
text = re.sub(r"\x1b\[[0-9;]*m", "", text)   # drop terminal colours

nan = re.search(r"time = ([0-9.eE+-]+), iteration = \d+: NaN found", text)
if nan is None:
    print("no NaN in the run log; no window added")
    sys.exit(1)
nan_date = REFERENCE + timedelta(seconds=float(nan.group(1)))

# The run's restart date: its first progress message comes about 100 steps (1-3 days) after the restart
progress = re.search(r"time: ([0-9.]+) days", text)
if progress:
    restart_date = REFERENCE + timedelta(days=float(progress.group(1)) - 4)
else:
    restart_date = nan_date - timedelta(days=31)   # checkpoints are at most 30 days apart

# The time step at the blow-up: the last "Time step set to" message before it (45 minutes if none)
step = NORMAL_STEP
for match in re.finditer(r"Time step set to ([0-9.]+) (minutes|seconds)", text[:nan.start()]):
    step = float(match.group(1)) / (60 if match.group(2) == "seconds" else 1)

new_step = FIRST_STORM_STEP if step > FIRST_STORM_STEP else step / 2
if new_step < SHORTEST_STEP:
    print(f"blew up at {nan_date} with a {step:g}-minute step already; no shorter window added")
    sys.exit(1)

first_day = datetime(restart_date.year, restart_date.month, restart_date.day)
end_day = datetime(nan_date.year, nan_date.month, nan_date.day) + timedelta(days=8)


def windows(path):
    try:
        lines = open(path).read().splitlines()
    except FileNotFoundError:
        return []
    found = []
    for line in lines:
        fields = line.split("#")[0].split()
        if len(fields) == 3:
            found.append((datetime.strptime(fields[0], "%Y-%m-%d"), datetime.strptime(fields[1], "%Y-%m-%d"), float(fields[2])))
    return found


# Another member may have added a window for the same storm already
for start, end, minutes in windows(table_file):
    if start <= first_day and nan_date < end and minutes <= new_step:
        print(f"already covered: {start:%Y-%m-%d} {end:%Y-%m-%d} {minutes:g} min")
        sys.exit(0)

line = (f"{first_day:%Y-%m-%d} {end_day:%Y-%m-%d} {new_step:g}"
        f"  # NaN at {nan_date:%Y-%m-%dT%H:%M} with a {step:g}-minute step ({log_file.split('/')[-1]})\n")
with open(table_file, "a") as table:
    table.write(line)
print("added storm window: " + line.strip())
