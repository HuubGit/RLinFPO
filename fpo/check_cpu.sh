#!/usr/bin/env bash
# Read-only Linux CPU contention sample. Run in the same container as training.
set -euo pipefail
python3 - "${1:-6}" <<'PY'
import os
import sys
import time
from pathlib import Path

interval = int(sys.argv[1])
if interval < 1:
    raise SystemExit("Expected a positive number of seconds")
root = Path("/sys/fs/cgroup")
if (root / "cgroup.controllers").is_file():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            scoped = root / line[3:].lstrip("/")
            if (scoped / "cpu.stat").is_file():
                root = scoped
            break

def sample():
    start = time.monotonic()
    counters = {}
    if (root / "cpu.stat").is_file():
        for line in (root / "cpu.stat").read_text().splitlines():
            name, value = line.split()
            counters[name] = int(value)
    processes = {}
    for p in Path("/proc").glob("[0-9]*/stat"):
        try:
            line = p.read_text()
            fields = line.rsplit(")", 1)[1].split()
            name = line[line.index("(")+1:line.rindex(")")]
            processes[p.parent.name, name, fields[19]] = int(fields[11]) + int(fields[12])
        except (OSError, ValueError, IndexError):
            continue
    return start, counters, processes

quota = "unavailable"
if (root / "cpu.max").is_file():
    limit, period = (root / "cpu.max").read_text().split()
    quota = "unlimited" if limit == "max" else f"{int(limit)/int(period):.2f}"
print(f"CPU affinity {len(os.sched_getaffinity(0))}, cgroup quota {quota} cores")
t0, a, before = sample()
time.sleep(interval)
t1, b, after = sample()
seconds = t1 - t0
if "usage_usec" in a:
    print(f"Mean cgroup CPU usage {(b['usage_usec']-a['usage_usec'])/(seconds*1e6):.2f} cores")
if "nr_throttled" in a:
    print(f"Throttled periods {b['nr_throttled']-a['nr_throttled']}/{b['nr_periods']-a['nr_periods']}")
print("Top visible processes (cores, PID, name)")
ticks = os.sysconf("SC_CLK_TCK")
for delta, key in sorted(((after[k]-before[k], k) for k in after.keys() & before.keys()), reverse=True)[:5]:
    print(f"{delta/(seconds*ticks):7.2f} {key[0]:>8} {key[1]}")
PY
