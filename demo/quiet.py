"""Is this Mac quiet enough to time a load test? (task B1, protocol step 3)

Reads only: pmset (power source, Low Power Mode, thermal warnings), the 1-minute load
average, `ps` (processes above 10% CPU, and whether an app server, Claude Code, Codex,
node or a browser is running). Process names only, never arguments beyond a match.
The runner refuses to start on battery or with a load average above 2 unless told the
machine is not quiet; every later check is recorded, never a reason to stop (the load
average then counts the run's own worker threads).
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import datetime

MAX_LOAD = 2.0
BUSY_CPU = 10.0
# label -> pattern over a process's command line (lower case)
WATCH = {"app_server": r"-m app\.server|app/server", "claude_code": r"(^|/)claude( |$)",
         "codex": r"(^|/)codex( |$)|codex app", "node": r"(^|/)node( |$)",
         "browser": r"google chrome|chromium|firefox|safari|microsoft edge|brave browser|"
                    r"(^|/)arc( |$)"}


def _run(*cmd: str) -> str | None:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None


def _power() -> dict:
    batt, settings, therm = _run("pmset", "-g", "batt"), _run("pmset", "-g"), \
        _run("pmset", "-g", "therm")
    source = None
    if batt:
        m = re.search(r"drawing from '([^']+)'", batt)
        source = m.group(1) if m else None
    low = None
    if settings:
        m = re.search(r"lowpowermode\s+(\d)", settings)
        low = bool(int(m.group(1))) if m else None
    lines = [s.strip() for s in (therm or "").splitlines() if s.strip()]
    warning = None if therm is None else not all("no " in s.lower() and "recorded" in s.lower()
                                                 for s in lines if s.lower().startswith("note"))
    return {"power_source": source, "on_battery": None if source is None else
            "battery" in source.lower(), "low_power_mode": low,
            "thermal_warning": warning, "thermal_lines": lines}


def _processes(own: int) -> dict:
    out = _run("ps", "-Ao", "pid=,pcpu=,command=")
    if out is None:
        return {"busy": None, "running": {k: None for k in WATCH}}
    busy, running = [], {k: [] for k in WATCH}
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, cpu, command = int(parts[0]), float(parts[1]), parts[2]
        if pid == own:
            continue
        name = os.path.basename(command.split(" ")[0])
        if cpu > BUSY_CPU:
            busy.append({"pid": pid, "cpu_percent": cpu, "name": name})
        low = command.lower()
        for label, pattern in WATCH.items():
            if re.search(pattern, low) and name not in running[label]:
                running[label].append(name)
    return {"busy": sorted(busy, key=lambda p: -p["cpu_percent"]),
            "running": {k: v for k, v in running.items()}}


def quiet_check(when: str) -> dict:
    """One check; `ok_to_start` is the start rule (mains power, load average <= 2)."""
    power, procs = _power(), _processes(os.getpid())
    load1 = os.getloadavg()[0]
    reasons = []
    if power["on_battery"]:
        reasons.append("on battery")
    if load1 > MAX_LOAD:
        reasons.append(f"1-minute load average {load1:.2f} > {MAX_LOAD:g}")
    return {"when": when, "time": datetime.now().isoformat(timespec="seconds"),
            "monotonic": time.monotonic(), **power, "load_average_1m": load1,
            "busy_processes": procs["busy"], "running": procs["running"],
            "ok_to_start": not reasons, "not_ok_because": reasons}
