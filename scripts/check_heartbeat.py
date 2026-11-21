#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Standalone watchdog for `python alpha_bot_engine.py paper daemon`. The daemon
writes its heartbeat file (see --heartbeat-path, default control/heartbeat.txt)
on every poll tick, whether or not that tick actually ran a trading cycle --
a crash inside the daemon's own cycle is already caught and emailed by the
daemon itself (see alerts/notifier.py's notify_crash), but a crash that takes
the *whole process* down (an uncaught error outside the try/except, the host
losing power, someone closing the terminal) can't alert from inside a process
that no longer exists. This script is meant to run on its own OS-level
schedule (Windows Task Scheduler / cron), independent of the daemon, so it
can still detect and email about that case.

Usage:
    python scripts/check_heartbeat.py
    python scripts/check_heartbeat.py --heartbeat-path control/heartbeat.txt --max-age-minutes 20

Schedule this to run every --max-age-minutes or so (a Task Scheduler trigger
"repeat every 15 minutes indefinitely" works well against the default 20-minute
threshold). See README.md for the full unattended-operation setup.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path


def check(heartbeat_path: Path, max_age_minutes: int) -> tuple[bool, str]:
    """Returns (healthy, message). Pure/testable -- no I/O beyond reading the one file."""
    if not heartbeat_path.exists():
        return False, f"Heartbeat file {heartbeat_path} does not exist -- has the daemon ever been started?"

    last_seen_str = heartbeat_path.read_text().strip()
    try:
        last_seen = datetime.fromisoformat(last_seen_str)
    except ValueError:
        return False, f"Heartbeat file {heartbeat_path} contains unparseable content: {last_seen_str!r}"

    age = datetime.now() - last_seen
    if age > timedelta(minutes=max_age_minutes):
        return False, f"Heartbeat last updated at {last_seen_str}, {age} ago (threshold: {max_age_minutes} minutes)"
    return True, f"Heartbeat OK, last updated at {last_seen_str} ({age} ago)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heartbeat-path", default="control/heartbeat.txt")
    parser.add_argument("--max-age-minutes", type=int, default=20)
    args = parser.parse_args(argv)

    healthy, message = check(Path(args.heartbeat_path), args.max_age_minutes)
    print(message)
    if not healthy:
        from alerts.notifier import build_notifier_from_env

        notifier = build_notifier_from_env()
        if notifier is not None:
            notifier.notify_heartbeat_missed(last_seen=message, threshold_minutes=args.max_age_minutes)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
