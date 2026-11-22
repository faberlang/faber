#!/usr/bin/env python3
"""Focused checks for the rolling driver: dry-run purity and the stop clock.

    python3 skills/parallel/scripts/roll-test.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal as signals
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("roll.py")
SPEC = importlib.util.spec_from_file_location("parallel_roll", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
roll = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = roll
SPEC.loader.exec_module(roll)


def queue(root: Path, count: int) -> Path:
    briefs = root / "briefs"
    briefs.mkdir()
    for index in range(1, count + 1):
        (briefs / f"{index:02d}-unit{index}.md").write_text(f"# unit {index}\n")
    return briefs


def driver(root: Path, briefs: Path, launch: str, *extra: str,
           concurrency: int = 2, grace: int = 1) -> object:
    args = roll.parse_args([
        "--queue", str(briefs),
        "--state", str(root / "state.json"),
        "--log", str(root / "roll.log"),
        "--lane-root", str(root / "lanes"),
        "--concurrency", str(concurrency),
        "--deadline", "23:59",
        "--grace", str(grace),
        "--interval", "0.05",
        "--launch", launch,
        *extra,
    ])
    return roll.Driver(args)


def state_of(root: Path) -> dict:
    return json.loads((root / "state.json").read_text())


def dry_run_leaves_state_alone() -> None:
    """A dry run against a live driver's state writes nothing and requeues nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        briefs = queue(root, 2)
        record = {
            "brief": str(briefs / "01-unit1.md"),
            "order": 0,
            "status": "running",
            "attempts": 1,
            "slot": 1,
            "started": "2026-01-01T00:00:00Z",
            "ended": None,
            "exit": None,
            "log": str(root / "lanes" / "01-unit1" / "unit.log"),
            "pid": 4242,
        }
        (root / "state.json").write_text(
            json.dumps({"created": "2026-01-01T00:00:00Z", "units": {"01-unit1": record}},
                       indent=2, sort_keys=True) + "\n"
        )
        before = (root / "state.json").read_text()

        status = driver(root, briefs, "true # {brief}", "--dry-run").run()

        assert status == 0, status
        assert (root / "state.json").read_text() == before, "dry run rewrote state.json"
        log = (root / "roll.log").read_text()
        assert "requeued from a dead driver" not in log, log
        assert log.count("would start") == 2, log
        assert state_of(root)["units"]["01-unit1"]["status"] == "running"


def deadline_reaps_then_stops_the_lanes() -> None:
    """At the stop time the driver keeps reaping, then terminates what is left."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        briefs = queue(root, 3)
        runner = driver(root, briefs, "sleep 30 # {brief}", grace=1)
        cutoff = roll.now() + timedelta(seconds=1)
        with mock.patch.object(roll.Driver, "deadline", return_value=cutoff):
            status = runner.run()

        assert status == 4, f"expected units left pending, got {status}"
        units = state_of(root)["units"]
        assert not [u for u, r in units.items() if r["status"] == "running"], units
        stopped = [u for u, r in units.items() if r["status"] == "failed"]
        assert len(stopped) == 2, units
        for unit in stopped:
            assert units[unit]["exit"] == -15, units[unit]
        assert len([u for u, r in units.items() if r["status"] == "pending"]) == 1, units
        log = (root / "roll.log").read_text()
        assert "grace expired with 2 units running" in log, log
        assert log.count("stopped by the driver at the stop time exit=-15") == 2, log

        for unit in stopped:
            pid = units[unit].get("pid")
            assert pid is not None
            try:
                os.killpg(pid, signals.SIGTERM)
            except ProcessLookupError:
                pass
            else:
                assert False, f"lane {unit} is still running as process group {pid}"


def deadline_lets_a_lane_finish_inside_the_grace() -> None:
    """Past the stop time, a lane that is close to done is reaped, not orphaned."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        briefs = queue(root, 1)
        runner = driver(root, briefs, "sleep 2 # {brief}", concurrency=1, grace=10)
        cutoff = roll.now() + timedelta(seconds=1)
        with mock.patch.object(roll.Driver, "deadline", return_value=cutoff):
            status = runner.run()

        assert status == 0, f"expected a clean drain, got {status}"
        unit = state_of(root)["units"]["01-unit1"]
        assert unit["status"] == "done", unit
        assert unit["exit"] == 0, unit
        log = (root / "roll.log").read_text()
        assert "grace expired" not in log, log


def main() -> int:
    checks = (
        dry_run_leaves_state_alone,
        deadline_reaps_then_stops_the_lanes,
        deadline_lets_a_lane_finish_inside_the_grace,
    )
    for check in checks:
        check()
        print(f"ok {check.__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
