#!/usr/bin/env python3
"""Rolling driver for large-scale parallel subagent work.

See ../SKILL.md. The driver owns the queue: it starts the next unit as soon as a
slot frees, never in batch waves, and it keeps the queue on disk so a restart
resumes instead of repeating.

    roll.py --queue briefs/ --concurrency 8 --deadline 16:31 \
            --launch '<harness> --prompt-file {brief} --cwd {cwd} > {log} 2>&1'

Placeholders in --launch: {brief} {unit} {log} {cwd} {slot}.

Exit status: 0 when every unit finished or was skipped, 3 when units failed,
4 when the deadline left units pending, 5 when the driver was interrupted by
SIGTERM or SIGINT (state stays on disk for the next start to resume).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATUSES = ("pending", "running", "done", "failed", "skipped")
REQUIRED = ("brief", "unit", "log", "cwd")
TERMINATE_WAIT = 10  # seconds between SIGTERM and SIGKILL for units the clock stopped


def now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime | None = None) -> str:
    return (moment or now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def clock() -> str:
    return now().strftime("%H:%M:%S")


class Driver:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.queue_dir = Path(args.queue).resolve()
        self.state_path = Path(args.state).resolve()
        self.log_path = Path(args.log).resolve()
        self.lane_root = Path(args.lane_root).resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.state = self.load_state()
        self.children: dict[str, subprocess.Popen] = {}
        self.closed = False

    # -- queue and state ---------------------------------------------------

    def briefs(self) -> list[Path]:
        if not self.queue_dir.is_dir():
            raise SystemExit(f"queue is not a directory: {self.queue_dir}")
        found = sorted(p for p in self.queue_dir.glob("*.md") if p.is_file())
        if not found:
            raise SystemExit(f"queue has no *.md briefs: {self.queue_dir}")
        return found

    def load_state(self) -> dict:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if "units" not in state:
                raise SystemExit(f"state has no units: {self.state_path}")
            return state
        return {"created": stamp(), "units": {}}

    def save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def log(self, unit: str, message: str) -> None:
        line = f"{clock()} {unit:<28} {message}\n"
        with self.log_path.open("a") as handle:
            handle.write(line)
        print(line, end="", flush=True)

    def seed(self, briefs: list[Path], *, commit: bool = True) -> None:
        """Add briefs not yet known, and requeue units a dead driver left running.

        With ``commit`` false the seeding happens in memory only: no state is
        written and no requeue is logged, so a dry run cannot disturb a driver
        that still owns the lanes.
        """
        known = self.state["units"]
        for index, path in enumerate(briefs):
            unit = path.stem
            if unit not in known:
                known[unit] = {
                    "brief": str(path),
                    "order": index,
                    "status": "pending",
                    "attempts": 0,
                    "slot": None,
                    "started": None,
                    "ended": None,
                    "exit": None,
                    "log": str(self.lane_root / unit / "unit.log"),
                }
        for unit, record in known.items():
            if record["status"] == "running":
                record["status"] = "pending"
                record["slot"] = None
                if commit:
                    self.log(unit, f"requeued from a dead driver (attempt {record['attempts']})")
        missing = [u for u, r in known.items() if not Path(r["brief"]).is_file()]
        if missing:
            raise SystemExit("brief gone from the queue: " + ", ".join(sorted(missing)))
        if commit:
            self.save_state()

    def pending(self) -> list[str]:
        units = [u for u, r in self.state["units"].items() if r["status"] == "pending"]
        return sorted(units, key=lambda u: (self.state["units"][u]["order"], u))

    # -- launching ---------------------------------------------------------

    def render(self, template: str, unit: str, brief: Path, slot: int, log: Path) -> str:
        return template.format(
            brief=shlex.quote(str(brief)),
            unit=shlex.quote(unit),
            log=shlex.quote(str(log)),
            cwd=shlex.quote(str(self.lane_root / unit)),
            slot=slot,
        )

    def free_slot(self) -> int | None:
        used = {r["slot"] for r in self.state["units"].values() if r["status"] == "running"}
        for slot in range(1, self.args.concurrency + 1):
            if slot not in used:
                return slot
        return None

    def launch(self, unit: str, slot: int) -> None:
        record = self.state["units"][unit]
        brief = Path(record["brief"])
        lane = self.lane_root / unit
        lane.mkdir(parents=True, exist_ok=True)
        log = Path(record["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        command = self.render(self.args.launch, unit, brief, slot, log)
        record["attempts"] += 1
        record["status"] = "running"
        record["slot"] = slot
        record["started"] = stamp()
        record["ended"] = None
        record["exit"] = None
        self.save_state()
        child = subprocess.Popen(
            ["/bin/sh", "-c", command],
            cwd=str(lane),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.children[unit] = child
        record["pid"] = child.pid
        self.log(unit, f"start slot={slot} attempt={record['attempts']} pid={child.pid}")

    def reap(self) -> int:
        """Close finished units; return how many slots freed."""
        freed = 0
        for unit, child in list(self.children.items()):
            code = child.poll()
            if code is None:
                continue
            del self.children[unit]
            record = self.state["units"][unit]
            record["exit"] = code
            record["ended"] = stamp()
            if code == 0:
                record["status"] = "done"
            elif record["attempts"] < self.args.max_attempts:
                record["status"] = "pending"
                record["slot"] = None
            else:
                record["status"] = "failed"
            record["slot"] = None
            freed += 1
            self.log(unit, f"exit={code} status={record['status']} ({clock()})")
            self.save_state()
        return freed

    # -- clocks ------------------------------------------------------------

    def deadline(self) -> datetime:
        hour, minute = (int(part) for part in self.args.deadline.split(":"))
        today = now().replace(hour=hour, minute=minute, second=0, microsecond=0)
        if today <= now():
            today += timedelta(days=1)
        return today

    def check_launch_template(self) -> None:
        try:
            self.render(self.args.launch, "unit", Path("brief.md"), 1, Path("log"))
        except KeyError as error:
            raise SystemExit(f"--launch uses an unknown placeholder: {error}") from None
        if not any("{" + name + "}" in self.args.launch for name in REQUIRED):
            expected = "/".join("{" + name + "}" for name in REQUIRED)
            raise SystemExit(f"--launch has no {expected} placeholder")

    # -- loop --------------------------------------------------------------

    def run(self) -> int:
        if not shutil.which("sh"):
            raise SystemExit("no /bin/sh to launch with")
        self.check_launch_template()
        if self.args.dry_run:
            self.seed(self.briefs(), commit=False)
            return self.plan()
        self.seed(self.briefs())
        cutoff = self.deadline()
        grace_at = cutoff + timedelta(seconds=self.args.grace)
        self.log("driver", f"queue={len(self.state['units'])} cap={self.args.concurrency} "
                           f"deadline={cutoff.strftime('%H:%M')}Z resume={self.state_path}")
        stopping = False
        while True:
            self.reap()
            runnable = self.pending()
            slot = self.free_slot() if runnable else None
            if not stopping and now() >= cutoff:
                stopping = True
                self.log("driver", f"deadline reached, {len(runnable)} units stay pending, "
                                   f"reaping {len(self.children)} running for {self.args.grace}s")
            if not stopping and runnable and slot is not None:
                self.launch(runnable[0], slot)
                if self.args.slot_delay:
                    time.sleep(self.args.slot_delay)
                continue
            if not runnable and not self.children:
                break
            if stopping and not self.children:
                self.log("driver", f"deadline reached, {len(runnable)} units stay pending")
                break
            if stopping and now() >= grace_at:
                self.log("driver", f"grace expired with {len(self.children)} units running")
                self.abandon()
                break
            time.sleep(self.args.interval)
        return self.finish()

    def plan(self) -> int:
        units = self.pending()
        for index, unit in enumerate(units):
            record = self.state["units"][unit]
            slot = index % self.args.concurrency + 1
            command = self.render(
                self.args.launch, unit, Path(record["brief"]), slot, Path(record["log"])
            )
            self.log(unit, f"would start slot={slot} attempt={record['attempts'] + 1}: {command}")
        self.log("driver", f"dry run, {len(units)} units in queue, nothing started")
        return 0

    def finish(self) -> int:
        counts = {status: 0 for status in STATUSES}
        for record in self.state["units"].values():
            counts[record["status"]] += 1
        self.log("driver", "drained " + " ".join(f"{k}={v}" for k, v in counts.items() if v))
        self.save_state()
        if counts["pending"] or counts["running"]:
            return 4
        if counts["failed"]:
            return 3
        return 0

    def abandon(self) -> None:
        """Terminate the units the deadline left running, and record them.

        A driver that exits with lanes still going leaves them detached: their
        records stay ``running``, and the next start requeues and relaunches
        them, so the work happens twice. Stop the process groups first, then
        record what happened to each one.
        """
        for unit, child in list(self.children.items()):
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                code = child.wait(timeout=TERMINATE_WAIT)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass
                code = child.wait()
            record = self.state["units"][unit]
            record["exit"] = code
            record["ended"] = stamp()
            record["slot"] = None
            if record["attempts"] < self.args.max_attempts:
                record["status"] = "pending"
            else:
                record["status"] = "failed"
            self.log(unit, f"stopped by the driver at the stop time exit={code} "
                            f"status={record['status']}")
            self.save_state()
        self.children.clear()

    def stop(self, _signum: int, _frame: object) -> None:
        if self.closed:
            return
        self.closed = True
        self.log("driver", "interrupted; leaving state on disk for resume")
        for unit, child in self.children.items():
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass
            self.log(unit, "terminated by driver interrupt")
        sys.exit(5)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queue", required=True, help="directory of *.md briefs, one per unit")
    parser.add_argument("--state", default="state.json", help="queue state, resumed across restarts")
    parser.add_argument("--log", default="roll.log", help="one line per transition")
    parser.add_argument("--launch", required=True, help="command template, see module docstring")
    parser.add_argument("--lane-root", default="lanes", help="per-unit working directory, {cwd}")
    parser.add_argument("--concurrency", type=int, default=4, help="slots to keep busy")
    parser.add_argument("--deadline", required=True, help="hard stop, HH:MM UTC")
    parser.add_argument("--grace", type=int, default=600, help="seconds to wait past the deadline")
    parser.add_argument("--interval", type=float, default=5.0, help="poll seconds")
    parser.add_argument("--slot-delay", type=float, default=0.0,
                        help="seconds between launches; slot creation is serial")
    parser.add_argument("--max-attempts", type=int, default=1, help="launches per unit")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, start nothing")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    return args


def main(argv: list[str]) -> int:
    driver = Driver(parse_args(argv))
    signal.signal(signal.SIGINT, driver.stop)
    signal.signal(signal.SIGTERM, driver.stop)
    return driver.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
