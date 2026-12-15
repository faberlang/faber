#!/usr/bin/env python3
"""Build workspace test targets once, then run their harnesses concurrently."""

import concurrent.futures
import fnmatch
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path


def default_workers(cpu_count: int | None, environ: Mapping[str, str]) -> int:
    override = environ.get("FABER_TEST_WORKERS")
    if override is not None:
        try:
            workers = int(override)
        except ValueError:
            raise SystemExit(
                f"FABER_TEST_WORKERS must be a positive integer, got {override!r}"
            )
        if workers <= 0:
            raise SystemExit(
                f"FABER_TEST_WORKERS must be a positive integer, got {override!r}"
            )
        return workers
    return max(1, min(cpu_count or 4, 16))


def default_timeout(environ: Mapping[str, str]) -> int:
    override = environ.get("FABER_TEST_TIMEOUT_SECONDS")
    if override is None:
        # Clear the heaviest workspace executables on a box that is concurrently
        # building: a loaded gate on 2026-10-19 killed five green executables at
        # 240s while the same work passed quiet, the executor-level form of the
        # ruling that a 0.2s deadline is far too tight under load.
        return 600
    try:
        timeout = int(override)
    except ValueError:
        raise SystemExit(
            f"FABER_TEST_TIMEOUT_SECONDS must be a positive integer, got {override!r}"
        )
    if timeout <= 0:
        raise SystemExit(
            f"FABER_TEST_TIMEOUT_SECONDS must be a positive integer, got {override!r}"
        )
    return timeout


# The direct-run worker count follows the machine, capped to avoid
# oversubscribing memory-bound executables; FABER_TEST_WORKERS overrides it.
WORKERS = default_workers(os.cpu_count(), os.environ)
TEST_TIMEOUT_SECONDS = default_timeout(os.environ)


def cargo_metadata():
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        check=False,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    workspace_ids = set(data["workspace_members"])
    return {
        package["id"]: package
        for package in data["packages"]
        if package["id"] in workspace_ids
    }


def cargo_build_artifacts(packages, output_dir, selected_crates):
    build_log = output_dir / "cargo-no-run.jsonl"
    command = ["cargo", "test"]
    if selected_crates:
        for name in selected_crates:
            command += ["-p", name]
    else:
        command.append("--workspace")
    command += [
        "--lib",
        "--bins",
        "--tests",
        "--no-run",
        "--message-format=json",
    ]
    started = time.monotonic()
    with build_log.open("wb") as stream:
        result = subprocess.run(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - started

    artifacts = []
    binaries = {package_id: {} for package_id in packages}
    seen_tests = set()
    for line in build_log.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if event.get("reason") != "compiler-artifact":
            continue
        package_id = event.get("package_id")
        if package_id not in packages:
            continue
        executable = event.get("executable")
        if not executable:
            continue
        target = event.get("target", {})
        profile = event.get("profile", {})
        if profile.get("test"):
            if executable not in seen_tests:
                seen_tests.add(executable)
                artifacts.append(
                    {
                        "package_id": package_id,
                        "package": packages[package_id],
                        "target": target.get("name", "test"),
                        "executable": executable,
                    }
                )
        elif "bin" in target.get("kind", []):
            binaries[package_id][target.get("name", "")] = executable

    artifacts.sort(
        key=lambda item: (
            item["package"]["name"],
            item["target"],
            item["executable"],
        )
    )
    return result.returncode, elapsed, artifacts, binaries, build_log


def terminate_process_group(proc):
    """SIGKILL the artifact's process group so spawned descendants cannot leak."""
    if os.name != "posix":
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_artifact(index, artifact, output_dir, test_args, binaries, workspace_root):
    package = artifact["package"]
    package_root = Path(package["manifest_path"]).parent
    log = output_dir / f"test-artifact-{index:04d}.log"
    env = os.environ.copy()
    (workspace_root / "target" / "tmp").mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "CARGO_MANIFEST_DIR": str(package_root),
            "CARGO_PKG_NAME": package["name"],
            "CARGO_PKG_VERSION": package["version"],
            "CARGO_TARGET_TMPDIR": str(workspace_root / "target" / "tmp"),
        }
    )
    for field, variable in (
        ("authors", "CARGO_PKG_AUTHORS"),
        ("description", "CARGO_PKG_DESCRIPTION"),
        ("homepage", "CARGO_PKG_HOMEPAGE"),
        ("repository", "CARGO_PKG_REPOSITORY"),
        ("license", "CARGO_PKG_LICENSE"),
        ("license_file", "CARGO_PKG_LICENSE_FILE"),
    ):
        value = package.get(field)
        if value:
            if isinstance(value, list):
                value = ":".join(value)
            env[variable] = value
    for name, executable in binaries[artifact["package_id"]].items():
        env[f"CARGO_BIN_EXE_{name}"] = executable

    started = time.monotonic()
    return_code = 1
    reason = "ok"
    try:
        with log.open("wb") as stream:
            proc = subprocess.Popen(
                [artifact["executable"], *test_args],
                cwd=package_root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=TEST_TIMEOUT_SECONDS)
            finally:
                if proc.poll() is None:
                    terminate_process_group(proc)
                    proc.wait()
        return_code = proc.returncode
        if return_code < 0:
            reason = f"signal {-return_code}"
        elif return_code != 0:
            reason = f"exit {return_code}"
    except subprocess.TimeoutExpired:
        return_code = 124
        reason = f"timeout after {TEST_TIMEOUT_SECONDS}s"
    finished = time.monotonic()
    return {
        "package": package["name"],
        "target": artifact["target"],
        "executable": Path(artifact["executable"]).resolve(),
        "log": log,
        "return_code": return_code,
        "reason": reason,
        "started": started,
        "finished": finished,
    }


def parse_argv(argv: Sequence[str]):
    """Split output/list mode, repeatable crate specs, and forwarded test args."""
    list_crates = len(argv) > 1 and argv[1] == "--list-crates"
    if list_crates:
        output_dir = None
        rest = argv[2:]
    else:
        if len(argv) < 2:
            raise SystemExit(
                "usage: run-test-artifacts.py OUTPUT_DIR [--crate SPEC ...] [TEST_ARGS ...]"
            )
        output_dir = Path(argv[1])
        rest = argv[2:]

    crate_specs: list[str] = []
    test_args: list[str] = []
    index = 0
    while index < len(rest):
        if rest[index] == "--crate":
            if index + 1 >= len(rest) or not rest[index + 1]:
                raise SystemExit("run-test-artifacts.py: --crate requires a value")
            crate_specs.append(rest[index + 1])
            index += 2
        else:
            test_args.append(rest[index])
            index += 1
    if list_crates and test_args:
        raise SystemExit("run-test-artifacts.py: test args are invalid with --list-crates")
    return output_dir, crate_specs, test_args, list_crates


def match_crate_spec(member_names: set[str], spec: str) -> set[str]:
    """Resolve one positive (non-exclusion) crate spec."""
    matches: set[str] = set()
    for candidate in (spec, f"radix-{spec}"):
        if candidate in member_names:
            matches.add(candidate)
    if any(ch in spec for ch in "*?["):
        for name in member_names:
            if fnmatch.fnmatchcase(name, spec) or fnmatch.fnmatchcase(
                name, f"radix-{spec}"
            ):
                matches.add(name)
    return matches


def resolve_crates(member_names: set[str], specs: list[str]) -> list[str]:
    """Resolve inclusions and exclusions against workspace member names.

    A spec matches by exact name, by the radix- prefixed name (hir-rust →
    radix-hir-rust), or — when it carries a glob character — by fnmatch
    against both the bare and radix-prefixed pattern. Exclusions begin with
    `!` and are applied after all inclusions. Exclusion-only selections start
    with the complete workspace. Every spec must match at least one crate.
    """
    if not specs:
        return sorted(member_names)
    inclusions = [spec for spec in specs if not spec.startswith("!")]
    exclusions = [spec[1:] for spec in specs if spec.startswith("!")]
    if any(not spec for spec in exclusions):
        raise SystemExit("run-test-artifacts.py: --crate exclusion requires a SPEC after !")

    selected = set(member_names) if exclusions and not inclusions else set()
    unmatched: list[str] = []
    excluded: set[str] = set()
    for spec in inclusions:
        matches = match_crate_spec(member_names, spec)
        if matches:
            selected |= matches
        else:
            unmatched.append(spec)
    for spec in exclusions:
        matches = match_crate_spec(member_names, spec)
        if matches:
            excluded |= matches
        else:
            unmatched.append("!" + spec)
    if unmatched:
        listing = "\n  ".join(sorted(member_names))
        raise SystemExit(
            "run-test-artifacts.py: --crate spec matched no workspace crate: "
            + ", ".join(unmatched)
            + "\nworkspace members:\n  "
            + listing
        )
    resolved = sorted(selected - excluded)
    if specs and not resolved:
        raise SystemExit("run-test-artifacts.py: --crate selection resolves to no workspace crates")
    return resolved


def git_rev() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout.strip()
    return "unknown"


def main():
    output_dir, crate_specs, test_args, list_crates = parse_argv(sys.argv)
    workspace_root = Path.cwd()

    packages = cargo_metadata()
    member_names = sorted(package["name"] for package in packages.values())
    selected_crates = resolve_crates(set(member_names), crate_specs)
    if list_crates:
        print("\n".join(selected_crates))
        return

    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    scope = "workspace"
    if crate_specs:
        scope = "subset"
        selected_set = set(selected_crates)
        packages = {
            package_id: package
            for package_id, package in packages.items()
            if package["name"] in selected_set
        }
        print(
            f"scope=subset ({len(selected_crates)} crates): "
            f"{', '.join(selected_crates)}",
            flush=True,
        )
    members = selected_crates if crate_specs else member_names
    (output_dir / "members.txt").write_text("\n".join(members) + "\n")

    rev = git_rev()
    run_id = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    # Per-run records live under target/stage4b/ by default; the fixture
    # suite and other embedded runners redirect them via this env var so
    # synthetic runs never pollute the workspace's real timing history.
    stage4b_dir = Path(
        os.environ.get("FABER_STAGE4B_RECORD_DIR")
        or (workspace_root / "target" / "stage4b")
    )
    stage4b_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = stage4b_dir / "results.jsonl"

    build_rc, build_elapsed, artifacts, binaries, build_log = cargo_build_artifacts(
        packages, output_dir, selected_crates
    )
    print(
        f"built {len(artifacts)} test executables; running with {WORKERS} workers",
        flush=True,
    )
    if crate_specs and not artifacts:
        print(
            f"note: the selected crates produced no test executables "
            f"({', '.join(members)})",
            flush=True,
        )

    results = []
    run_started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [
            pool.submit(
                run_artifact,
                index,
                artifact,
                output_dir,
                test_args,
                binaries,
                workspace_root,
            )
            for index, artifact in enumerate(artifacts)
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            seconds = result["finished"] - result["started"]
            # One flushed line per finished executable: a run killed at its
            # wall budget still leaves the per-executable timing trail here.
            print(
                f"completed test executables {len(results)}/{len(artifacts)}"
                f" · {result['package']}::{result['target']}"
                f" rc={result['return_code']} {seconds:.2f}s {result['reason']}",
                flush=True,
            )
            record = {
                "type": "exe",
                "ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                "run_id": run_id,
                "rev": rev,
                "scope": scope,
                "package": result["package"],
                "target": result["target"],
                "executable": str(result["executable"]),
                "log": str(result["log"].resolve()),
                "seconds": round(seconds, 2),
                "status": "passed" if result["return_code"] == 0 else "failed",
                "return_code": result["return_code"],
                "reason": result["reason"],
                "workers": WORKERS,
            }
            with results_jsonl.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
                stream.flush()
    run_elapsed = time.monotonic() - run_started
    results.sort(key=lambda item: (item["package"], item["target"], str(item["log"])))

    by_package = {name: [] for name in members}
    for result in results:
        by_package[result["package"]].append(result)
    package_summary = {}
    for package_id, package in packages.items():
        name = package["name"]
        package_results = by_package[name]
        log_path = output_dir / f"{name}.log"
        with log_path.open("wb") as output:
            for result in package_results:
                output.write(result["log"].read_bytes())
                output.write(b"\n")
        if package_results:
            elapsed = round(
                max(result["finished"] for result in package_results)
                - min(result["started"] for result in package_results)
            )
        else:
            elapsed = 0
        package_rc = int(
            build_rc != 0
            or any(result["return_code"] != 0 for result in package_results)
        )
        # An executable that exits nonzero without ever printing a libtest
        # summary was killed or aborted (timeout, signal, crash). Its failures
        # are invisible to the log counts, and a sibling executable's
        # env-gated failures must not mask it.
        failures = []
        unclassified = 0
        for result in package_results:
            if result["return_code"] == 0:
                continue
            has_summary = "test result:" in result["log"].read_text(errors="replace")
            if not has_summary:
                unclassified += 1
            failures.append(
                "\t".join(
                    (
                        result["target"],
                        result["reason"],
                        "yes" if has_summary else "no",
                        str(result["log"]),
                    )
                )
            )
        (output_dir / f"{name}.failures").write_text(
            "".join(f"{line}\n" for line in failures)
        )
        (output_dir / f"{name}.status").write_text(
            f"{package_rc} {elapsed} {unclassified}\n"
        )
        package_summary[name] = {
            "seconds": elapsed,
            "rc": package_rc,
            "executables": len(package_results),
            "unclassified": unclassified,
        }

    build_text = build_log.read_text(errors="replace")
    lock_waits = sum(
        1 for line in build_text.splitlines() if "Blocking waiting for file lock" in line
    )
    (output_dir / "metrics.txt").write_text(
        f"cargo_no_run_seconds={build_elapsed:.2f}\n"
        f"direct_run_seconds={run_elapsed:.2f}\n"
        f"test_executables={len(artifacts)}\n"
        f"workers={WORKERS}\n"
        f"cargo_lock_waits={lock_waits}\n"
        f"scope={scope}\n"
    )

    # Per-run tracking under target/stage4b/: results.jsonl appends one line
    # per executable (plus this run record) so timing survives killed runs;
    # last.json is the latest snapshot for ranking and before/after notes.
    run_record = {
        "type": "run",
        "ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "run_id": run_id,
        "rev": rev,
        "scope": scope,
        "specs": crate_specs or None,
        "build_seconds": round(build_elapsed, 2),
        "run_seconds": round(run_elapsed, 2),
        "workers": WORKERS,
        "test_executables": len(artifacts),
        "packages": package_summary,
    }
    with results_jsonl.open("a") as stream:
        stream.write(json.dumps(run_record) + "\n")
    (stage4b_dir / "last.json").write_text(json.dumps(run_record, indent=2) + "\n")


if __name__ == "__main__":
    main()
