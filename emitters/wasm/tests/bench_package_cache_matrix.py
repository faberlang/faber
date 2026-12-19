#!/usr/bin/env python3
"""Repeatable reduced-text package build benchmark matrix across edit scenarios (#312 / #302 / #297).

Reuses fixture generation, streaming HIR provider counting, concurrent process-group
RSS/swap watchdog sampling, and Node runtime verification from `bench_package_hir_scale.py`.

Measures the reduced local provider carriage baseline (`package_omit_local_providers: true`)
across named profiles:
  - m8:  2:2:535  (8 local modules)
  - m12: 4:4:535  (12 local modules)
  - m36: 16:4:535 (36 local modules)
  - m80: 38:5:535 (80 local modules)
and optional real public package inputs (`--package <path>`).

Full local provider carriage (`full`/`baseline`) is strictly refused on `m36` and `m80`
(or any profile with >= 36 local modules).

For each profile/package, keeps the fixture and its `target/` directory across invocations
to separate:
  1. cold          (fresh target directory)
  2. unchanged     (no-op rerun preserving target)
  3. local_edit    (single local leaf module body edit, preserving target)
  4. external_edit (single external dependency module body edit, preserving target)
  5. clean         (forced clean rebuild after clearing target and restoring base sources)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as base  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_PROFILES = "m8,m12,m36,m80"
DEFAULT_SCENARIOS = ("cold", "unchanged", "local_edit", "external_edit", "clean")
VALID_SCENARIOS = set(DEFAULT_SCENARIOS)
DEFAULT_MAX_SWAP_DELTA_MIB = 4096.0


def _stats_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"values": [], "min": None, "median": None, "max": None, "count": 0}
    return {
        "values": values,
        "min": min(values),
        "median": base._median(values),
        "max": max(values),
        "count": len(values),
    }


def _directory_size_and_count(path: pathlib.Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    total_bytes = 0
    file_count = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fpath = pathlib.Path(root) / name
            try:
                total_bytes += fpath.stat().st_size
                file_count += 1
            except OSError:
                continue
    return total_bytes, file_count


def _clear_dir(path: pathlib.Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _git_head(cwd: pathlib.Path) -> str | None:
    r = subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode == 0:
        head = r.stdout.strip()
        if head:
            return head
    return None


def _collect_tool_identity(
    path_str: str,
    *,
    version_args: list[str] | None = None,
) -> dict[str, Any]:
    resolved = pathlib.Path(shutil.which(path_str) or path_str).resolve()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    version = None
    if version_args:
        r = subprocess.run(
            [str(resolved), *version_args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if r.returncode == 0:
            version = r.stdout.strip()
    revision = None
    match = re.search(r"-([0-9a-f]{7,40})$", resolved.name)
    if match:
        revision = match.group(1)
    return {
        "requested": path_str,
        "resolved_path": str(resolved),
        "file_size_bytes": resolved.stat().st_size,
        "binary_sha256": digest,
        "binary_sha256_short": digest[:12],
        "version": version,
        "revision": revision,
    }


def _parse_scenarios(spec: str) -> list[str]:
    scenarios = [s.strip() for s in spec.split(",") if s.strip()]
    if not scenarios:
        raise ValueError("at least one scenario is required")
    for s in scenarios:
        if s not in VALID_SCENARIOS:
            raise ValueError(
                f"unknown scenario {s!r}; expected one of {', '.join(DEFAULT_SCENARIOS)}"
            )
    return scenarios


def _parse_repeats_map(spec: str | None) -> dict[str, int]:
    result: dict[str, int] = {}
    if not spec:
        return result
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid repeats-map entry {item!r}; expected name=count")
        name, raw_count = item.split("=", 1)
        count = int(raw_count.strip())
        if count < 1:
            raise ValueError(f"repeat count for {name!r} must be >= 1")
        result[name.strip().lower()] = count
    return result


def _profile_key(profile: base.Profile) -> str:
    for name, candidate in base.NAMED_PROFILES.items():
        if candidate == profile:
            return name
    return profile.label


def compute_diamond_expected(
    fstats: base.FixtureStats,
    profile: base.Profile,
    *,
    local_delta: int = 0,
    external_delta: int = 0,
) -> tuple[int, dict[str, str]]:
    """Compute exact expected checksum and `@ answer` routes after leaf/extlib body edits."""
    last_branch = profile.fan_out - 1
    checksum_delta = (
        (4 + 4 * profile.fan_out) * local_delta
        + (2 + 2 * profile.fan_out) * external_delta
    )
    answers = dict(fstats.expected_answers)
    answers["dia:core_util"] = str(int(answers["dia:core_util"]) + local_delta)
    answers["dia:alt_util"] = str(
        int(answers["dia:alt_util"]) + local_delta + external_delta
    )
    branch_delta = 4 * local_delta + 2 * external_delta
    for key in ("dia:branch_0", "dia:branch_mid", f"dia:branch_{last_branch}"):
        answers[key] = str(int(answers[key]) + branch_delta)
    return fstats.expected_checksum + checksum_delta, answers


def apply_diamond_local_edit(
    leaf_path: pathlib.Path,
    orig_leaf: str,
    local_delta: int,
) -> tuple[str, dict[str, Any]]:
    """Edit the local leaf module body (`leaf_base`) without changing its signature."""
    new_const = 11 + local_delta
    if "return leaf_work(x) + 11" in orig_leaf:
        old_line = "return leaf_work(x) + 11"
        new_line = f"return leaf_work(x) + {new_const}"
    elif "return x + 11" in orig_leaf:
        old_line = "return x + 11"
        new_line = f"return x + {new_const}"
    else:
        raise ValueError(f"unexpected leaf.fab body in {leaf_path}")
    updated = orig_leaf.replace(old_line, new_line, 1)
    leaf_path.write_text(updated, encoding="utf-8")
    return updated, {
        "kind": "local_body_edit",
        "file": "src/core/leaf.fab",
        "old": old_line,
        "new": new_line,
        "local_delta": local_delta,
    }


def apply_diamond_external_edit(
    badge_path: pathlib.Path,
    orig_badge: str,
    external_delta: int,
) -> tuple[str, dict[str, Any]]:
    """Edit the external dependency module body (`badge.tag`) without changing its signature."""
    new_val = 7001 + external_delta
    old_line = "return 7001"
    new_line = f"return {new_val}"
    if old_line not in orig_badge:
        raise ValueError(f"unexpected badge.fab body in {badge_path}")
    updated = orig_badge.replace(old_line, new_line, 1)
    badge_path.write_text(updated, encoding="utf-8")
    return updated, {
        "kind": "external_body_edit",
        "file": "vendor/extlib/src/badge.fab",
        "old": old_line,
        "new": new_line,
        "external_delta": external_delta,
    }


def parse_phase_metrics(
    *,
    stderr: str = "",
    stdout: str = "",
    phase_json_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Parse optional phase timings/counters JSON, distinguishing absent vs present zero values.

    Accepted JSON shapes:
      - `{"timings_ms": {...}, "counters": {...}}`
      - `{"phases": {...}, "phase_counts": {...}}`
      - `{"kind": "phases", ...}` emitted as a single JSON line on stderr
    """
    payload: dict[str, Any] | None = None
    source: str | None = None

    if phase_json_path is not None and phase_json_path.exists():
        raw = phase_json_path.read_text(encoding="utf-8").strip()
        source = f"file:{phase_json_path.name}"
        if not raw:
            return {
                "present": True,
                "status": "invalid",
                "source": source,
                "error": "empty phase JSON file",
                "timings_ms": None,
                "counters": None,
                "raw": None,
            }
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {
                "present": True,
                "status": "invalid",
                "source": source,
                "error": f"invalid JSON: {exc}",
                "timings_ms": None,
                "counters": None,
                "raw": None,
            }
        if not isinstance(parsed, dict):
            return {
                "present": True,
                "status": "invalid",
                "source": source,
                "error": "phase JSON root must be an object",
                "timings_ms": None,
                "counters": None,
                "raw": None,
            }
        payload = parsed

    if payload is None:
        for stream_name, text in (("stderr", stderr), ("stdout", stdout)):
            for line in reversed(text.splitlines()):
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    parsed = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and (
                    parsed.get("kind") in ("phases", "phase_counts", "phase_metrics")
                    or "phase_counts" in parsed
                    or ("phases" in parsed and isinstance(parsed["phases"], dict))
                ):
                    payload = parsed
                    source = f"{stream_name}:json_line"
                    break
            if payload is not None:
                break

    if payload is None:
        return {
            "present": False,
            "status": "absent",
            "source": None,
            "timings_ms": None,
            "counters": None,
            "raw": None,
        }

    timings = payload.get("timings_ms")
    if timings is None:
        timings = payload.get("phases")
    counters = payload.get("counters")
    if counters is None:
        counters = payload.get("phase_counts")
    return {
        "present": True,
        "status": "present",
        "source": source,
        "timings_ms": dict(timings) if isinstance(timings, dict) else None,
        "counters": dict(counters) if isinstance(counters, dict) else None,
        "raw": payload,
    }


def _extract_package_entry_and_stdout(pkg_dir: pathlib.Path) -> tuple[pathlib.Path, str | None, str]:
    """Read `faber.toml` for entry path, locale, and optional `+++ text stdout` oracle."""
    manifest = (pkg_dir / "faber.toml").read_text(encoding="utf-8")
    source_rel = "src"
    entry_rel = "main.fab"
    locale = "en"
    section = ""
    for raw_line in manifest.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, val = [p.strip() for p in line.split("=", 1)]
        val = val.strip().strip('"').strip("'")
        if section == "paths" and key == "source":
            source_rel = val
        elif section == "paths" and key == "entry":
            entry_rel = val
        elif section == "locale" and key == "locale":
            locale = val
    entry_path = (pkg_dir / source_rel / entry_rel).resolve()
    expected_stdout: str | None = None
    if entry_path.exists():
        text = entry_path.read_text(encoding="utf-8")
        marker = "+++ text stdout"
        idx = text.find(marker)
        if idx >= 0:
            rest = text[idx + len(marker) :]
            if rest.startswith("\n"):
                rest = rest[1:]
            next_sec = rest.find("\n+++ ")
            if next_sec >= 0:
                rest = rest[:next_sec]
            expected_stdout = rest.strip()
    return entry_path, expected_stdout, locale


def _collect_package_fixture_stats(
    pkg_dir: pathlib.Path,
    entry_path: pathlib.Path,
    expected_stdout: str,
) -> base.FixtureStats:
    fab_files = sorted(pkg_dir.rglob("*.fab"))
    source_lines = 0
    local_import_stmts = 0
    extlib_import_stmts = 0
    distinct_edges: set[tuple[str, str]] = set()
    for path in fab_files:
        rel = path.relative_to(pkg_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        source_lines += len(text.splitlines())
        for m in re.finditer(r'(?:import\s+from|importa\s+ex)\s+"([^"]+)"', text):
            target = m.group(1)
            if target.startswith(".") or target.startswith("§"):
                local_import_stmts += 1
                distinct_edges.add((rel, target))
            elif not target.startswith("norma:"):
                extlib_import_stmts += 1
    return base.FixtureStats(
        source_lines=source_lines,
        local_modules=len(fab_files),
        distinct_local_edges=len(distinct_edges),
        local_import_stmts=local_import_stmts,
        extlib_import_stmts=extlib_import_stmts,
        expected_checksum=0,
        expected_answers={},
    )


def _find_package_local_edit_target(
    pkg_dir: pathlib.Path,
    entry_path: pathlib.Path,
) -> pathlib.Path:
    candidates = [
        p
        for p in sorted(pkg_dir.rglob("*.fab"))
        if p.resolve() != entry_path.resolve() and "target" not in p.relative_to(pkg_dir).parts
    ]
    if not candidates:
        return entry_path
    return candidates[0]


def _apply_package_local_edit(
    target_path: pathlib.Path,
    orig_text: str,
    locale: str,
    repeat: int,
    pkg_dir: pathlib.Path,
) -> dict[str, Any]:
    """Append a private, non-signature helper function to a local module (preserves behavior)."""
    if locale == "la":
        snippet = f"\n\nfunctio _bench_local_edit_{repeat}() → numerus {{\n    redde {100 + repeat}\n}}\n"
    else:
        snippet = f"\n\nfn _bench_local_edit_{repeat}() → int {{\n    return {100 + repeat}\n}}\n"
    target_path.write_text(orig_text + snippet, encoding="utf-8")
    return {
        "kind": "local_body_edit_private_fn",
        "file": target_path.relative_to(pkg_dir).as_posix(),
        "repeat": repeat,
    }


def _summarize_runs(runs: list[dict[str, Any]], scenarios: list[str]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        sruns = [r for r in runs if r["scenario"] == scenario and not r.get("skipped")]
        if not sruns:
            summary[scenario] = {
                "skipped": True,
                "count": 0,
                "all_ok": None,
                "all_runtime_verified": None,
                "elapsed_s": _stats_summary([]),
                "concurrent_peak_rss_bytes": _stats_summary([]),
                "swap_delta_mib": _stats_summary([]),
                "wasm_sha256_values": [],
                "wasm_sha256_consistent": None,
            }
            continue
        ok_runs = [r for r in sruns if r["metrics"]["returncode"] == 0 and r["metrics"]["aborted_reason"] is None]
        use_runs = ok_runs if ok_runs else sruns
        hashes = [r["wasm_sha256"] for r in ok_runs if r["wasm_sha256"] is not None]
        summary[scenario] = {
            "skipped": False,
            "count": len(sruns),
            "ok_count": len(ok_runs),
            "all_ok": len(ok_runs) == len(sruns),
            "all_runtime_verified": all(bool(r.get("runtime_verified")) for r in sruns),
            "elapsed_s": _stats_summary([r["metrics"]["elapsed_s"] for r in use_runs]),
            "concurrent_peak_rss_bytes": _stats_summary([float(r["metrics"]["concurrent_peak_rss_bytes"]) for r in use_runs]),
            "swap_delta_mib": _stats_summary([r["metrics"]["swap_delta_mib"] for r in use_runs]),
            "swap_peak_delta_mib": _stats_summary([r["metrics"]["swap_peak_delta_mib"] for r in use_runs]),
            "target_bytes_after": _stats_summary([float(r["target_bytes_after"]) for r in use_runs]),
            "wasm_sha256_values": hashes,
            "wasm_sha256_consistent": (len(set(hashes)) == 1) if hashes else None,
        }
    return summary


def _compute_invariants(runs: list[dict[str, Any]], *, is_synthetic: bool) -> dict[str, Any]:
    by_repeat: dict[int, dict[str, dict[str, Any]]] = {}
    for run in runs:
        by_repeat.setdefault(run["repeat"], {})[run["scenario"]] = run
    unchanged_eq: list[bool] = []
    clean_eq: list[bool] = []
    local_changed: list[bool] = []
    external_changed: list[bool] = []
    for rep_runs in by_repeat.values():
        cold_sha = rep_runs.get("cold", {}).get("wasm_sha256")
        unch_sha = rep_runs.get("unchanged", {}).get("wasm_sha256")
        loc_sha = rep_runs.get("local_edit", {}).get("wasm_sha256")
        ext_sha = rep_runs.get("external_edit", {}).get("wasm_sha256")
        clean_sha = rep_runs.get("clean", {}).get("wasm_sha256")
        if cold_sha and unch_sha:
            unchanged_eq.append(cold_sha == unch_sha)
        if cold_sha and clean_sha:
            clean_eq.append(cold_sha == clean_sha)
        if is_synthetic and unch_sha and loc_sha:
            local_changed.append(unch_sha != loc_sha)
        if is_synthetic and loc_sha and ext_sha:
            external_changed.append(loc_sha != ext_sha)
    return {
        "unchanged_matches_cold_wasm": all(unchanged_eq) if unchanged_eq else None,
        "clean_matches_cold_wasm": all(clean_eq) if clean_eq else None,
        "local_edit_changed_wasm": all(local_changed) if local_changed else None,
        "external_edit_changed_wasm": all(external_changed) if external_changed else None,
    }


def _run_scenario_build(
    *,
    faber_path: str,
    env: dict[str, str],
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    target_dir: pathlib.Path,
    out_dir: pathlib.Path,
    repeat: int,
    scenario: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    phase_json_env: str | None,
    phase_json_file: str | None,
) -> tuple[base.RunMetrics, dict[str, Any], int, int, int, int]:
    run_env = dict(env)
    tmp_phase_path: pathlib.Path | None = None
    tmp_phase_dir: tempfile.TemporaryDirectory[str] | None = None
    if phase_json_env:
        tmp_phase_dir = tempfile.TemporaryDirectory(prefix="faber-phase-")
        tmp_phase_path = pathlib.Path(tmp_phase_dir.name) / f"{scenario}-r{repeat}.json"
        run_env[phase_json_env] = str(tmp_phase_path)

    target_bytes_before, target_files_before = _directory_size_and_count(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [faber_path, "build", "--target", "wasm"]
    if vendor_home is not None:
        cmd.extend(["--library-home", str(vendor_home)])
    cmd.extend(["-o", str(out_dir), str(consumer_dir)])

    try:
        res = base._run_with_pgid_sampling(
            cmd,
            run_env,
            repeat=repeat,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            timeout_s=timeout_s,
            out_dir=out_dir,
            max_swap_delta_mib=max_swap_delta_mib,
            capture_stdio=True,
        )
        assert isinstance(res, tuple)
        metrics, stdout, stderr = res

        check_phase_path = tmp_phase_path
        if (check_phase_path is None or not check_phase_path.exists()) and phase_json_file:
            candidate = target_dir / phase_json_file
            if candidate.exists():
                check_phase_path = candidate

        phase_metrics = parse_phase_metrics(
            stderr=stderr,
            stdout=stdout,
            phase_json_path=check_phase_path,
        )
    finally:
        if tmp_phase_dir is not None:
            tmp_phase_dir.cleanup()

    target_bytes_after, target_files_after = _directory_size_and_count(target_dir)
    return (
        metrics,
        phase_metrics,
        target_bytes_before,
        target_files_before,
        target_bytes_after,
        target_files_after,
    )


def _format_runtime_summary(rt: dict[str, dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for host_name, payload in rt.items():
        out[host_name] = {
            "stdout_lines": payload["lines"],
            "answers": payload["answers"],
            "missing_route_outcome": payload["missingRouteOutcome"],
        }
    return out


def run_synthetic_profile(
    *,
    profile: base.Profile,
    mode: str,
    canonical_mode: str,
    scenarios: list[str],
    repeats: int,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    skip_capture: bool,
    phase_json_env: str | None,
    phase_json_file: str | None,
) -> dict[str, Any]:
    key = _profile_key(profile)
    print(
        f"\n[PROFILE] {key} ({profile.label}, fan_out={profile.fan_out}, "
        f"cross_links={profile.cross_links}, body_lines={profile.body_lines}, mode={mode}, repeats={repeats})",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix=f"faber-matrix-{key}-") as tmp:
        root = pathlib.Path(tmp)
        vendor_home, consumer_dir, fstats = base.build_diamond_fixture(root, profile)
        target_dir = consumer_dir / "target"
        out_dir = target_dir / "wasm"
        leaf_path = consumer_dir / "src" / "core" / "leaf.fab"
        badge_path = vendor_home / "extlib" / "src" / "badge.fab"
        orig_leaf = leaf_path.read_text(encoding="utf-8")
        orig_badge = badge_path.read_text(encoding="utf-8")

        print(
            f"  fixture: modules={fstats.local_modules} distinct_edges={fstats.distinct_local_edges} "
            f"import_stmts={fstats.local_import_stmts} extlib_stmts={fstats.extlib_import_stmts} "
            f"source_lines={fstats.source_lines} checksum={fstats.expected_checksum}",
            flush=True,
        )

        entry: dict[str, Any] = {
            "kind": "synthetic",
            "key": key,
            "profile": {"label": profile.label, **asdict(profile)},
            "mode": mode,
            "canonical_mode": canonical_mode,
            "fixture": asdict(fstats),
            "transport": None,
            "capture_metrics": None,
            "transport_error": None,
            "repeat_order": [],
            "runs": [],
            "summary": {},
            "invariants": {},
        }

        if not skip_capture:
            try:
                tstats, cap_metrics = base.capture_transport_with_metrics(
                    faber_path,
                    plugin_path,
                    vendor_home,
                    consumer_dir,
                    mode=canonical_mode,
                    timeout_s=timeout_s,
                    max_rss_bytes=max_rss_bytes,
                    sample_ms=sample_ms,
                    max_swap_delta_mib=max_swap_delta_mib,
                )
                entry["transport"] = asdict(tstats)
                entry["capture_metrics"] = asdict(cap_metrics)
                print(
                    f"  [capture] docs={tstats.document_count} total={tstats.total_document_bytes:,}B "
                    f"pkg_json={tstats.package_json_bytes:,}B largest={tstats.largest_document_name}({tstats.largest_document_bytes:,}B) "
                    f"providers={tstats.direct_embedded_providers}/{tstats.total_embedded_providers}(failed={tstats.failed_embedded_providers}) "
                    f"elapsed={cap_metrics.elapsed_s:.2f}s peak={base._fmt_gib(cap_metrics.concurrent_peak_rss_bytes)} "
                    f"swap={cap_metrics.swap_delta_mib:+.1f}M",
                    flush=True,
                )
            except Exception as exc:
                entry["transport_error"] = str(exc)
                print(f"  [capture] failed: {exc}", flush=True)
                if any(k in str(exc) for k in ("concurrent_rss_cap_exceeded", "swap_delta_cap_exceeded", "timeout_exceeded")):
                    entry["summary"] = _summarize_runs([], scenarios)
                    return entry

        home_dir = root / f"home-{canonical_mode}"
        env = base._setup_emitter_home(home_dir, plugin_path, mode=canonical_mode)

        for rep in range(1, repeats + 1):
            entry["repeat_order"].append({"repeat": rep, "sequence": list(scenarios)})
            local_delta = 0
            external_delta = 0
            leaf_path.write_text(orig_leaf, encoding="utf-8")
            badge_path.write_text(orig_badge, encoding="utf-8")

            for scenario in scenarios:
                edit_info: dict[str, Any] | None = None
                if scenario == "cold":
                    _clear_dir(target_dir)
                    leaf_path.write_text(orig_leaf, encoding="utf-8")
                    badge_path.write_text(orig_badge, encoding="utf-8")
                    local_delta = 0
                    external_delta = 0
                elif scenario == "unchanged":
                    pass
                elif scenario == "local_edit":
                    local_delta = rep
                    _, edit_info = apply_diamond_local_edit(leaf_path, orig_leaf, local_delta)
                elif scenario == "external_edit":
                    external_delta = rep
                    _, edit_info = apply_diamond_external_edit(badge_path, orig_badge, external_delta)
                elif scenario == "clean":
                    _clear_dir(target_dir)
                    leaf_path.write_text(orig_leaf, encoding="utf-8")
                    badge_path.write_text(orig_badge, encoding="utf-8")
                    local_delta = 0
                    external_delta = 0

                (
                    metrics,
                    phase_metrics,
                    tb_before,
                    tf_before,
                    tb_after,
                    tf_after,
                ) = _run_scenario_build(
                    faber_path=faber_path,
                    env=env,
                    vendor_home=vendor_home,
                    consumer_dir=consumer_dir,
                    target_dir=target_dir,
                    out_dir=out_dir,
                    repeat=rep,
                    scenario=scenario,
                    sample_ms=sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=max_swap_delta_mib,
                    timeout_s=timeout_s,
                    phase_json_env=phase_json_env,
                    phase_json_file=phase_json_file,
                )

                runtime_verified = False
                runtime_summary = None
                expected_checksum, expected_answers = compute_diamond_expected(
                    fstats,
                    profile,
                    local_delta=local_delta,
                    external_delta=external_delta,
                )
                if metrics.returncode == 0 and metrics.aborted_reason is None:
                    found = sorted(out_dir.glob("*.wasm"))
                    if found:
                        rt = base.verify_wasm_runtime(
                            node_path,
                            found[0],
                            expected_checksum,
                            expected_answers,
                            missing_route="dia:nonexistent",
                        )
                        runtime_verified = True
                        runtime_summary = _format_runtime_summary(rt)

                run_record = {
                    "repeat": rep,
                    "scenario": scenario,
                    "skipped": False,
                    "edit": edit_info,
                    "metrics": asdict(metrics),
                    "wasm_bytes": metrics.wasm_bytes,
                    "wasm_sha256": metrics.wasm_sha256,
                    "target_bytes_before": tb_before,
                    "target_files_before": tf_before,
                    "target_bytes_after": tb_after,
                    "target_files_after": tf_after,
                    "phase_metrics": phase_metrics,
                    "expected_checksum": expected_checksum,
                    "runtime_verified": runtime_verified,
                    "runtime": runtime_summary,
                }
                entry["runs"].append(run_record)
                print(
                    f"  [r{rep}/{scenario:13s}] rc={metrics.returncode} elapsed={metrics.elapsed_s:.2f}s "
                    f"peak={base._fmt_gib(metrics.concurrent_peak_rss_bytes)} "
                    f"(p={base._fmt_gib(metrics.concurrent_peak_parent_rss_bytes)}+c={base._fmt_gib(metrics.concurrent_peak_child_rss_bytes)}) "
                    f"swap={metrics.swap_delta_mib:+.1f}M target={tb_after:,}B "
                    f"wasm={metrics.wasm_bytes}({(metrics.wasm_sha256 or '')[:12]}) "
                    f"rt={'ok' if runtime_verified else 'fail'} phase={phase_metrics['status']}",
                    flush=True,
                )
                if metrics.aborted_reason:
                    print(f"  [r{rep}/{scenario}] aborted: {metrics.aborted_reason}", flush=True)
                    break

        entry["summary"] = _summarize_runs(entry["runs"], scenarios)
        entry["invariants"] = _compute_invariants(entry["runs"], is_synthetic=True)
        return entry


def run_real_package(
    *,
    package_src: pathlib.Path,
    package_library_home: pathlib.Path | None,
    expected_stdout_override: str | None,
    mode: str,
    canonical_mode: str,
    scenarios: list[str],
    repeats: int,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    skip_capture: bool,
    phase_json_env: str | None,
    phase_json_file: str | None,
) -> dict[str, Any]:
    pkg_resolved = package_src.resolve()
    key = pkg_resolved.name
    print(f"\n[PACKAGE] {key} ({pkg_resolved}, mode={mode}, repeats={repeats})", flush=True)

    with tempfile.TemporaryDirectory(prefix=f"faber-matrix-pkg-{key}-") as tmp:
        root = pathlib.Path(tmp).resolve()
        consumer_dir = root / key
        shutil.copytree(pkg_resolved, consumer_dir, ignore=shutil.ignore_patterns("target"))
        vendor_home: pathlib.Path | None = None
        if package_library_home is not None:
            vendor_home = root / "vendor"
            shutil.copytree(package_library_home.resolve(), vendor_home)

        entry_path, manifest_stdout, locale = _extract_package_entry_and_stdout(consumer_dir)
        expected_stdout = expected_stdout_override if expected_stdout_override is not None else manifest_stdout
        if expected_stdout is None:
            ref_cmd = [faber_path, "run"]
            if vendor_home is not None:
                ref_cmd.extend(["--library-home", str(vendor_home)])
            ref_cmd.append(str(consumer_dir))
            ref = subprocess.run(ref_cmd, capture_output=True, text=True, encoding="utf-8", check=True)
            expected_stdout = ref.stdout.strip()

        fstats = _collect_package_fixture_stats(consumer_dir, entry_path, expected_stdout)
        local_edit_path = _find_package_local_edit_target(consumer_dir, entry_path)
        orig_local_text = local_edit_path.read_text(encoding="utf-8")

        ext_edit_path: pathlib.Path | None = None
        orig_ext_text: str | None = None
        if vendor_home is not None:
            ext_candidates = sorted(vendor_home.rglob("*.fab"))
            if ext_candidates:
                ext_edit_path = ext_candidates[0]
                orig_ext_text = ext_edit_path.read_text(encoding="utf-8")

        target_dir = consumer_dir / "target"
        out_dir = target_dir / "wasm"

        entry: dict[str, Any] = {
            "kind": "package",
            "key": key,
            "package": {
                "source_path": str(pkg_resolved),
                "entry": entry_path.relative_to(consumer_dir).as_posix(),
                "locale": locale,
                "expected_stdout": expected_stdout,
                "has_external_dependency": ext_edit_path is not None,
            },
            "mode": mode,
            "canonical_mode": canonical_mode,
            "fixture": asdict(fstats),
            "transport": None,
            "capture_metrics": None,
            "transport_error": None,
            "repeat_order": [],
            "runs": [],
            "summary": {},
            "invariants": {},
        }

        if not skip_capture:
            try:
                tstats, cap_metrics = base.capture_transport_with_metrics(
                    faber_path,
                    plugin_path,
                    vendor_home,
                    consumer_dir,
                    mode=canonical_mode,
                    timeout_s=timeout_s,
                    max_rss_bytes=max_rss_bytes,
                    sample_ms=sample_ms,
                    max_swap_delta_mib=max_swap_delta_mib,
                )
                entry["transport"] = asdict(tstats)
                entry["capture_metrics"] = asdict(cap_metrics)
                print(
                    f"  [capture] docs={tstats.document_count} total={tstats.total_document_bytes:,}B "
                    f"pkg_json={tstats.package_json_bytes:,}B largest={tstats.largest_document_name}({tstats.largest_document_bytes:,}B) "
                    f"providers={tstats.direct_embedded_providers}/{tstats.total_embedded_providers}(failed={tstats.failed_embedded_providers}) "
                    f"elapsed={cap_metrics.elapsed_s:.2f}s peak={base._fmt_gib(cap_metrics.concurrent_peak_rss_bytes)} "
                    f"swap={cap_metrics.swap_delta_mib:+.1f}M",
                    flush=True,
                )
            except Exception as exc:
                entry["transport_error"] = str(exc)
                print(f"  [capture] failed: {exc}", flush=True)
                if any(k in str(exc) for k in ("concurrent_rss_cap_exceeded", "swap_delta_cap_exceeded", "timeout_exceeded")):
                    entry["summary"] = _summarize_runs([], scenarios)
                    return entry

        home_dir = root / f"home-{canonical_mode}"
        env = base._setup_emitter_home(home_dir, plugin_path, mode=canonical_mode)

        for rep in range(1, repeats + 1):
            entry["repeat_order"].append({"repeat": rep, "sequence": list(scenarios)})
            local_edit_path.write_text(orig_local_text, encoding="utf-8")
            if ext_edit_path is not None and orig_ext_text is not None:
                ext_edit_path.write_text(orig_ext_text, encoding="utf-8")

            for scenario in scenarios:
                edit_info: dict[str, Any] | None = None
                if scenario == "cold":
                    _clear_dir(target_dir)
                    local_edit_path.write_text(orig_local_text, encoding="utf-8")
                    if ext_edit_path is not None and orig_ext_text is not None:
                        ext_edit_path.write_text(orig_ext_text, encoding="utf-8")
                elif scenario == "unchanged":
                    pass
                elif scenario == "local_edit":
                    edit_info = _apply_package_local_edit(
                        local_edit_path, orig_local_text, locale, rep, consumer_dir
                    )
                elif scenario == "external_edit":
                    if ext_edit_path is None or orig_ext_text is None:
                        entry["runs"].append(
                            {
                                "repeat": rep,
                                "scenario": scenario,
                                "skipped": True,
                                "reason": "no_external_dependency",
                                "edit": None,
                                "metrics": None,
                                "wasm_bytes": None,
                                "wasm_sha256": None,
                                "target_bytes_before": None,
                                "target_files_before": None,
                                "target_bytes_after": None,
                                "target_files_after": None,
                                "phase_metrics": parse_phase_metrics(),
                                "runtime_verified": None,
                                "runtime": None,
                            }
                        )
                        print(f"  [r{rep}/{scenario:13s}] skipped (no_external_dependency)", flush=True)
                        continue
                    edit_info = _apply_package_local_edit(
                        ext_edit_path, orig_ext_text, locale, rep, vendor_home
                    )
                    edit_info["kind"] = "external_body_edit_private_fn"
                elif scenario == "clean":
                    _clear_dir(target_dir)
                    local_edit_path.write_text(orig_local_text, encoding="utf-8")
                    if ext_edit_path is not None and orig_ext_text is not None:
                        ext_edit_path.write_text(orig_ext_text, encoding="utf-8")

                (
                    metrics,
                    phase_metrics,
                    tb_before,
                    tf_before,
                    tb_after,
                    tf_after,
                ) = _run_scenario_build(
                    faber_path=faber_path,
                    env=env,
                    vendor_home=vendor_home,
                    consumer_dir=consumer_dir,
                    target_dir=target_dir,
                    out_dir=out_dir,
                    repeat=rep,
                    scenario=scenario,
                    sample_ms=sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=max_swap_delta_mib,
                    timeout_s=timeout_s,
                    phase_json_env=phase_json_env,
                    phase_json_file=phase_json_file,
                )

                runtime_verified = False
                runtime_summary = None
                if metrics.returncode == 0 and metrics.aborted_reason is None:
                    found = sorted(out_dir.glob("*.wasm"))
                    if found:
                        rt = base.verify_wasm_runtime(
                            node_path,
                            found[0],
                            expected_stdout,
                            {},
                            missing_route="bench:nonexistent",
                        )
                        runtime_verified = True
                        runtime_summary = _format_runtime_summary(rt)

                run_record = {
                    "repeat": rep,
                    "scenario": scenario,
                    "skipped": False,
                    "edit": edit_info,
                    "metrics": asdict(metrics),
                    "wasm_bytes": metrics.wasm_bytes,
                    "wasm_sha256": metrics.wasm_sha256,
                    "target_bytes_before": tb_before,
                    "target_files_before": tf_before,
                    "target_bytes_after": tb_after,
                    "target_files_after": tf_after,
                    "phase_metrics": phase_metrics,
                    "runtime_verified": runtime_verified,
                    "runtime": runtime_summary,
                }
                entry["runs"].append(run_record)
                print(
                    f"  [r{rep}/{scenario:13s}] rc={metrics.returncode} elapsed={metrics.elapsed_s:.2f}s "
                    f"peak={base._fmt_gib(metrics.concurrent_peak_rss_bytes)} "
                    f"(p={base._fmt_gib(metrics.concurrent_peak_parent_rss_bytes)}+c={base._fmt_gib(metrics.concurrent_peak_child_rss_bytes)}) "
                    f"swap={metrics.swap_delta_mib:+.1f}M target={tb_after:,}B "
                    f"wasm={metrics.wasm_bytes}({(metrics.wasm_sha256 or '')[:12]}) "
                    f"rt={'ok' if runtime_verified else 'fail'} phase={phase_metrics['status']}",
                    flush=True,
                )
                if metrics.aborted_reason:
                    print(f"  [r{rep}/{scenario}] aborted: {metrics.aborted_reason}", flush=True)
                    break

        entry["summary"] = _summarize_runs(entry["runs"], scenarios)
        entry["invariants"] = _compute_invariants(entry["runs"], is_synthetic=False)
        return entry


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "| Target | Mods | HIR bytes | Scenario | n | Elapsed med/min/max (s) | Peak PGID RSS med (GiB) | Swap Δ max (MiB) | Wasm SHA-256 | RT |",
        "| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for entry in report["profiles"]:
        key = entry["key"]
        mods = entry["fixture"]["local_modules"]
        hir_bytes = f"{entry['transport']['total_document_bytes']:,}" if entry.get("transport") else "—"
        for scenario, sdata in entry.get("summary", {}).items():
            if sdata.get("skipped"):
                lines.append(f"| `{key}` | {mods} | {hir_bytes} | {scenario} | 0 | skipped | — | — | — | — |")
                continue
            es = sdata["elapsed_s"]
            if es["count"] == 0:
                lines.append(f"| `{key}` | {mods} | {hir_bytes} | {scenario} | 0 | fail | — | — | — | fail |")
                continue
            rs = sdata["concurrent_peak_rss_bytes"]
            sw = sdata["swap_delta_mib"]
            hashes = sdata["wasm_sha256_values"]
            h_txt = f"`{hashes[0][:12]}`" if hashes else "—"
            rt_txt = "ok" if sdata["all_runtime_verified"] else "fail"
            lines.append(
                f"| `{key}` | {mods} | {hir_bytes} | {scenario} | {es['count']} | "
                f"{es['median']:.2f} / {es['min']:.2f} / {es['max']:.2f} | "
                f"{rs['median'] / base.GIB:.2f} | {sw['max']:+.1f} | {h_txt} | {rt_txt} |"
            )
    return "\n".join(lines)


def validate_report_schema(report: dict[str, Any]) -> None:
    """Assert required fields exist in the machine-readable JSON report."""
    for key in ("schema_version", "compiler", "plugin", "node", "harness", "profiles"):
        if key not in report:
            raise AssertionError(f"report missing required key: {key}")
    if report["schema_version"] != SCHEMA_VERSION:
        raise AssertionError(f"unexpected schema_version: {report['schema_version']}")
    for tool_key in ("compiler", "plugin"):
        tool = report[tool_key]
        for field in ("resolved_path", "binary_sha256", "version", "revision"):
            if field not in tool:
                raise AssertionError(f"report.{tool_key} missing field: {field}")
    for entry in report["profiles"]:
        for field in ("kind", "key", "mode", "fixture", "transport", "capture_metrics", "repeat_order", "runs", "summary", "invariants"):
            if field not in entry:
                raise AssertionError(f"profile entry missing field: {field}")
        for run in entry["runs"]:
            for field in ("repeat", "scenario", "skipped", "phase_metrics", "wasm_sha256", "runtime_verified"):
                if field not in run:
                    raise AssertionError(f"run record missing field: {field}")
            pm = run["phase_metrics"]
            for field in ("present", "status", "source", "timings_ms", "counters"):
                if field not in pm:
                    raise AssertionError(f"phase_metrics missing field: {field}")
            if pm["status"] not in ("absent", "present", "invalid"):
                raise AssertionError(f"unexpected phase_metrics.status: {pm['status']!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faber", default=os.environ.get("FABER", "faber"))
    ap.add_argument(
        "--plugin",
        default=os.environ.get("FABER_EMIT_WASM_BIN", os.environ.get("WASM_PLUGIN", "faber-emit-wasm")),
    )
    ap.add_argument("--node", default=os.environ.get("NODE", "node"))
    ap.add_argument("--profiles", default=DEFAULT_PROFILES, help="Comma-separated named profiles (m8,m12,m36,m80) or f:c:b; pass empty string to run only --package")
    ap.add_argument("--package", action="append", default=[], type=pathlib.Path, help="Real public package directory to benchmark (repeatable)")
    ap.add_argument("--package-library-home", type=pathlib.Path, default=None)
    ap.add_argument("--package-expected-stdout", default=None)
    ap.add_argument("--mode", default="reduced", help="reduced (default) or full (refused on m36/m80)")
    ap.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--repeats-map", default=None, help="Optional per-profile repeat overrides, e.g. m8=2,m12=2,m36=1,m80=1")
    ap.add_argument("--sample-ms", type=int, default=15)
    ap.add_argument("--max-rss-gib", type=float, default=16.0)
    ap.add_argument("--max-swap-delta-mib", type=float, default=DEFAULT_MAX_SWAP_DELTA_MIB)
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--skip-capture", action="store_true")
    ap.add_argument("--phase-json-env", default=None, help="Optional env var name to pass a temp phase-JSON output path to faber")
    ap.add_argument("--phase-json-file", default=None, help="Optional path relative to <pkg>/target/ holding phase-counts JSON")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    ap.add_argument("--markdown-out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    profiles = base._parse_profiles(args.profiles) if args.profiles.strip() else []
    canonical_mode = base.validate_profile_modes(profiles, [args.mode])[0]
    mode_label = "reduced" if canonical_mode == "candidate" else "full"
    scenarios = _parse_scenarios(args.scenarios)
    repeats_map = _parse_repeats_map(args.repeats_map)
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    faber_path = shutil.which(args.faber) or args.faber
    plugin_path = pathlib.Path(shutil.which(args.plugin) or args.plugin).resolve()
    node_path = shutil.which(args.node) or args.node
    max_rss_bytes = int(args.max_rss_gib * base.GIB)

    compiler_info = _collect_tool_identity(faber_path, version_args=["--version"])
    plugin_info = _collect_tool_identity(str(plugin_path))
    caps = json.loads(
        subprocess.run(
            [str(plugin_path), "capabilities"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
    )
    plugin_info["capabilities"] = caps
    node_info = _collect_tool_identity(node_path, version_args=["--version"])

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "compiler": compiler_info,
        "plugin": plugin_info,
        "node": node_info,
        "harness": {
            "script": pathlib.Path(__file__).name,
            "git_head": _git_head(HERE),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "mode": mode_label,
            "scenarios": scenarios,
            "sample_ms": args.sample_ms,
            "max_rss_gib": args.max_rss_gib,
            "max_swap_delta_mib": args.max_swap_delta_mib,
            "timeout_s": args.timeout_s,
            "skip_capture": args.skip_capture,
            "phase_json_env": args.phase_json_env,
            "phase_json_file": args.phase_json_file,
        },
        "profiles": [],
    }

    print(
        f"[INFO] compiler={compiler_info['version']} ({compiler_info['binary_sha256_short']}) "
        f"plugin_hir_schema={caps.get('schema_versions', {}).get('hir')} "
        f"omit_local={caps.get('package_omit_local_providers')} "
        f"node={node_info['version']}",
        flush=True,
    )
    print(
        f"[INFO] mode={mode_label} profiles={[_profile_key(p) for p in profiles]} "
        f"packages={[str(p) for p in args.package]} scenarios={scenarios} "
        f"watchdog(rss={args.max_rss_gib:.1f}GiB, swap_delta={args.max_swap_delta_mib:.0f}MiB, timeout={args.timeout_s:.0f}s)",
        flush=True,
    )

    for profile in profiles:
        key = _profile_key(profile)
        reps = repeats_map.get(key.lower(), repeats_map.get(profile.label.lower(), args.repeats))
        entry = run_synthetic_profile(
            profile=profile,
            mode=mode_label,
            canonical_mode=canonical_mode,
            scenarios=scenarios,
            repeats=reps,
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            skip_capture=args.skip_capture,
            phase_json_env=args.phase_json_env,
            phase_json_file=args.phase_json_file,
        )
        report["profiles"].append(entry)

    for pkg_path in args.package:
        reps = repeats_map.get(pkg_path.resolve().name.lower(), args.repeats)
        entry = run_real_package(
            package_src=pkg_path,
            package_library_home=args.package_library_home,
            expected_stdout_override=args.package_expected_stdout,
            mode=mode_label,
            canonical_mode=canonical_mode,
            scenarios=scenarios,
            repeats=reps,
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            skip_capture=args.skip_capture,
            phase_json_env=args.phase_json_env,
            phase_json_file=args.phase_json_file,
        )
        report["profiles"].append(entry)

    validate_report_schema(report)
    md = render_markdown(report)
    print("\n" + md + "\n", flush=True)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
