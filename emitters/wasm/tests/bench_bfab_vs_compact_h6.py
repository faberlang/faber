#!/usr/bin/env python3
"""Controlled end-to-end decision benchmark: BFAB v1 vs compact package text (#355 / #297).

Compares one matched release `faber` binary and one matched in-tree
`faber-emit-wasm` binary under identical carriage (`package_omit_local_providers: true`),
identical HIR schema (`168`), identical streaming staging, and identical `#290`
reader strategy across:

  - compact: default `package_compact_hir` single-line S-expression transport (#317)
  - bfab_v1: opt-in `FABER_EXPERIMENTAL_BFAB=1` BFAB v1 binary container (#354)

Measures:
  1. Transport disk bytes (`package.json`, `.fab` vs `.bfab` docs, largest/entry doc)
  2. Interleaved cold-build end-to-end wall time, parent/child/concurrent PGID
     peak RSS, swap delta, `FABER_PHASE_COUNTS_PATH` counters, `.wasm` SHA-256
     parity, and Node `host.mjs` runtime parity on every timed trial
  3. Interleaved writer-only (Rust analysis + encode + staging) vs reader/emitter-only
     (standalone `faber-emit-wasm emit <captured_dir>`) time and peak RSS breakdown
  4. Warm/edit/invalidation scenarios where implemented (`compact` with
     default-on IR cache), while explicitly recording unavailable modes (BFAB
     persistent cache gated on H7 #356; per-module incremental transport in
     progress under F1 #338)
  5. Transparent evidence-backed SHIP / REVISE / STOP verdict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
REPO_ROOT = WASM_DIR.parent.parent
RUNTIME_DIR = WASM_DIR / "runtime"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as base  # noqa: E402

SCHEMA_VERSION = 1
EXPERIMENTAL_BFAB_ENV = "FABER_EXPERIMENTAL_BFAB"
PHASE_COUNTS_ENV = "FABER_PHASE_COUNTS_PATH"
NO_IR_CACHE_FLAG = "--no-ir-cache"
_VALUE_FLAGS = frozenset({"--target", "--library-home", "--out-dir", "-o"})
WALL_WIN_RATIO = 0.95
RSS_WIN_RATIO = 0.95
WALL_MAX_REGRESSION_FOR_RSS_WIN = 1.05
SIZE_WIN_RATIO = 0.50
# O4 re-entry concurrent-RSS gate (docs/design/bfab-production-decision-o4.md §1):
# BFAB v1 must hold concurrent PGID peak RSS at or below compact text on scale targets.
RSS_REENTRY_RATIO = 1.00

REAL_PACKAGE_EXPECTED_STDOUT: dict[str, str] = {
    "corpus/product/const-list-membership-across-modules": "true\nfalse\ntrue\nfalse\n",
}


@dataclass(frozen=True)
class TransportMode:
    name: str
    label: str
    experimental_bfab: bool


MODES: tuple[TransportMode, ...] = (
    TransportMode("compact", "compact text (#317)", False),
    TransportMode("bfab_v1", "BFAB v1 (#354)", True),
)
MODE_BY_NAME: dict[str, TransportMode] = {m.name: m for m in MODES}


def interleaved_schedule(modes: list[TransportMode], repeats: int) -> list[tuple[int, TransportMode]]:
    """Return a round-robin rotated sequence of `(repeat_index, mode)` pairs."""
    if repeats <= 0:
        raise ValueError("repeats must be >= 1")
    if not modes:
        raise ValueError("at least one mode is required")
    schedule: list[tuple[int, TransportMode]] = []
    n = len(modes)
    for rep in range(repeats):
        offset = rep % n
        for idx in range(n):
            schedule.append((rep, modes[(idx + offset) % n]))
    return schedule


def validate_capabilities(raw_caps: dict[str, Any]) -> None:
    """Ensure the matched plugin supports reduced carriage, compact text, and BFAB v1."""
    if raw_caps.get("package_omit_local_providers") is not True:
        raise RuntimeError(f"plugin must advertise package_omit_local_providers: true; got {raw_caps}")
    if raw_caps.get("package_compact_hir") is not True:
        raise RuntimeError(f"plugin must advertise package_compact_hir: true; got {raw_caps}")
    bfab_versions = raw_caps.get("package_bfab_versions")
    if not isinstance(bfab_versions, list) or 1 not in bfab_versions:
        raise RuntimeError(f"plugin must advertise package_bfab_versions containing 1; got {raw_caps}")
    schema_versions = raw_caps.get("schema_versions") or {}
    if "hir" not in schema_versions:
        raise RuntimeError(f"plugin must advertise schema_versions.hir; got {raw_caps}")


def setup_plugin_home(
    home_dir: pathlib.Path,
    plugin_abs: pathlib.Path,
    caps: dict[str, Any],
    *,
    mode: str = "exec",
    capture_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Install a minimal `/bin/sh` shim inside `home_dir/.faber/emitters/faber-emit-wasm`."""
    emit_dir = home_dir / ".faber" / "emitters"
    emit_dir.mkdir(parents=True, exist_ok=True)
    caps_path = home_dir / "caps.json"
    caps_path.write_text(json.dumps(caps, indent=2) + "\n", encoding="utf-8")
    shim = emit_dir / "faber-emit-wasm"
    if mode == "exec":
        body = f'  exec "{plugin_abs}" "$@"\n'
    elif mode == "writer_only":
        body = '  printf "\\0asm\\1\\0\\0\\0"\n'
    elif mode == "capture":
        if capture_dir is None:
            raise ValueError("capture_dir is required when mode='capture'")
        body = f'  cp -R "$2" "{capture_dir}"\n  printf "\\0asm\\1\\0\\0\\0"\n'
    else:
        raise ValueError(f"unknown shim mode: {mode!r}")
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_path}"\nelse\n{body}fi\n',
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    return shim


def build_cold_faber_command(
    faber_path: str,
    subcommand: str,
    consumer_dir: pathlib.Path,
    *,
    vendor_home: pathlib.Path | None = None,
    out_path: pathlib.Path | None = None,
    out_dir: pathlib.Path | None = None,
    disable_ir_cache: bool = True,
) -> list[str]:
    """Build a cold `faber emit` or `faber build` CLI command."""
    if subcommand not in ("emit", "build"):
        raise ValueError(f"unsupported cold faber subcommand: {subcommand!r}")
    if subcommand == "emit" and (out_path is None or out_dir is not None):
        raise ValueError("cold emit requires out_path and does not accept out_dir")
    if subcommand == "build" and (out_dir is None or out_path is not None):
        raise ValueError("cold build requires out_dir and does not accept out_path")
    cmd = [faber_path, subcommand, "--target", "wasm"]
    if disable_ir_cache:
        cmd.append(NO_IR_CACHE_FLAG)
    if out_dir is not None:
        cmd.extend(["--out-dir", str(out_dir)])
    if vendor_home is not None:
        cmd.extend(["--library-home", str(vendor_home)])
    if out_path is not None:
        cmd.extend(["-o", str(out_path)])
    cmd.append(str(consumer_dir))
    return cmd


def _has_no_ir_cache_flag(cmd: list[str]) -> bool:
    tokens = iter(cmd[1:])
    for token in tokens:
        if token == "--":
            return False
        if token in _VALUE_FLAGS:
            next(tokens, None)
            continue
        if token == NO_IR_CACHE_FLAG:
            return True
    return False


def derive_cold_ir_cache_mode(commands: list[list[str]]) -> str:
    """Derive the reported IR-cache mode directly from executed cold CLI commands."""
    if not commands:
        raise ValueError("at least one cold command is required to derive IR-cache mode")
    disabled_flags = [_has_no_ir_cache_flag(cmd) for cmd in commands]
    if all(disabled_flags):
        return "disabled"
    if any(disabled_flags):
        return "mixed"
    return "enabled"


def make_mode_env(
    home_dir: pathlib.Path,
    mode: TransportMode,
    phase_counts_path: pathlib.Path | None,
) -> dict[str, str]:
    """Build a clean subprocess env with the requested BFAB mode."""
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    if mode.experimental_bfab:
        env[EXPERIMENTAL_BFAB_ENV] = "1"
    else:
        env.pop(EXPERIMENTAL_BFAB_ENV, None)
    if phase_counts_path is not None:
        env[PHASE_COUNTS_ENV] = str(phase_counts_path)
    else:
        env.pop(PHASE_COUNTS_ENV, None)
    return env


def verify_cold_phase_counts(mode: TransportMode, counts: dict[str, Any], expected_modules: int) -> None:
    """Assert cold-build phase counts match expected reduced-carriage behavior."""
    pre = counts["preflight"]["analyses"]
    prep = counts["prepare"]["analyses"]
    hir_enc = counts["prepare"]["hir_snapshots_encoded"]
    hir_dec = counts["decodes"]["hir_document_decodes"]
    caps_probes = counts["plugin"]["capability_probes"]
    launches = counts["plugin"]["launches"]
    if pre != 1:
        raise AssertionError(f"{mode.name}: expected preflight.analyses == 1, got {pre}")
    if prep != 0:
        raise AssertionError(f"{mode.name}: expected prepare.analyses == 0 (B4 reuse), got {prep}")
    if hir_enc != expected_modules:
        raise AssertionError(f"{mode.name}: expected hir_snapshots_encoded == {expected_modules}, got {hir_enc}")
    if hir_dec != 0:
        raise AssertionError(f"{mode.name}: expected hir_document_decodes == 0 (B5 typed), got {hir_dec}")
    if caps_probes != 1 or launches != 1:
        raise AssertionError(f"{mode.name}: expected 1 cap probe + 1 launch, got {caps_probes}/{launches}")


def verify_transport_encoding(capture_dir: pathlib.Path, mode: TransportMode) -> dict[str, Any]:
    """Validate transport manifest and per-module files match the negotiated encoding."""
    pkg_path = capture_dir / "package.json"
    pkg_bytes = pkg_path.stat().st_size
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    if mode.experimental_bfab:
        if pkg.get("hir_encoding") != "bfab":
            raise AssertionError(f"bfab_v1: expected hir_encoding='bfab', got {pkg.get('hir_encoding')!r}")
        if pkg.get("hir_bfab_version") != 1:
            raise AssertionError(f"bfab_v1: expected hir_bfab_version=1, got {pkg.get('hir_bfab_version')!r}")
    else:
        if "hir_encoding" in pkg:
            raise AssertionError(f"compact: unexpected hir_encoding={pkg.get('hir_encoding')!r}")
        if "hir_bfab_version" in pkg:
            raise AssertionError(f"compact: unexpected hir_bfab_version={pkg.get('hir_bfab_version')!r}")

    entry_source = pkg.get("entry")
    doc_count = 0
    total_doc_bytes = 0
    largest_bytes = 0
    entry_bytes = 0
    for mod in pkg["modules"]:
        doc_name = mod["document"]
        doc_path = capture_dir / doc_name
        raw = doc_path.read_bytes()
        if mode.experimental_bfab:
            if not doc_name.endswith(".bfab"):
                raise AssertionError(f"bfab_v1: expected .bfab document, got {doc_name!r}")
            if not raw.startswith(b"BFAB"):
                raise AssertionError(f"bfab_v1: {doc_name} missing BFAB magic header")
        else:
            if not doc_name.endswith(".fab"):
                raise AssertionError(f"compact: expected .fab document, got {doc_name!r}")
            if raw.startswith(b"BFAB"):
                raise AssertionError(f"compact: {doc_name} unexpectedly starts with BFAB magic")
        size = len(raw)
        doc_count += 1
        total_doc_bytes += size
        if size > largest_bytes:
            largest_bytes = size
        if mod.get("source") == entry_source:
            entry_bytes = size

    return {
        "mode": mode.name,
        "hir_encoding": pkg.get("hir_encoding", "text"),
        "hir_bfab_version": pkg.get("hir_bfab_version"),
        "package_json_bytes": pkg_bytes,
        "document_count": doc_count,
        "total_document_bytes": total_doc_bytes,
        "total_transport_bytes": pkg_bytes + total_doc_bytes,
        "entry_document_bytes": entry_bytes,
        "largest_document_bytes": largest_bytes,
    }


def verify_stdout_wasm(node_path: str, wasm_path: pathlib.Path, expected_stdout: str) -> None:
    """Run a compiled `.wasm` under `runtime/host.mjs` and assert exact stdout."""
    host = RUNTIME_DIR / "host.mjs"
    proc = subprocess.run(
        [node_path, str(host), str(wasm_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"host.mjs failed rc={proc.returncode}: {proc.stderr.strip()}")
    if proc.stdout != expected_stdout:
        raise AssertionError(f"host.mjs stdout mismatch: expected {expected_stdout!r}, got {proc.stdout!r}")


def _stats_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"values": [], "min": None, "median": None, "max": None}
    return {
        "values": values,
        "min": min(values),
        "median": base._median(values),
        "max": max(values),
    }


def _display_package_label(pkg_path: pathlib.Path) -> str:
    resolved = pkg_path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _count_package_fab_files(pkg_path: pathlib.Path) -> int:
    src_dir = pkg_path / "src"
    root = src_dir if src_dir.is_dir() else pkg_path
    return sum(1 for _ in root.rglob("*.fab"))


def _run_standalone_plugin(
    plugin_path: pathlib.Path,
    capture_dir: pathlib.Path,
    out_wasm: pathlib.Path,
    *,
    repeat: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float,
    timeout_s: float,
) -> tuple[float, int, float, float, str, int]:
    """Run `faber-emit-wasm emit <capture_dir>` directly and capture wall/RSS/SHA-256."""
    # Capture stdout to a file rather than a pipe so base._run_with_pgid_sampling works identically.
    with tempfile.TemporaryDirectory(prefix="faber-h6-plug-") as tmp:
        out_dir = pathlib.Path(tmp)
        tmp_wasm = out_dir / "plugin.wasm"
        shim = out_dir / "run_plugin.sh"
        shim.write_text(
            f'#!/bin/sh\nexec "{plugin_path}" emit "{capture_dir}" > "{tmp_wasm}"\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        metrics = base._run_with_pgid_sampling(
            [str(shim)],
            os.environ.copy(),
            repeat=repeat,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            timeout_s=timeout_s,
            out_dir=out_dir,
            max_swap_delta_mib=max_swap_delta_mib,
        )
        if metrics.returncode != 0 or metrics.aborted_reason is not None:
            raise RuntimeError(
                f"standalone plugin failed rc={metrics.returncode}: {metrics.aborted_reason or 'unknown'}"
            )
        assert metrics.wasm_sha256 is not None and metrics.wasm_bytes is not None
        shutil.copyfile(tmp_wasm, out_wasm)
        return (
            metrics.elapsed_s,
            metrics.concurrent_peak_rss_bytes,
            metrics.swap_delta_mib,
            metrics.swap_peak_delta_mib,
            metrics.wasm_sha256,
            metrics.wasm_bytes,
        )


def _capture_transport_dir(
    faber_path: str,
    plugin_path: pathlib.Path,
    raw_caps: dict[str, Any],
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    mode: TransportMode,
    capture_dir: pathlib.Path,
    *,
    timeout_s: float,
    max_rss_bytes: int,
    sample_ms: int,
    max_swap_delta_mib: float,
    cold_commands: list[list[str]] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"faber-h6-cap-{mode.name}-") as tmp:
        root = pathlib.Path(tmp)
        home_dir = root / "home"
        setup_plugin_home(home_dir, plugin_path, raw_caps, mode="capture", capture_dir=capture_dir)
        env = make_mode_env(home_dir, mode, None)
        out_wasm = root / "cap.wasm"
        cmd = build_cold_faber_command(
            faber_path,
            "emit",
            consumer_dir,
            vendor_home=vendor_home,
            out_path=out_wasm,
        )
        if cold_commands is not None:
            cold_commands.append(list(cmd))
        metrics = base._run_with_pgid_sampling(
            cmd,
            env,
            repeat=0,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            timeout_s=timeout_s,
            out_dir=root,
            max_swap_delta_mib=max_swap_delta_mib,
        )
        if metrics.returncode != 0 or metrics.aborted_reason is not None:
            raise RuntimeError(
                f"transport capture ({mode.name}) failed rc={metrics.returncode}: "
                f"{metrics.aborted_reason or 'unknown'}"
            )
    return verify_transport_encoding(capture_dir, mode)


def _verify_wasm_trial(
    node_path: str,
    wasm_path: pathlib.Path,
    *,
    expected_checksum: int | None,
    expected_answers: dict[str, str] | None,
    expected_stdout: str | None,
) -> bool:
    if expected_checksum is not None and expected_answers is not None:
        base.verify_wasm_runtime(node_path, wasm_path, expected_checksum, expected_answers)
        return True
    if expected_stdout is not None:
        verify_stdout_wasm(node_path, wasm_path, expected_stdout)
        return True
    return False


def _run_target(
    *,
    target_name: str,
    target_kind: str,
    faber_path: str,
    plugin_path: pathlib.Path,
    raw_caps: dict[str, Any],
    node_path: str,
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    expected_modules: int,
    repeats: int,
    breakdown_repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float,
    timeout_s: float,
    skip_runtime: bool,
    expected_checksum: int | None = None,
    expected_answers: dict[str, str] | None = None,
    expected_stdout: str | None = None,
    cold_commands: list[list[str]] | None = None,
) -> dict[str, Any]:
    print(
        f"\n=== TARGET {target_name} ({target_kind}, {expected_modules} modules, "
        f"{repeats} E2E repeats + {breakdown_repeats} breakdown repeats) ===",
        flush=True,
    )
    entry: dict[str, Any] = {
        "name": target_name,
        "kind": target_kind,
        "modules": expected_modules,
        "transport": {},
        "modes": {},
        "breakdown": {},
        "ratios": {},
        "parity": {},
    }

    with tempfile.TemporaryDirectory(prefix=f"faber-h6-{target_name.replace('/', '_')}-") as work_tmp:
        work = pathlib.Path(work_tmp)
        captures: dict[str, pathlib.Path] = {}
        for mode in MODES:
            cap_dir = work / f"capture-{mode.name}"
            captures[mode.name] = cap_dir
            tinfo = _capture_transport_dir(
                faber_path,
                plugin_path,
                raw_caps,
                vendor_home,
                consumer_dir,
                mode,
                cap_dir,
                timeout_s=timeout_s,
                max_rss_bytes=max_rss_bytes,
                sample_ms=sample_ms,
                max_swap_delta_mib=max_swap_delta_mib,
                cold_commands=cold_commands,
            )
            entry["transport"][mode.name] = tinfo
            print(
                f"  [transport:{mode.name:7s}] enc={tinfo['hir_encoding']} "
                f"docs={tinfo['document_count']} doc_bytes={tinfo['total_document_bytes']:,} "
                f"pkg_json={tinfo['package_json_bytes']:,} total={tinfo['total_transport_bytes']:,} "
                f"largest={tinfo['largest_document_bytes']:,}",
                flush=True,
            )

        c_total = entry["transport"]["compact"]["total_transport_bytes"]
        b_total = entry["transport"]["bfab_v1"]["total_transport_bytes"]
        entry["ratios"]["transport_bfab_to_compact"] = b_total / max(1, c_total)

        # 1. Interleaved cold end-to-end runs
        e2e_homes: dict[str, pathlib.Path] = {}
        writer_homes: dict[str, pathlib.Path] = {}
        for mode in MODES:
            e2e_homes[mode.name] = work / f"home-e2e-{mode.name}"
            setup_plugin_home(e2e_homes[mode.name], plugin_path, raw_caps, mode="exec")
            writer_homes[mode.name] = work / f"home-writer-{mode.name}"
            setup_plugin_home(writer_homes[mode.name], plugin_path, raw_caps, mode="writer_only")

        raw_runs: dict[str, list[dict[str, Any]]] = {m.name: [] for m in MODES}
        wasm_digests: dict[str, set[str]] = {m.name: set() for m in MODES}
        wasm_sizes: dict[str, set[int]] = {m.name: set() for m in MODES}
        phase_samples: dict[str, dict[str, Any]] = {}
        runtime_trials_ok: dict[str, int] = {m.name: 0 for m in MODES}
        runtime_trials_checked: dict[str, int] = {m.name: 0 for m in MODES}

        for rep, mode in interleaved_schedule(list(MODES), repeats):
            out_dir = work / f"out-{mode.name}-r{rep}"
            out_dir.mkdir(parents=True)
            pc_path = work / f"pc-{mode.name}-r{rep}.json"
            env = make_mode_env(e2e_homes[mode.name], mode, pc_path)
            cmd = build_cold_faber_command(
                faber_path,
                "build",
                consumer_dir,
                vendor_home=vendor_home,
                out_dir=out_dir,
            )
            if cold_commands is not None:
                cold_commands.append(list(cmd))

            metrics = base._run_with_pgid_sampling(
                cmd,
                env,
                repeat=rep,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                timeout_s=timeout_s,
                out_dir=out_dir,
                max_swap_delta_mib=max_swap_delta_mib,
            )
            if metrics.returncode != 0 or metrics.aborted_reason is not None:
                raise RuntimeError(
                    f"{target_name} [{mode.name}] rep {rep} failed rc={metrics.returncode}: "
                    f"{metrics.aborted_reason or 'unknown'}"
                )
            counts = json.loads(pc_path.read_text(encoding="utf-8"))
            verify_cold_phase_counts(mode, counts, expected_modules)
            if mode.name not in phase_samples:
                phase_samples[mode.name] = counts

            assert metrics.wasm_sha256 is not None and metrics.wasm_bytes is not None
            wasm_digests[mode.name].add(metrics.wasm_sha256)
            wasm_sizes[mode.name].add(metrics.wasm_bytes)

            trial_runtime_ok: bool | None = None
            if not skip_runtime and (
                (expected_checksum is not None and expected_answers is not None) or expected_stdout is not None
            ):
                found_wasm = sorted(out_dir.glob("*.wasm"))
                trial_runtime_ok = _verify_wasm_trial(
                    node_path,
                    found_wasm[0],
                    expected_checksum=expected_checksum,
                    expected_answers=expected_answers,
                    expected_stdout=expected_stdout,
                )
                runtime_trials_checked[mode.name] += 1
                if trial_runtime_ok:
                    runtime_trials_ok[mode.name] += 1

            raw_runs[mode.name].append(
                {
                    "repeat": rep,
                    "elapsed_s": round(metrics.elapsed_s, 4),
                    "parent_peak_rss_mib": round(metrics.parent_peak_rss_bytes / base.MIB, 2),
                    "child_peak_rss_mib": round(metrics.child_peak_rss_bytes / base.MIB, 2),
                    "concurrent_peak_rss_mib": round(metrics.concurrent_peak_rss_bytes / base.MIB, 2),
                    "swap_delta_mib": round(metrics.swap_delta_mib, 2),
                    "swap_peak_delta_mib": round(metrics.swap_peak_delta_mib, 2),
                    "wasm_bytes": metrics.wasm_bytes,
                    "wasm_sha256": metrics.wasm_sha256,
                    "runtime_ok": trial_runtime_ok,
                }
            )
            print(
                f"  e2e r{rep} [{mode.name:7s}] wall={metrics.elapsed_s:.3f}s "
                f"par={metrics.parent_peak_rss_bytes / base.MIB:.1f}MiB "
                f"ch={metrics.child_peak_rss_bytes / base.MIB:.1f}MiB "
                f"conc={metrics.concurrent_peak_rss_bytes / base.MIB:.1f}MiB "
                f"swap={metrics.swap_delta_mib:+.1f}MiB sha={metrics.wasm_sha256[:12]}",
                flush=True,
            )

        # 2. Interleaved writer-only (Rust) vs standalone reader/emitter (Faber Wasm plugin) breakdown
        writer_runs: dict[str, list[dict[str, Any]]] = {m.name: [] for m in MODES}
        reader_runs: dict[str, list[dict[str, Any]]] = {m.name: [] for m in MODES}
        reader_digests: dict[str, set[str]] = {m.name: set() for m in MODES}

        for rep, mode in interleaved_schedule(list(MODES), breakdown_repeats):
            w_out = work / f"out-writer-{mode.name}-r{rep}"
            w_out.mkdir(parents=True)
            w_pc = work / f"pc-writer-{mode.name}-r{rep}.json"
            w_env = make_mode_env(writer_homes[mode.name], mode, w_pc)
            w_cmd = build_cold_faber_command(
                faber_path,
                "build",
                consumer_dir,
                vendor_home=vendor_home,
                out_dir=w_out,
            )
            if cold_commands is not None:
                cold_commands.append(list(w_cmd))
            w_metrics = base._run_with_pgid_sampling(
                w_cmd,
                w_env,
                repeat=rep,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                timeout_s=timeout_s,
                out_dir=w_out,
                max_swap_delta_mib=max_swap_delta_mib,
            )
            if w_metrics.returncode != 0 or w_metrics.aborted_reason is not None:
                raise RuntimeError(
                    f"{target_name} writer_only [{mode.name}] rep {rep} failed rc={w_metrics.returncode}: "
                    f"{w_metrics.aborted_reason or 'unknown'}"
                )
            writer_runs[mode.name].append(
                {
                    "repeat": rep,
                    "elapsed_s": round(w_metrics.elapsed_s, 4),
                    "parent_peak_rss_mib": round(w_metrics.parent_peak_rss_bytes / base.MIB, 2),
                    "swap_peak_delta_mib": round(w_metrics.swap_peak_delta_mib, 2),
                }
            )

            r_wasm = work / f"reader-{mode.name}-r{rep}.wasm"
            r_elapsed, r_rss_b, r_swap_d, r_swap_p, r_sha, r_bytes = _run_standalone_plugin(
                plugin_path,
                captures[mode.name],
                r_wasm,
                repeat=rep,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib,
                timeout_s=timeout_s,
            )
            reader_digests[mode.name].add(r_sha)
            reader_runs[mode.name].append(
                {
                    "repeat": rep,
                    "elapsed_s": round(r_elapsed, 4),
                    "peak_rss_mib": round(r_rss_b / base.MIB, 2),
                    "swap_delta_mib": round(r_swap_d, 2),
                    "swap_peak_delta_mib": round(r_swap_p, 2),
                    "wasm_bytes": r_bytes,
                    "wasm_sha256": r_sha,
                }
            )
            print(
                f"  brk r{rep} [{mode.name:7s}] writer={w_metrics.elapsed_s:.3f}s "
                f"({w_metrics.parent_peak_rss_bytes / base.MIB:.1f}MiB) "
                f"reader={r_elapsed:.3f}s ({r_rss_b / base.MIB:.1f}MiB) sha={r_sha[:12]}",
                flush=True,
            )

        all_digests: set[str] = set()
        for mode in MODES:
            all_digests.update(wasm_digests[mode.name])
            all_digests.update(reader_digests[mode.name])
            runs = raw_runs[mode.name]
            pc = phase_samples[mode.name]
            entry["modes"][mode.name] = {
                "label": mode.label,
                "runs": runs,
                "elapsed_s": _stats_summary([r["elapsed_s"] for r in runs]),
                "parent_peak_rss_mib": _stats_summary([r["parent_peak_rss_mib"] for r in runs]),
                "child_peak_rss_mib": _stats_summary([r["child_peak_rss_mib"] for r in runs]),
                "concurrent_peak_rss_mib": _stats_summary([r["concurrent_peak_rss_mib"] for r in runs]),
                "swap_delta_mib_max": max(r["swap_delta_mib"] for r in runs),
                "swap_peak_delta_mib_max": max(r["swap_peak_delta_mib"] for r in runs),
                "wasm_bytes": next(iter(wasm_sizes[mode.name])),
                "wasm_sha256": next(iter(wasm_digests[mode.name])),
                "runtime_trials_ok": runtime_trials_ok[mode.name],
                "runtime_trials_checked": runtime_trials_checked[mode.name],
                "phase_counts": {
                    "preflight_analyses": pc["preflight"]["analyses"],
                    "prepare_analyses": pc["prepare"]["analyses"],
                    "hir_snapshots_encoded": pc["prepare"]["hir_snapshots_encoded"],
                    "hir_provider_snapshots_encoded": pc["prepare"]["hir_provider_snapshots_encoded"],
                    "hir_omitted_local_edges": pc["prepare"]["hir_omitted_local_edges"],
                    "hir_document_decodes": pc["decodes"]["hir_document_decodes"],
                    "hir_artifact_validations": pc["decodes"]["hir_artifact_validations"],
                    "transport_bytes_written": pc["transport"]["transport_bytes_written"],
                    "peak_pending_document_bytes": pc["transport"]["peak_pending_document_bytes"],
                    "document_writes": pc["transport"]["document_writes"],
                    "manifest_writes": pc["transport"]["manifest_writes"],
                    "plugin_capability_probes": pc["plugin"]["capability_probes"],
                    "plugin_launches": pc["plugin"]["launches"],
                },
            }
            w_runs = writer_runs[mode.name]
            r_runs = reader_runs[mode.name]
            w_med = base._median([r["elapsed_s"] for r in w_runs])
            r_med = base._median([r["elapsed_s"] for r in r_runs])
            e2e_med = entry["modes"][mode.name]["elapsed_s"]["median"]
            entry["breakdown"][mode.name] = {
                "writer_only_s": _stats_summary([r["elapsed_s"] for r in w_runs]),
                "writer_parent_peak_rss_mib": _stats_summary([r["parent_peak_rss_mib"] for r in w_runs]),
                "reader_s": _stats_summary([r["elapsed_s"] for r in r_runs]),
                "reader_peak_rss_mib": _stats_summary([r["peak_rss_mib"] for r in r_runs]),
                "sum_writer_plus_reader_s": round(w_med + r_med, 4),
                "derived_parent_s": round(max(0.0, e2e_med - r_med), 4),
                "writer_runs": w_runs,
                "reader_runs": r_runs,
            }

        c_wall = entry["modes"]["compact"]["elapsed_s"]["median"]
        b_wall = entry["modes"]["bfab_v1"]["elapsed_s"]["median"]
        c_rss = entry["modes"]["compact"]["concurrent_peak_rss_mib"]["median"]
        b_rss = entry["modes"]["bfab_v1"]["concurrent_peak_rss_mib"]["median"]
        c_writer = entry["breakdown"]["compact"]["writer_only_s"]["median"]
        b_writer = entry["breakdown"]["bfab_v1"]["writer_only_s"]["median"]
        c_reader = entry["breakdown"]["compact"]["reader_s"]["median"]
        b_reader = entry["breakdown"]["bfab_v1"]["reader_s"]["median"]

        entry["ratios"].update(
            {
                "e2e_wall_bfab_to_compact": b_wall / max(1e-9, c_wall),
                "e2e_conc_rss_bfab_to_compact": b_rss / max(1e-9, c_rss),
                "writer_wall_bfab_to_compact": b_writer / max(1e-9, c_writer),
                "reader_wall_bfab_to_compact": b_reader / max(1e-9, c_reader),
            }
        )
        runtime_all_ok = all(
            entry["modes"][m.name]["runtime_trials_ok"] == entry["modes"][m.name]["runtime_trials_checked"]
            for m in MODES
        )
        entry["parity"] = {
            "all_modes_byte_identical": len(all_digests) == 1,
            "unique_sha256": sorted(all_digests),
            "runtime_all_ok": runtime_all_ok,
            "runtime_checked_total": sum(entry["modes"][m.name]["runtime_trials_checked"] for m in MODES),
        }
        if len(all_digests) != 1:
            raise AssertionError(f"{target_name}: wasm SHA-256 diverged across modes/replays: {all_digests}")
        print(
            f"  [PARITY] byte-identical ({next(iter(all_digests))[:12]}), "
            f"runtime_checked={entry['parity']['runtime_checked_total']} ok={runtime_all_ok}",
            flush=True,
        )
    return entry


def _run_cache_lifecycle(
    *,
    profile_name: str,
    faber_path: str,
    plugin_path: pathlib.Path,
    raw_caps: dict[str, Any],
    node_path: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float,
    timeout_s: float,
    skip_runtime: bool,
) -> dict[str, Any]:
    """Measure compact D4/D5 cache lifecycle and honestly record unavailable BFAB/incremental modes."""
    print(f"\n=== WARM / EDIT / INVALIDATION ({profile_name}, compact default-on IR cache) ===", flush=True)
    profile = base.NAMED_PROFILES[profile_name]
    result: dict[str, Any] = {
        "profile": profile.label,
        "compact_ir_cache": {},
        "unavailable_modes": [
            {
                "mode": "bfab_v1",
                "scenario": "warm_noop_persistent_cache",
                "status": "unavailable",
                "reason": (
                    "Gated on H7 (#356). `crates/faber/src/commands/emitter_plugin.rs` disables "
                    "`pending_capture` when `bfab_version.is_some()`, so BFAB v1 never publishes "
                    "to the v1 exact-hit IR cache."
                ),
            },
            {
                "mode": "compact",
                "scenario": "body_edit_incremental",
                "status": "unavailable",
                "reason": (
                    "Per-module incremental transport is in progress under F1 (#338); a single "
                    "body edit misses the exact-hit cache and runs full-package analysis/encoding."
                ),
            },
            {
                "mode": "bfab_v1",
                "scenario": "body_edit_incremental",
                "status": "unavailable",
                "reason": "Gated on both F1 (#338) incremental transport and H7 (#356) BFAB caching.",
            },
            {
                "mode": "compact",
                "scenario": "broad_invalidation_incremental",
                "status": "unavailable",
                "reason": (
                    "Per-module incremental transport is in progress under F1 (#338); editing a "
                    "shared leaf misses the exact-hit cache and runs full-package analysis/encoding."
                ),
            },
            {
                "mode": "bfab_v1",
                "scenario": "broad_invalidation_incremental",
                "status": "unavailable",
                "reason": "Gated on both F1 (#338) incremental transport and H7 (#356) BFAB caching.",
            },
        ],
    }

    with tempfile.TemporaryDirectory(prefix=f"faber-h6-cache-{profile_name}-") as tmp:
        root = pathlib.Path(tmp)
        vendor_home, consumer_dir, fstats = base.build_diamond_fixture(root / "fix", profile)
        manifest = consumer_dir / "faber.toml"
        manifest.write_text(
            f"{manifest.read_text(encoding='utf-8').rstrip()}\n\n[check]\ncomplexity-budget = 1000\n",
            encoding="utf-8",
        )
        home_dir = root / "home"
        setup_plugin_home(home_dir, plugin_path, raw_caps, mode="exec")

        def run_step(step_name: str, expected_hit: bool, expected_publish: bool) -> dict[str, Any]:
            out_dir = root / f"out-{step_name}"
            out_dir.mkdir(parents=True)
            pc_path = root / f"pc-{step_name}.json"
            env = make_mode_env(home_dir, MODE_BY_NAME["compact"], pc_path)
            cmd = [
                faber_path,
                "build",
                "--target",
                "wasm",
                "--library-home",
                str(vendor_home),
                "--out-dir",
                str(out_dir),
                str(consumer_dir),
            ]
            metrics = base._run_with_pgid_sampling(
                cmd,
                env,
                repeat=0,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                timeout_s=timeout_s,
                out_dir=out_dir,
                max_swap_delta_mib=max_swap_delta_mib,
            )
            if metrics.returncode != 0 or metrics.aborted_reason is not None:
                raise RuntimeError(
                    f"cache step {step_name} failed rc={metrics.returncode}: {metrics.aborted_reason or 'unknown'}"
                )
            counts = json.loads(pc_path.read_text(encoding="utf-8"))
            ic = counts["ir_cache"]
            if expected_hit and ic["exact_hits"] != 1:
                raise AssertionError(f"{step_name}: expected exact_hits == 1, got {ic}")
            if not expected_hit and ic["exact_misses"] != 1:
                raise AssertionError(f"{step_name}: expected exact_misses == 1, got {ic}")
            if expected_publish and ic["generations_published"] != 1:
                raise AssertionError(f"{step_name}: expected generations_published == 1, got {ic}")
            if not skip_runtime:
                wasm_file = sorted(out_dir.glob("*.wasm"))[0]
                base.verify_wasm_runtime(node_path, wasm_file, fstats.expected_checksum, fstats.expected_answers)
            rec = {
                "elapsed_s": round(metrics.elapsed_s, 4),
                "parent_peak_rss_mib": round(metrics.parent_peak_rss_bytes / base.MIB, 2),
                "child_peak_rss_mib": round(metrics.child_peak_rss_bytes / base.MIB, 2),
                "concurrent_peak_rss_mib": round(metrics.concurrent_peak_rss_bytes / base.MIB, 2),
                "swap_peak_delta_mib": round(metrics.swap_peak_delta_mib, 2),
                "wasm_sha256": metrics.wasm_sha256,
                "preflight_analyses": counts["preflight"]["analyses"],
                "hir_snapshots_encoded": counts["prepare"]["hir_snapshots_encoded"],
                "exact_hits": ic["exact_hits"],
                "exact_misses": ic["exact_misses"],
                "generations_published": ic["generations_published"],
                "last_miss_reason": ic["last_miss_reason"],
            }
            print(
                f"  [cache:{step_name:18s}] wall={rec['elapsed_s']:.3f}s "
                f"conc={rec['concurrent_peak_rss_mib']:.1f}MiB "
                f"pre={rec['preflight_analyses']} enc={rec['hir_snapshots_encoded']} "
                f"hit={rec['exact_hits']} miss={rec['exact_misses']} pub={rec['generations_published']}",
                flush=True,
            )
            return rec

        cold_pub = run_step("cold_publish", expected_hit=False, expected_publish=True)
        warm_noop = run_step("warm_noop", expected_hit=True, expected_publish=False)

        # Single-module body edit on main.fab (preserves runtime behavior, invalidates exact key).
        main_path = consumer_dir / "src" / "main.fab"
        main_src = main_path.read_text(encoding="utf-8")
        main_path.write_text(main_src + "\n# h6 body edit marker\n", encoding="utf-8")
        body_edit = run_step("body_edit_full", expected_hit=False, expected_publish=True)

        # Broad invalidation: edit shared core leaf module.
        leaf_path = consumer_dir / "src" / "core" / "leaf.fab"
        leaf_src = leaf_path.read_text(encoding="utf-8")
        leaf_path.write_text(leaf_src + "\n# h6 broad leaf edit marker\n", encoding="utf-8")
        broad_inv = run_step("broad_inv_full", expected_hit=False, expected_publish=True)

        result["compact_ir_cache"] = {
            "cold_publish": cold_pub,
            "warm_noop": warm_noop,
            "body_edit_full_rebuild": body_edit,
            "broad_invalidation_full_rebuild": broad_inv,
        }
    return result


def evaluate_decision(report: dict[str, Any]) -> dict[str, Any]:
    """Compute a strictly evidence-backed SHIP / REVISE / STOP verdict from measured data."""
    cold_mode = report.get("cold_ir_cache_mode")
    if cold_mode != "disabled":
        raise ValueError(f"cold measurements must have IR cache disabled; got {cold_mode!r}")
    targets = report["targets"]
    all_parity_ok = all(
        t["parity"]["all_modes_byte_identical"] and t["parity"]["runtime_all_ok"]
        for t in targets
    )
    scale_targets = [t for t in targets if t["modules"] >= 36]
    if not scale_targets:
        scale_targets = targets

    wall_win = all(t["ratios"]["e2e_wall_bfab_to_compact"] <= WALL_WIN_RATIO for t in scale_targets)
    rss_reentry_ok = all(
        t["ratios"]["e2e_conc_rss_bfab_to_compact"] <= RSS_REENTRY_RATIO for t in scale_targets
    )
    rss_win = all(
        t["ratios"]["e2e_conc_rss_bfab_to_compact"] <= RSS_WIN_RATIO
        and t["ratios"]["e2e_wall_bfab_to_compact"] <= WALL_MAX_REGRESSION_FOR_RSS_WIN
        for t in scale_targets
    )
    size_win = all(t["ratios"]["transport_bfab_to_compact"] <= SIZE_WIN_RATIO for t in targets)

    reasons: list[str] = []
    if not all_parity_ok:
        verdict = "STOP"
        reasons.append("Parity check failed across compact text and BFAB v1.")
    elif wall_win or rss_win:
        verdict = "SHIP"
        if wall_win:
            reasons.append("BFAB v1 beats compact text on end-to-end wall time on all scale targets.")
        if rss_win:
            reasons.append("BFAB v1 beats compact text on concurrent peak RSS without wall-time regression.")
    elif size_win:
        verdict = "REVISE"
        if rss_reentry_ok:
            reasons.append(
                "BFAB v1 achieves byte-exact parity and cuts transport disk bytes substantially, "
                "and meets the O4 concurrent peak RSS bar (≤ 1.00× compact), "
                "but does not beat compact text on end-to-end wall time (≤ 0.95× compact)."
            )
        else:
            reasons.append(
                "BFAB v1 achieves byte-exact parity and cuts transport disk bytes substantially, "
                "but does not beat compact text on end-to-end wall time or concurrent peak RSS."
            )
    else:
        verdict = "STOP"
        reasons.append(
            "BFAB v1 fails to deliver a reproducible wall-time, peak-RSS, or strong disk-size win over compact text."
        )

    h7_implication = (
        "H7 (#356) becomes a prerequisite of J5."
        if verdict == "SHIP"
        else "H7 (#356) is NOT needed yet; keep BFAB v1 experimental/opt-in (or pause/revise) and keep compact text as the production cache/IPC format."
    )

    return {
        "verdict": verdict,
        "all_parity_ok": all_parity_ok,
        "scale_targets": [t["name"] for t in scale_targets],
        "wall_win": wall_win,
        "rss_reentry_ok": rss_reentry_ok,
        "rss_win": rss_win,
        "size_win": size_win,
        "reasons": reasons,
        "h7_implication": h7_implication,
    }


def render_markdown(report: dict[str, Any]) -> str:
    d = report["decision"]
    lines: list[str] = []
    lines.append("# BFAB v1 vs Compact Text Production Decision (H6, #355)")
    lines.append("")
    lines.append(f"- **Verdict**: **{d['verdict']}**")
    lines.append(f"- **H7 (#356) implication**: {d['h7_implication']}")
    for r in d["reasons"]:
        lines.append(f"- {r}")
    lines.append("")
    lines.append("## Summary Matrix")
    lines.append("")
    lines.append(
        "| Target | Modules | Compact Transport (B) | BFAB Transport (B) | Size Ratio | "
        "Compact E2E Med (s) | BFAB E2E Med (s) | Wall Ratio | "
        "Compact Writer / Reader (s) | BFAB Writer / Reader (s) | "
        "Compact Conc RSS (MiB) | BFAB Conc RSS (MiB) | RSS Ratio | Parity |"
    )
    lines.append(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |"
    )
    for t in report["targets"]:
        tc = t["transport"]["compact"]["total_transport_bytes"]
        tb = t["transport"]["bfab_v1"]["total_transport_bytes"]
        mc = t["modes"]["compact"]
        mb = t["modes"]["bfab_v1"]
        bc = t["breakdown"]["compact"]
        bb = t["breakdown"]["bfab_v1"]
        r = t["ratios"]
        parity = "PASS" if (t["parity"]["all_modes_byte_identical"] and t["parity"]["runtime_all_ok"]) else "FAIL"
        lines.append(
            f"| `{t['name']}` | {t['modules']} | {tc:,} | {tb:,} | {r['transport_bfab_to_compact']:.3f}× | "
            f"{mc['elapsed_s']['median']:.3f} | {mb['elapsed_s']['median']:.3f} | {r['e2e_wall_bfab_to_compact']:.3f}× | "
            f"{bc['writer_only_s']['median']:.3f} / {bc['reader_s']['median']:.3f} | "
            f"{bb['writer_only_s']['median']:.3f} / {bb['reader_s']['median']:.3f} | "
            f"{mc['concurrent_peak_rss_mib']['median']:.1f} | {mb['concurrent_peak_rss_mib']['median']:.1f} | "
            f"{r['e2e_conc_rss_bfab_to_compact']:.3f}× | {parity} |"
        )
    lines.append("")
    if report.get("cache_lifecycle"):
        cl = report["cache_lifecycle"]
        lines.append(f"## Cache Lifecycle ({cl['profile']})")
        lines.append("")
        lines.append("| Scenario (compact default-on IR cache) | Wall (s) | Conc RSS (MiB) | Preflight | Encoded | Hit | Miss | Published |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, rec in cl["compact_ir_cache"].items():
            lines.append(
                f"| `{k}` | {rec['elapsed_s']:.3f} | {rec['concurrent_peak_rss_mib']:.1f} | "
                f"{rec['preflight_analyses']} | {rec['hir_snapshots_encoded']} | "
                f"{rec['exact_hits']} | {rec['exact_misses']} | {rec['generations_published']} |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", required=True, help="Path to matched release faber binary")
    parser.add_argument("--plugin", required=True, help="Path to matched faber-emit-wasm binary")
    parser.add_argument("--node", default="node", help="Path to node binary")
    parser.add_argument("--profiles", default="m8,m12,m36,m80", help="Comma-separated diamond profiles")
    parser.add_argument("--package", action="append", default=[], help="Optional real multi-module package path")
    parser.add_argument("--cache-profile", default="m12", help="Diamond profile for compact IR-cache lifecycle checks")
    parser.add_argument("--repeats", type=int, default=5, help="Interleaved E2E repeats per mode")
    parser.add_argument("--breakdown-repeats", type=int, default=5, help="Interleaved writer/reader breakdown repeats")
    parser.add_argument("--sample-ms", type=int, default=15, help="PGID RSS polling interval (ms)")
    parser.add_argument("--max-rss-gib", type=float, default=7.0, help="Concurrent PGID RSS abort cap (GiB)")
    parser.add_argument("--max-swap-delta-mib", type=float, default=256.0, help="Swap growth abort cap (MiB)")
    parser.add_argument("--timeout-s", type=float, default=240.0, help="Per-invocation timeout (s)")
    parser.add_argument("--skip-cache", action="store_true", help="Skip compact default-on IR cache lifecycle probe")
    parser.add_argument("--skip-runtime", action="store_true", help="Skip Node runtime execution verification")
    parser.add_argument("--json-out", type=pathlib.Path, help="Write full JSON report")
    parser.add_argument("--markdown-out", type=pathlib.Path, help="Write Markdown summary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    faber_path = str(pathlib.Path(args.faber).resolve())
    plugin_path = pathlib.Path(args.plugin).resolve()
    node_path = shutil.which(args.node) or args.node
    raw_caps = json.loads(
        subprocess.run(
            [str(plugin_path), "capabilities"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
    )
    validate_capabilities(raw_caps)
    max_rss_bytes = int(args.max_rss_gib * base.GIB)

    cold_commands: list[list[str]] = []
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "hir_schema_version": raw_caps["schema_versions"]["hir"],
        "faber_sha256": hashlib.sha256(pathlib.Path(faber_path).read_bytes()).hexdigest(),
        "plugin_sha256": hashlib.sha256(plugin_path.read_bytes()).hexdigest(),
        "repeats": args.repeats,
        "breakdown_repeats": args.breakdown_repeats,
        "sample_ms": args.sample_ms,
        "max_rss_gib": args.max_rss_gib,
        "max_swap_delta_mib": args.max_swap_delta_mib,
        "cold_ir_cache_mode": None,
        "targets": [],
        "cache_lifecycle": None,
        "decision": None,
    }

    profile_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for pname in profile_names:
        profile = base.NAMED_PROFILES[pname]
        with tempfile.TemporaryDirectory(prefix=f"faber-h6-fix-{pname}-") as fix_tmp:
            vendor_home, consumer_dir, fstats = base.build_diamond_fixture(pathlib.Path(fix_tmp), profile)
            entry = _run_target(
                target_name=profile.label,
                target_kind="diamond",
                faber_path=faber_path,
                plugin_path=plugin_path,
                raw_caps=raw_caps,
                node_path=node_path,
                vendor_home=vendor_home,
                consumer_dir=consumer_dir,
                expected_modules=fstats.local_modules,
                repeats=args.repeats,
                breakdown_repeats=args.breakdown_repeats,
                sample_ms=args.sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=args.max_swap_delta_mib,
                timeout_s=args.timeout_s,
                skip_runtime=args.skip_runtime,
                expected_checksum=fstats.expected_checksum,
                expected_answers=fstats.expected_answers,
                cold_commands=cold_commands,
            )
            entry["fixture"] = {
                "source_lines": fstats.source_lines,
                "local_modules": fstats.local_modules,
                "distinct_local_edges": fstats.distinct_local_edges,
                "local_import_stmts": fstats.local_import_stmts,
            }
            report["targets"].append(entry)

    for pkg_arg in args.package:
        pkg_path = pathlib.Path(pkg_arg).resolve()
        label = _display_package_label(pkg_path)
        mod_count = _count_package_fab_files(pkg_path)
        entry = _run_target(
            target_name=label,
            target_kind="real_package",
            faber_path=faber_path,
            plugin_path=plugin_path,
            raw_caps=raw_caps,
            node_path=node_path,
            vendor_home=None,
            consumer_dir=pkg_path,
            expected_modules=mod_count,
            repeats=args.repeats,
            breakdown_repeats=args.breakdown_repeats,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            skip_runtime=args.skip_runtime,
            expected_stdout=REAL_PACKAGE_EXPECTED_STDOUT.get(label),
            cold_commands=cold_commands,
        )
        report["targets"].append(entry)

    report["cold_ir_cache_mode"] = derive_cold_ir_cache_mode(cold_commands) if cold_commands else None

    if not args.skip_cache:
        report["cache_lifecycle"] = _run_cache_lifecycle(
            profile_name=args.cache_profile,
            faber_path=faber_path,
            plugin_path=plugin_path,
            raw_caps=raw_caps,
            node_path=node_path,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            skip_runtime=args.skip_runtime,
        )

    report["decision"] = evaluate_decision(report)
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
