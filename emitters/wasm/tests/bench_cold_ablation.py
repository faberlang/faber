#!/usr/bin/env python3
"""Controlled cold-build ablation benchmark for B2-B5 optimizations (#321 / #297).

Measures the exact same reduced local provider carriage baseline
(`package_omit_local_providers: true`) against each cold-build change
individually and together, using one matched compiler binary and one matched
`faber-emit-wasm` binary (so the `#290` reader strategy is held fixed across
every comparison):

  - baseline:     B2=off, B3=off, B4=off, B5=off
  - b2_compact:   B2=on  (#317 compact package HIR),     B3/B4/B5=off
  - b3_streaming: B3=on  (#318 bounded stream staging),  B2/B4/B5=off
  - b4_preflight: B4=on  (#319 shared preflight reuse),  B2/B3/B5=off
  - b5_rational:  B5=on  (#320 typed rational checks),   B2/B3/B4=off
  - all_combined: B2=on,  B3=on,  B4=on,  B5=on (current production defaults)

Uses interleaved round-robin repeat scheduling (`repeat % len(modes)` rotation)
to neutralize thermal drift and OS page-cache bias, records concurrent
process-group peak RSS and swap delta, captures `FABER_PHASE_COUNTS_PATH` on
every repeat, and verifies `.wasm` SHA-256 equality, Node runtime parity, and
refusal parity (rational + schema mismatch).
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
REPO_ROOT = HERE.parent.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as base  # noqa: E402

SCHEMA_VERSION = 1
M80_COMPACT_TARGET_BYTES = 65 * 1000 * 1000
DISABLE_STREAM_ENV = "FABER_INTERNAL_DISABLE_STREAM_STAGING"
DISABLE_PREFLIGHT_ENV = "FABER_INTERNAL_DISABLE_PREFLIGHT_REUSE"
DISABLE_RATIONAL_ENV = "FABER_INTERNAL_DISABLE_TYPED_RATIONAL"
PHASE_COUNTS_ENV = "FABER_PHASE_COUNTS_PATH"


@dataclass(frozen=True)
class AblationMode:
    name: str
    label: str
    compact_hir: bool
    stream_staging: bool
    preflight_reuse: bool
    typed_rational: bool

    def disable_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if not self.stream_staging:
            env[DISABLE_STREAM_ENV] = "1"
        if not self.preflight_reuse:
            env[DISABLE_PREFLIGHT_ENV] = "1"
        if not self.typed_rational:
            env[DISABLE_RATIONAL_ENV] = "1"
        return env


ABLATION_MODES: tuple[AblationMode, ...] = (
    AblationMode("baseline", "baseline (all off)", False, False, False, False),
    AblationMode("b2_compact", "+B2 compact (#317)", True, False, False, False),
    AblationMode("b3_streaming", "+B3 streaming (#318)", False, True, False, False),
    AblationMode("b4_preflight", "+B4 preflight (#319)", False, False, True, False),
    AblationMode("b5_rational", "+B5 rational (#320)", False, False, False, True),
    AblationMode("all_combined", "all (B2+B3+B4+B5)", True, True, True, True),
)
MODE_BY_NAME: dict[str, AblationMode] = {m.name: m for m in ABLATION_MODES}


def interleaved_schedule(modes: list[AblationMode], repeats: int) -> list[tuple[int, AblationMode]]:
    """Return a round-robin rotated sequence of `(repeat_index, mode)` pairs."""
    if repeats <= 0:
        raise ValueError("repeats must be >= 1")
    if not modes:
        raise ValueError("at least one mode is required")
    schedule: list[tuple[int, AblationMode]] = []
    n = len(modes)
    for rep in range(repeats):
        offset = rep % n
        for idx in range(n):
            schedule.append((rep, modes[(idx + offset) % n]))
    return schedule


def build_plugin_caps(raw_caps: dict[str, Any], *, compact_hir: bool, schema_override: int | None = None) -> dict[str, Any]:
    """Derive shim capabilities dict keeping reduced carriage fixed and toggling only B2/schema."""
    caps = dict(raw_caps)
    if caps.get("package_omit_local_providers") is not True:
        raise RuntimeError(f"plugin must advertise package_omit_local_providers: true; got {caps}")
    if compact_hir:
        caps["package_compact_hir"] = True
    else:
        caps.pop("package_compact_hir", None)
    if schema_override is not None:
        versions = dict(caps.get("schema_versions") or {})
        versions["hir"] = schema_override
        caps["schema_versions"] = versions
    return caps


def setup_ablation_home(
    home_dir: pathlib.Path,
    plugin_abs: pathlib.Path,
    raw_caps: dict[str, Any],
    *,
    compact_hir: bool,
    schema_override: int | None = None,
) -> pathlib.Path:
    """Install a shim `faber-emit-wasm` inside `home_dir/.faber/emitters`."""
    emit_dir = home_dir / ".faber" / "emitters"
    emit_dir.mkdir(parents=True, exist_ok=True)
    caps = build_plugin_caps(raw_caps, compact_hir=compact_hir, schema_override=schema_override)
    caps_path = home_dir / "caps.json"
    caps_path.write_text(json.dumps(caps, indent=2) + "\n", encoding="utf-8")
    shim = emit_dir / "faber-emit-wasm"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_path}"\nelse\n  exec "{plugin_abs}" "$@"\nfi\n',
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    return shim


def make_mode_env(home_dir: pathlib.Path, mode: AblationMode, phase_counts_path: pathlib.Path) -> dict[str, str]:
    """Construct clean subprocess env with all ablation toggles explicitly set or removed."""
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    for var in (DISABLE_STREAM_ENV, DISABLE_PREFLIGHT_ENV, DISABLE_RATIONAL_ENV):
        env.pop(var, None)
    env.update(mode.disable_env())
    env[PHASE_COUNTS_ENV] = str(phase_counts_path)
    return env


def verify_phase_counts_contract(mode: AblationMode, counts: dict[str, Any], module_count: int) -> None:
    """Assert that every ablation toggle actually fired as expected in `FABER_PHASE_COUNTS_PATH`."""
    preflight = counts["preflight"]["analyses"]
    prepare = counts["prepare"]["analyses"]
    hir_decodes = counts["decodes"]["hir_document_decodes"]
    hir_validations = counts["decodes"]["hir_artifact_validations"]
    peak_pending = counts["transport"]["peak_pending_document_bytes"]
    total_written = counts["transport"]["transport_bytes_written"]

    if preflight != 1:
        raise AssertionError(f"{mode.name}: expected preflight.analyses == 1, got {preflight}")
    expected_prepare = 0 if mode.preflight_reuse else 1
    if prepare != expected_prepare:
        raise AssertionError(
            f"{mode.name}: expected prepare.analyses == {expected_prepare}, got {prepare}"
        )

    expected_decodes = 0 if mode.typed_rational else module_count
    expected_validations = module_count if mode.typed_rational else 0
    if hir_decodes != expected_decodes:
        raise AssertionError(
            f"{mode.name}: expected hir_document_decodes == {expected_decodes}, got {hir_decodes}"
        )
    if hir_validations != expected_validations:
        raise AssertionError(
            f"{mode.name}: expected hir_artifact_validations == {expected_validations}, got {hir_validations}"
        )

    if module_count >= 4:
        if mode.stream_staging and peak_pending >= total_written:
            raise AssertionError(
                f"{mode.name}: streaming staging expected peak_pending ({peak_pending}) < total_written ({total_written})"
            )
        if not mode.stream_staging and peak_pending * 2 < total_written:
            raise AssertionError(
                f"{mode.name}: buffered staging expected peak_pending ({peak_pending}) near total_written ({total_written})"
            )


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


def capture_transport_sizes(
    faber_bin: str,
    raw_caps: dict[str, Any],
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    *,
    compact_hir: bool,
    timeout_s: float,
    max_rss_bytes: int,
    sample_ms: int,
    max_swap_delta_mib: float,
) -> dict[str, Any]:
    """Capture transport directory sizes (package.json + .fab docs) without affecting timed runs."""
    with tempfile.TemporaryDirectory(prefix="faber-b6-cap-") as tmp:
        root = pathlib.Path(tmp)
        capture_dir = root / "capture"
        home_dir = root / "home"
        emit_dir = home_dir / ".faber" / "emitters"
        emit_dir.mkdir(parents=True, exist_ok=True)
        caps = build_plugin_caps(raw_caps, compact_hir=compact_hir)
        caps_path = root / "caps.json"
        caps_path.write_text(json.dumps(caps), encoding="utf-8")
        shim = emit_dir / "faber-emit-wasm"
        shim.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_path}"\nelse\n  cp -R "$2" "{capture_dir}"\n  printf "\\0asm\\1\\0\\0\\0"\nfi\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        out_wasm = root / "out.wasm"
        cmd = [faber_bin, "emit", "--target", "wasm"]
        if vendor_home is not None:
            cmd.extend(["--library-home", str(vendor_home)])
        cmd.extend(["-o", str(out_wasm), str(consumer_dir)])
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
                f"transport capture (compact={compact_hir}) failed rc={metrics.returncode}: "
                f"{metrics.aborted_reason or 'unknown'}"
            )
        pkg_path = capture_dir / "package.json"
        pkg_bytes = pkg_path.stat().st_size
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        doc_count = 0
        total_doc_bytes = 0
        largest_bytes = 0
        entry_bytes = 0
        entry_source = pkg.get("entry")
        for mod in pkg["modules"]:
            size = (capture_dir / mod["document"]).stat().st_size
            doc_count += 1
            total_doc_bytes += size
            if size > largest_bytes:
                largest_bytes = size
            if mod.get("source") == entry_source:
                entry_bytes = size
        return {
            "compact_hir": compact_hir,
            "package_json_bytes": pkg_bytes,
            "document_count": doc_count,
            "total_document_bytes": total_doc_bytes,
            "total_transport_bytes": pkg_bytes + total_doc_bytes,
            "entry_document_bytes": entry_bytes,
            "largest_document_bytes": largest_bytes,
        }


def verify_refusal_parity(
    faber_bin: str,
    plugin_abs: pathlib.Path,
    raw_caps: dict[str, Any],
    modes: list[AblationMode],
) -> dict[str, Any]:
    """Verify identical refusal exit statuses and diagnostic codes across ablation modes."""
    results: dict[str, Any] = {"rational": {}, "schema_mismatch": {}}
    with tempfile.TemporaryDirectory(prefix="faber-b6-refusal-") as tmp:
        root = pathlib.Path(tmp)
        rat_pkg = root / "rat_pkg"
        (rat_pkg / "src").mkdir(parents=True)
        (rat_pkg / "faber.toml").write_text(
            '[package]\nname = "rat-check"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[locale]\nlocale = "en"\n',
            encoding="utf-8",
        )
        (rat_pkg / "src" / "helper.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            'fn private_tenth() → rational {\n    return 0.1\n}\n\n'
            '@ public\nfn half() → int {\n    return 1\n}\n',
            encoding="utf-8",
        )
        (rat_pkg / "src" / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            'import from "./helper" let h\n'
            'main {\n    let rational q ← 0.1\n    let int v ← h.half()\n}\n',
            encoding="utf-8",
        )

        # Rational refusal parity across all modes (compiler rejects rational before/during staging).
        for mode in modes:
            mode_home = root / f"home-rat-{mode.name}"
            setup_ablation_home(mode_home, plugin_abs, raw_caps, compact_hir=mode.compact_hir)
            pc_path = root / f"pc-rat-{mode.name}.json"
            env = make_mode_env(mode_home, mode, pc_path)
            out_dir = root / f"out-rat-{mode.name}"
            out_dir.mkdir()
            proc = subprocess.run(
                [faber_bin, "build", "--target", "wasm", "--out-dir", str(out_dir), str(rat_pkg)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            results["rational"][mode.name] = {
                "exit_code": proc.returncode,
                "stderr_excerpt": proc.stderr.strip().splitlines()[0] if proc.stderr.strip() else "",
            }
            if proc.returncode == 0:
                raise AssertionError(f"rational refusal failed to reject under {mode.name}")
            if "rational" not in proc.stderr.lower():
                raise AssertionError(
                    f"rational refusal under {mode.name} failed for unexpected reason: {proc.stderr.strip()!r}"
                )

        baseline_rat = results["rational"][modes[0].name]
        for mode in modes[1:]:
            if results["rational"][mode.name] != baseline_rat:
                raise AssertionError(
                    f"rational refusal diverged between {modes[0].name} ({baseline_rat}) and "
                    f"{mode.name} ({results['rational'][mode.name]})"
                )

        # Schema mismatch refusal parity across all modes (hir schema - 1).
        cur_schema = int(raw_caps["schema_versions"]["hir"])
        ok_pkg = root / "ok_pkg"
        (ok_pkg / "src").mkdir(parents=True)
        (ok_pkg / "faber.toml").write_text(
            '[package]\nname = "schema-check"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[locale]\nlocale = "en"\n',
            encoding="utf-8",
        )
        (ok_pkg / "src" / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int x ← 42\n}\n',
            encoding="utf-8",
        )
        for mode in modes:
            mode_home = root / f"home-schema-{mode.name}"
            setup_ablation_home(
                mode_home,
                plugin_abs,
                raw_caps,
                compact_hir=mode.compact_hir,
                schema_override=cur_schema - 1,
            )
            pc_path = root / f"pc-schema-{mode.name}.json"
            env = make_mode_env(mode_home, mode, pc_path)
            out_dir = root / f"out-schema-{mode.name}"
            out_dir.mkdir()
            proc = subprocess.run(
                [faber_bin, "build", "--target", "wasm", "--out-dir", str(out_dir), str(ok_pkg)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            results["schema_mismatch"][mode.name] = {
                "exit_code": proc.returncode,
                "stderr_excerpt": proc.stderr.strip().splitlines()[0] if proc.stderr.strip() else "",
            }
            if proc.returncode == 0:
                raise AssertionError(f"schema mismatch failed to reject under {mode.name}")

        baseline_schema = results["schema_mismatch"][modes[0].name]
        for mode in modes[1:]:
            if results["schema_mismatch"][mode.name] != baseline_schema:
                raise AssertionError(
                    f"schema mismatch refusal diverged between {modes[0].name} ({baseline_schema}) and "
                    f"{mode.name} ({results['schema_mismatch'][mode.name]})"
                )
    return results


def _run_target_ablation(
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
    modes: list[AblationMode],
    repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float,
    timeout_s: float,
    skip_transport: bool,
    skip_runtime: bool,
    expected_checksum: int | None = None,
    expected_answers: dict[str, str] | None = None,
) -> dict[str, Any]:
    print(f"\n=== TARGET {target_name} ({target_kind}, {expected_modules} modules, {repeats} interleaved repeats) ===", flush=True)
    entry: dict[str, Any] = {
        "name": target_name,
        "kind": target_kind,
        "modules": expected_modules,
        "transport": {},
        "modes": {},
        "parity": {},
    }

    if not skip_transport:
        for compact in (False, True):
            label = "compact" if compact else "pretty"
            tinfo = capture_transport_sizes(
                faber_path,
                raw_caps,
                vendor_home,
                consumer_dir,
                compact_hir=compact,
                timeout_s=timeout_s,
                max_rss_bytes=max_rss_bytes,
                sample_ms=sample_ms,
                max_swap_delta_mib=max_swap_delta_mib,
            )
            entry["transport"][label] = tinfo
            print(
                f"  [transport:{label}] docs={tinfo['document_count']} "
                f"doc_bytes={tinfo['total_document_bytes']:,} "
                f"pkg_json={tinfo['package_json_bytes']:,} "
                f"total={tinfo['total_transport_bytes']:,} "
                f"largest={tinfo['largest_document_bytes']:,}",
                flush=True,
            )

    with tempfile.TemporaryDirectory(prefix=f"faber-b6-{target_name.replace('/', '_')}-") as work_tmp:
        work = pathlib.Path(work_tmp)
        mode_homes: dict[str, pathlib.Path] = {}
        for mode in modes:
            home_dir = work / f"home-{mode.name}"
            setup_ablation_home(home_dir, plugin_path, raw_caps, compact_hir=mode.compact_hir)
            mode_homes[mode.name] = home_dir

        raw_runs: dict[str, list[dict[str, Any]]] = {m.name: [] for m in modes}
        wasm_digests: dict[str, set[str]] = {m.name: set() for m in modes}
        wasm_sizes: dict[str, set[int]] = {m.name: set() for m in modes}
        saved_wasm: dict[str, pathlib.Path] = {}
        phase_samples: dict[str, dict[str, Any]] = {}

        schedule = interleaved_schedule(modes, repeats)
        for rep, mode in schedule:
            out_dir = work / f"out-{mode.name}-r{rep}"
            out_dir.mkdir(parents=True)
            pc_path = work / f"pc-{mode.name}-r{rep}.json"
            env = make_mode_env(mode_homes[mode.name], mode, pc_path)
            cmd = [faber_path, "build", "--target", "wasm", "--out-dir", str(out_dir)]
            if vendor_home is not None:
                cmd.extend(["--library-home", str(vendor_home)])
            cmd.append(str(consumer_dir))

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
            verify_phase_counts_contract(mode, counts, expected_modules)
            if mode.name not in phase_samples:
                phase_samples[mode.name] = counts

            assert metrics.wasm_sha256 is not None and metrics.wasm_bytes is not None
            wasm_digests[mode.name].add(metrics.wasm_sha256)
            wasm_sizes[mode.name].add(metrics.wasm_bytes)
            if mode.name not in saved_wasm:
                found = sorted(out_dir.glob("*.wasm"))
                saved_wasm[mode.name] = found[0]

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
                }
            )
            print(
                f"  r{rep} [{mode.name:12s}] wall={metrics.elapsed_s:.3f}s "
                f"par={metrics.parent_peak_rss_bytes / base.MIB:.1f}MiB "
                f"ch={metrics.child_peak_rss_bytes / base.MIB:.1f}MiB "
                f"conc={metrics.concurrent_peak_rss_bytes / base.MIB:.1f}MiB "
                f"swap={metrics.swap_delta_mib:+.1f}MiB "
                f"sha={metrics.wasm_sha256[:12]}",
                flush=True,
            )

        all_digests: set[str] = set()
        for mode in modes:
            if len(wasm_digests[mode.name]) != 1:
                raise AssertionError(f"{target_name} [{mode.name}] produced nondeterministic wasm: {wasm_digests[mode.name]}")
            all_digests.update(wasm_digests[mode.name])
            runs = raw_runs[mode.name]
            elapsed_vals = [r["elapsed_s"] for r in runs]
            conc_vals = [r["concurrent_peak_rss_mib"] for r in runs]
            par_vals = [r["parent_peak_rss_mib"] for r in runs]
            ch_vals = [r["child_peak_rss_mib"] for r in runs]
            swap_deltas = [r["swap_delta_mib"] for r in runs]
            swap_peaks = [r["swap_peak_delta_mib"] for r in runs]
            runtime_ok = None
            if not skip_runtime and expected_checksum is not None and expected_answers is not None:
                base.verify_wasm_runtime(
                    node_path,
                    saved_wasm[mode.name],
                    expected_checksum,
                    expected_answers,
                )
                runtime_ok = True
            pc = phase_samples[mode.name]
            entry["modes"][mode.name] = {
                "label": mode.label,
                "runs": runs,
                "elapsed_s": _stats_summary(elapsed_vals),
                "parent_peak_rss_mib": _stats_summary(par_vals),
                "child_peak_rss_mib": _stats_summary(ch_vals),
                "concurrent_peak_rss_mib": _stats_summary(conc_vals),
                "swap_delta_mib_max": max(swap_deltas),
                "swap_peak_delta_mib_max": max(swap_peaks),
                "wasm_bytes": next(iter(wasm_sizes[mode.name])),
                "wasm_sha256": next(iter(wasm_digests[mode.name])),
                "runtime_verified": runtime_ok,
                "phase_counts": {
                    "preflight_analyses": pc["preflight"]["analyses"],
                    "prepare_analyses": pc["prepare"]["analyses"],
                    "hir_snapshots_encoded": pc["prepare"]["hir_snapshots_encoded"],
                    "hir_provider_snapshots_encoded": pc["prepare"]["hir_provider_snapshots_encoded"],
                    "hir_omitted_local_edges": pc["prepare"]["hir_omitted_local_edges"],
                    "hir_document_decodes": pc["decodes"]["hir_document_decodes"],
                    "hir_artifact_validations": pc["decodes"]["hir_artifact_validations"],
                    "rational_type_table_decodes": pc["decodes"]["rational_type_table_decodes"],
                    "transport_bytes_written": pc["transport"]["transport_bytes_written"],
                    "peak_pending_document_bytes": pc["transport"]["peak_pending_document_bytes"],
                    "document_writes": pc["transport"]["document_writes"],
                    "manifest_writes": pc["transport"]["manifest_writes"],
                    "plugin_capability_probes": pc["plugin"]["capability_probes"],
                    "plugin_launches": pc["plugin"]["launches"],
                },
            }

        entry["parity"] = {
            "all_modes_byte_identical": len(all_digests) == 1,
            "unique_sha256": sorted(all_digests),
            "runtime_verified": (not skip_runtime and expected_checksum is not None and expected_answers is not None),
        }
        if len(all_digests) != 1:
            raise AssertionError(f"{target_name}: wasm SHA-256 diverged across modes: {all_digests}")
        print(f"  [PARITY] all {len(modes)} modes byte-identical ({next(iter(all_digests))[:12]})", flush=True)
    return entry


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Cold-Build Ablation Summary (B2-B5, #321)")
    lines.append("")
    for target in report["targets"]:
        lines.append(f"## {target['name']} ({target['modules']} modules)")
        lines.append("")
        t_pretty = target["transport"].get("pretty")
        t_compact = target["transport"].get("compact")
        if t_pretty and t_compact:
            lines.append(
                f"- Transport pretty: `{t_pretty['total_transport_bytes']:,}` B "
                f"(docs `{t_pretty['total_document_bytes']:,}` B + package.json `{t_pretty['package_json_bytes']:,}` B)"
            )
            ratio = t_compact["total_transport_bytes"] / max(1, t_pretty["total_transport_bytes"])
            lines.append(
                f"- Transport compact: `{t_compact['total_transport_bytes']:,}` B "
                f"({ratio * 100:.1f}% of pretty; docs `{t_compact['total_document_bytes']:,}` B + "
                f"package.json `{t_compact['package_json_bytes']:,}` B)"
            )
            if target["name"].startswith("m80"):
                ok = t_compact["total_transport_bytes"] <= M80_COMPACT_TARGET_BYTES
                lines.append(
                    f"- m80 compact <= 65 MB target: **{'PASS' if ok else 'FAIL'}** "
                    f"({t_compact['total_transport_bytes'] / 1e6:.2f} MB)"
                )
            lines.append("")
        lines.append(
            "| Mode | Raw wall (s) | Median wall (s) | Delta vs base | "
            "Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Max swap Δ (MiB) | "
            "Analyses (pre/prep) | Decodes/Val | Peak pending (B) | Transport (B) |"
        )
        lines.append(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |"
        )
        base_med = target["modes"]["baseline"]["elapsed_s"]["median"]
        for mode_name, info in target["modes"].items():
            med = info["elapsed_s"]["median"]
            if mode_name == "baseline" or not base_med:
                delta = "—"
            else:
                diff = med - base_med
                pct = (diff / base_med) * 100.0
                delta = f"{diff:+.3f}s ({pct:+.1f}%)"
            raw_str = ", ".join(f"{v:.3f}" for v in info["elapsed_s"]["values"])
            pc = info["phase_counts"]
            lines.append(
                f"| `{info['label']}` | {raw_str} | {med:.3f} | {delta} | "
                f"{info['parent_peak_rss_mib']['median']:.1f} | "
                f"{info['child_peak_rss_mib']['median']:.1f} | "
                f"{info['concurrent_peak_rss_mib']['median']:.1f} | "
                f"{info['swap_peak_delta_mib_max']:+.1f} | "
                f"{pc['preflight_analyses']}/{pc['prepare_analyses']} | "
                f"{pc['hir_document_decodes']}/{pc['hir_artifact_validations']} | "
                f"{pc['peak_pending_document_bytes']:,} | "
                f"{pc['transport_bytes_written']:,} |"
            )
        lines.append("")
        lines.append(
            f"- Parity: `all_modes_byte_identical={target['parity']['all_modes_byte_identical']}`, "
            f"`sha256={target['parity']['unique_sha256'][0]}`, "
            f"`runtime_verified={target['parity']['runtime_verified']}`"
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
    parser.add_argument("--repeats", type=int, default=5, help="Interleaved repeats per mode")
    parser.add_argument("--sample-ms", type=int, default=15, help="PGID RSS polling interval (ms)")
    parser.add_argument("--max-rss-gib", type=float, default=7.0, help="Concurrent PGID RSS abort cap (GiB)")
    parser.add_argument("--max-swap-delta-mib", type=float, default=256.0, help="Swap growth abort cap (MiB)")
    parser.add_argument("--timeout-s", type=float, default=180.0, help="Per-invocation timeout (s)")
    parser.add_argument("--skip-transport", action="store_true", help="Skip separate transport size capture")
    parser.add_argument("--skip-runtime", action="store_true", help="Skip Node runtime execution verification")
    parser.add_argument("--skip-refusals", action="store_true", help="Skip rational/schema refusal parity checks")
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
    if raw_caps.get("package_omit_local_providers") is not True:
        raise RuntimeError(f"plugin must advertise package_omit_local_providers: true; got {raw_caps}")
    max_rss_bytes = int(args.max_rss_gib * base.GIB)
    modes = list(ABLATION_MODES)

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
        "max_rss_gib": args.max_rss_gib,
        "max_swap_delta_mib": args.max_swap_delta_mib,
        "sample_ms": args.sample_ms,
        "targets": [],
        "refusals": None,
    }

    profile_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for pname in profile_names:
        profile = base.NAMED_PROFILES[pname]
        with tempfile.TemporaryDirectory(prefix=f"faber-b6-fix-{pname}-") as fix_tmp:
            vendor_home, consumer_dir, fstats = base.build_diamond_fixture(pathlib.Path(fix_tmp), profile)
            entry = _run_target_ablation(
                target_name=profile.label,
                target_kind="diamond",
                faber_path=faber_path,
                plugin_path=plugin_path,
                raw_caps=raw_caps,
                node_path=node_path,
                vendor_home=vendor_home,
                consumer_dir=consumer_dir,
                expected_modules=fstats.local_modules,
                modes=modes,
                repeats=args.repeats,
                sample_ms=args.sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=args.max_swap_delta_mib,
                timeout_s=args.timeout_s,
                skip_transport=args.skip_transport,
                skip_runtime=args.skip_runtime,
                expected_checksum=fstats.expected_checksum,
                expected_answers=fstats.expected_answers,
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
        entry = _run_target_ablation(
            target_name=label,
            target_kind="real_package",
            faber_path=faber_path,
            plugin_path=plugin_path,
            raw_caps=raw_caps,
            node_path=node_path,
            vendor_home=None,
            consumer_dir=pkg_path,
            expected_modules=mod_count,
            modes=modes,
            repeats=args.repeats,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            skip_transport=args.skip_transport,
            skip_runtime=True,
        )
        report["targets"].append(entry)

    if not args.skip_refusals:
        print("\n=== REFUSAL PARITY ===", flush=True)
        report["refusals"] = verify_refusal_parity(faber_path, plugin_path, raw_caps, modes)
        print("  [REFUSALS] rational + schema_mismatch parity verified across all 6 modes", flush=True)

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
