#!/usr/bin/env python3
"""Core opt-in IR cache support matrix & evidence harness (J4, #365 / #297).

Reuses the existing IR cache benchmark and verification helpers:
  - `bench_package_hir_scale.py` (diamond fixtures, PGID RSS/swap polling, Node verifier)
  - `bench_package_cache_matrix.py` (summary stats, real package metadata helpers)
  - `verify_noop_milestone_d5.py` (store snapshots, warm invariants, isolated HOME setup)
  - `oracle_clean_vs_reuse.py` (diagnostic normalization)
  - `provider_mutation_matrix.py` (profile parsing, host HIR schema detection)

Measures:
  1. Matched end-to-end incremental matrix on release `faber` + in-tree `emitters/wasm`:
     clean, cold, warm_noop, leaf_body_edit (F2), mid_helper_edit (F6), root_edit (F6),
     interface_signature_edit, and external_edit, with phase counts, median wall time,
     concurrent PGID peak RSS, swap delta, store bytes, `.wasm` SHA-256 parity, source
     immutability, and Node runtime verification.
  2. Explicit command x tier support matrix probes across `check`, `test`, `emit`, and
     `build` (`wasm`, `clif`, standalone, package, old plugin, bypass, schema mismatch,
     corrupt blob, warning-bearing build, and signed input trailer).
  3. `#298` closures and `#299` wide-integer (`i128` / `i256` / `i512` / `wide_when_join`)
     fixtures in both multi-module cached package and standalone modes.

All execution uses isolated temporary `HOME` directories so `~/.faber/` is never touched.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_cache_matrix as matrix  # noqa: E402
import bench_package_hir_scale as base  # noqa: E402
import oracle_clean_vs_reuse as oracle  # noqa: E402
import provider_mutation_matrix as pmm  # noqa: E402
import verify_noop_milestone_d5 as d5  # noqa: E402

SCHEMA_VERSION = 1
CACHE_REL_ROOT = d5.CACHE_REL_ROOT
PHASE_COUNTS_ENV = d5.PHASE_COUNTS_ENV

DEFAULT_PROFILES = "2:2:16,m8,m12,m36"
DEFAULT_REPEATS = 3
DEFAULT_MAX_SWAP_DELTA_MIB = 256.0
INCREMENTAL_SCENARIOS = (
    "clean",
    "cold",
    "warm_noop",
    "leaf_body_edit",
    "mid_helper_edit",
    "root_edit",
    "interface_signature_edit",
    "external_edit",
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in test_verify_core_support_matrix_j4.py)
# ---------------------------------------------------------------------------


def snapshot_source_hashes(roots: list[pathlib.Path]) -> dict[str, str]:
    """Compute SHA-256 digests of every `.fab` file under `roots` (excluding `target/`)."""
    hashes: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        root_name = root.name
        if root.is_file():
            hashes[root_name] = hashlib.sha256(root.read_bytes()).hexdigest()
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "target")
            dp = pathlib.Path(dirpath)
            for name in sorted(filenames):
                if not name.endswith(".fab"):
                    continue
                fp = dp / name
                rel = fp.relative_to(root).as_posix()
                hashes[f"{root_name}/{rel}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def verify_sources_unchanged(
    before: dict[str, str],
    after: dict[str, str],
) -> tuple[bool, list[str]]:
    """Verify no `.fab` source file was created, deleted, or modified."""
    diffs: list[str] = []
    for key in sorted(set(before) - set(after)):
        diffs.append(f"removed: {key}")
    for key in sorted(set(after) - set(before)):
        diffs.append(f"added: {key}")
    for key in sorted(set(before) & set(after)):
        if before[key] != after[key]:
            diffs.append(f"modified: {key} ({before[key][:12]} -> {after[key][:12]})")
    return (not diffs, diffs)


def evaluate_scenario_invariants(
    scenario: str,
    phase_counts: dict[str, Any],
    store_delta: dict[str, Any],
    *,
    expected_modules: int,
    expected_wasm_sha256: str | None,
    actual_wasm_sha256: str | None,
    returncode: int,
    expected_returncode: int = 0,
    sources_unchanged: bool = True,
) -> dict[str, bool]:
    """Validate strict per-scenario phase-count, parity, and immutability contracts."""
    pre = phase_counts.get("preflight", {})
    prep = phase_counts.get("prepare", {})
    dec = phase_counts.get("decodes", {})
    ic = phase_counts.get("ir_cache", {})

    if scenario == "warm_noop":
        checks = d5.evaluate_warm_noop_invariants(
            phase_counts,
            store_delta,
            expected_modules=expected_modules,
            expected_wasm_sha256=expected_wasm_sha256 or "",
            actual_wasm_sha256=actual_wasm_sha256,
            expect_persisted_write=True,
        )
        checks["sources_unchanged"] = sources_unchanged
        checks["returncode_matches"] = returncode == expected_returncode
        return checks

    checks: dict[str, bool] = {
        "returncode_matches": returncode == expected_returncode,
        "sources_unchanged": sources_unchanged,
    }
    if expected_returncode == 0:
        checks["wasm_sha256_matches_clean"] = (
            expected_wasm_sha256 is not None
            and actual_wasm_sha256 is not None
            and actual_wasm_sha256 == expected_wasm_sha256
        )

    if scenario == "clean":
        checks["cache_disabled"] = ic.get("enabled") is False
        checks["no_store_created"] = store_delta.get("store_total_bytes_after") == 0
        checks["full_preflight_analysis"] = (
            pre.get("analyses") == 1 and pre.get("modules_analyzed") == expected_modules
        )
    elif scenario == "cold":
        checks["cache_enabled"] = ic.get("enabled") is True
        checks["exact_miss"] = ic.get("exact_hits") == 0
        checks["published_generation"] = ic.get("generations_published") == 1
        checks["full_analysis_and_encode"] = (
            pre.get("modules_analyzed") == expected_modules
            and prep.get("hir_snapshots_encoded") == expected_modules
        )
        checks["zero_lingering_pins"] = store_delta.get("pins_after") == 0
    elif scenario == "bypass":
        checks["bypass_miss_reason"] = ic.get("last_miss_reason") == "bypassed"
        checks["zero_exact_hits"] = ic.get("exact_hits") == 0
        checks["zero_generations_published"] = ic.get("generations_published") == 0
        checks["full_preflight_analysis"] = (
            pre.get("analyses") == 1 and pre.get("modules_analyzed") == expected_modules
        )
    elif scenario == "leaf_body_edit":
        checks["analyzed_one"] = pre.get("modules_analyzed") == 1
        checks["skipped_rest"] = pre.get("modules_skipped_frontend") == expected_modules - 1
        checks["zero_lazy_reloads"] = pre.get("modules_reloaded_lazy") == 0
        checks["zero_lazy_fallbacks"] = pre.get("lazy_reload_fallbacks") == 0
        checks["zero_hir_decodes"] = dec.get("hir_document_decodes") == 0
        checks["encoded_one"] = prep.get("hir_snapshots_encoded") == 1
        checks["reused_rest"] = ic.get("transport_modules_reused") == expected_modules - 1
        checks["zero_lingering_pins"] = store_delta.get("pins_after") == 0
    elif scenario == "mid_helper_edit":
        checks["analyzed_one"] = pre.get("modules_analyzed") == 1
        checks["reloaded_one_leaf"] = pre.get("modules_reloaded_lazy") == 1
        checks["skipped_rest"] = pre.get("modules_skipped_frontend") == expected_modules - 2
        checks["zero_lazy_fallbacks"] = pre.get("lazy_reload_fallbacks") == 0
        checks["decoded_one"] = dec.get("hir_document_decodes") == 1
        checks["encoded_one"] = prep.get("hir_snapshots_encoded") == 1
        checks["reused_rest"] = ic.get("transport_modules_reused") == expected_modules - 1
        checks["zero_lingering_pins"] = store_delta.get("pins_after") == 0
    elif scenario == "root_edit":
        checks["analyzed_one"] = pre.get("modules_analyzed") == 1
        checks["reloaded_all_deps"] = pre.get("modules_reloaded_lazy") == expected_modules - 1
        checks["skipped_zero"] = pre.get("modules_skipped_frontend") == 0
        checks["zero_lazy_fallbacks"] = pre.get("lazy_reload_fallbacks") == 0
        checks["decoded_all_deps"] = dec.get("hir_document_decodes") == expected_modules - 1
        checks["encoded_one"] = prep.get("hir_snapshots_encoded") == 1
        checks["reused_rest"] = ic.get("transport_modules_reused") == expected_modules - 1
        checks["zero_lingering_pins"] = store_delta.get("pins_after") == 0
    elif scenario == "interface_signature_edit":
        checks["zero_frontend_skips"] = pre.get("modules_skipped_frontend") == 0
        checks["zero_lazy_reloads"] = pre.get("modules_reloaded_lazy") == 0
        checks["zero_exact_hits"] = ic.get("exact_hits") == 0
    elif scenario == "external_edit":
        checks["zero_frontend_skips"] = pre.get("modules_skipped_frontend") == 0
        checks["zero_lazy_reloads"] = pre.get("modules_reloaded_lazy") == 0
        checks["zero_exact_hits"] = ic.get("exact_hits") == 0
        checks["full_analysis_all_modules"] = pre.get("modules_analyzed") == expected_modules
        encoded = int(prep.get("hir_snapshots_encoded") or 0)
        reused = int(ic.get("transport_modules_reused") or 0)
        checks["encoded_plus_reused_equals_modules"] = (
            encoded > 0 and encoded + reused == expected_modules
        )
        checks["zero_lingering_pins"] = store_delta.get("pins_after") == 0
    else:
        raise ValueError(f"unknown scenario: {scenario!r}")

    return checks


def _mib(bytes_val: float | int) -> float:
    return float(bytes_val) / (1024.0 * 1024.0)


def summarize_scenario_runs(scenario: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize repeated runs for one `(target, scenario)` cell."""
    if not runs:
        return {"scenario": scenario, "count": 0}
    elapsed = [float(r["metrics"]["elapsed_s"]) for r in runs]
    peak_mib = [_mib(r["metrics"]["concurrent_peak_rss_bytes"]) for r in runs]
    parent_mib = [_mib(r["metrics"]["concurrent_peak_parent_rss_bytes"]) for r in runs]
    child_mib = [_mib(r["metrics"]["concurrent_peak_child_rss_bytes"]) for r in runs]
    swap_mib = [float(r["metrics"]["swap_delta_mib"]) for r in runs]
    store_bytes = [int(r["store_delta"]["store_total_bytes_after"]) for r in runs]
    shas = [r["wasm_sha256"] for r in runs if r["wasm_sha256"] is not None]
    last = runs[-1]
    return {
        "scenario": scenario,
        "count": len(runs),
        "all_invariants_passed": all(all(r["invariants"].values()) for r in runs),
        "all_runtime_verified": all(bool(r.get("runtime_verified")) for r in runs),
        "elapsed_s": matrix._stats_summary(elapsed),
        "concurrent_peak_rss_mib": matrix._stats_summary(peak_mib),
        "parent_peak_rss_mib": matrix._stats_summary(parent_mib),
        "child_peak_rss_mib": matrix._stats_summary(child_mib),
        "swap_delta_mib": matrix._stats_summary(swap_mib),
        "store_total_bytes_after": last["store_delta"]["store_total_bytes_after"],
        "store_total_bytes_max": max(store_bytes),
        "wasm_bytes": last["wasm_bytes"],
        "wasm_sha256": last["wasm_sha256"],
        "wasm_sha256_consistent": (len(set(shas)) == 1) if shas else False,
        "sample_returncode": last["metrics"]["returncode"],
        "sample_phase_counts": last["phase_counts"],
        "sample_store_delta": last["store_delta"],
    }


def extract_phase_table_row(summary: dict[str, Any]) -> dict[str, Any]:
    """Extract the compact phase-counter and resource fields for markdown reporting."""
    pc = summary.get("sample_phase_counts", {})
    pre = pc.get("preflight", {})
    prep = pc.get("prepare", {})
    dec = pc.get("decodes", {})
    tr = pc.get("transport", {})
    ic = pc.get("ir_cache", {})
    return {
        "scenario": summary["scenario"],
        "median_s": summary["elapsed_s"]["median"],
        "min_s": summary["elapsed_s"]["min"],
        "max_s": summary["elapsed_s"]["max"],
        "peak_rss_mib": summary["concurrent_peak_rss_mib"]["median"],
        "parent_rss_mib": summary["parent_peak_rss_mib"]["median"],
        "child_rss_mib": summary["child_peak_rss_mib"]["median"],
        "swap_delta_max_mib": summary["swap_delta_mib"]["max"],
        "modules_analyzed": pre.get("modules_analyzed", 0),
        "modules_skipped_frontend": pre.get("modules_skipped_frontend", 0),
        "modules_reloaded_lazy": pre.get("modules_reloaded_lazy", 0),
        "lazy_reload_fallbacks": pre.get("lazy_reload_fallbacks", 0),
        "hir_document_decodes": dec.get("hir_document_decodes", 0),
        "hir_snapshots_encoded": prep.get("hir_snapshots_encoded", 0),
        "exact_hits": ic.get("exact_hits", 0),
        "transport_modules_reused": ic.get("transport_modules_reused", 0),
        "generations_published": ic.get("generations_published", 0),
        "blobs_written": ic.get("blobs_written", 0),
        "blobs_deduped": ic.get("blobs_deduped", 0),
        "transport_bytes": tr.get("transport_bytes_written", 0),
        "store_bytes": summary["store_total_bytes_after"],
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render concise markdown tables summarizing support probes, benchmarks, and fixtures."""
    lines: list[str] = [
        "# IR Cache J4 Harness Output",
        "",
        f"- Git revision: `{report['git']['commit'][:8]}` (dirty={report['git']['dirty']})",
        f"- Compiler: `{report['tools']['faber_version']}` (SHA-256 `{report['tools']['faber_sha256_short']}`)",
        f"- Plugin: `emitters/wasm` (SHA-256 `{report['tools']['plugin_sha256_short']}`)",
        f"- HIR schema: `{report['tools']['host_hir_schema']}`",
        f"- Host: `{report['host']['os']}` ({report['host']['arch']}, {report['host'].get('cpu', 'unknown')}, {report['host'].get('ram_gib', '?')} GiB RAM)",
        f"- Overall passed: `{report['passed']}`",
        "",
        "## Command × Tier Support Probes",
        "",
        "| Case | Command | Target / Mode | Support | Cache Hit | Store Created | Exit | Sources Unchanged | Notes |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for row in report.get("command_probes", []):
        lines.append(
            f"| `{row['case']}` | `{row['command']}` | {row['mode']} | **{row['support']}** "
            f"| {row['cache_hit']} | {row['store_created']} | `{row['returncode']}` "
            f"| {row['sources_unchanged']} | {row['detail']} |"
        )

    for target in report.get("incremental_matrix", []):
        lines.extend([
            "",
            f"## Incremental Matrix: `{target['label']}` ({target['expected_modules']} modules, repeats={target['repeats']})",
            "",
            "| Scenario | Med (s) | Raw (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | Analyzed | Skipped | Reloaded | Encoded | Decodes | Reused | Store (B) |",
            "| --- | ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for sc in INCREMENTAL_SCENARIOS:
            summary = target["summary"].get(sc)
            if not summary or summary.get("count", 0) == 0:
                continue
            r = extract_phase_table_row(summary)
            raw = ", ".join(f"{v:.3f}" for v in summary["elapsed_s"]["values"])
            lines.append(
                f"| `{sc}` | {r['median_s']:.3f} | {raw} | {r['peak_rss_mib']:.1f} "
                f"| {r['parent_rss_mib']:.1f} / {r['child_rss_mib']:.1f} | {r['swap_delta_max_mib']:+.1f} "
                f"| {r['modules_analyzed']} | {r['modules_skipped_frontend']} | {r['modules_reloaded_lazy']} "
                f"| {r['hir_snapshots_encoded']} | {r['hir_document_decodes']} | {r['transport_modules_reused']} "
                f"| {r['store_bytes']:,} |"
            )

    if report.get("real_packages"):
        lines.extend([
            "",
            "## Real Package Results",
            "",
            "| Package | Mode | Med (s) | Peak RSS (MiB) | Swap Δ (MiB) | Analyzed | Encoded | Hits | Store (B) | `.wasm` SHA-256 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for pkg in report["real_packages"]:
            for mode in ("clean", "cold", "warm_noop", "bypass"):
                summary = pkg["summary"].get(mode)
                if not summary:
                    continue
                r = extract_phase_table_row(summary)
                sha_short = (summary.get("wasm_sha256") or "")[:12]
                lines.append(
                    f"| `{pkg['label']}` | `{mode}` | {r['median_s']:.3f} | {r['peak_rss_mib']:.1f} "
                    f"| {r['swap_delta_max_mib']:+.1f} | {r['modules_analyzed']} | {r['hir_snapshots_encoded']} "
                    f"| {r['exact_hits']} | {r['store_bytes']:,} | `{sha_short}` |"
                )

    if report.get("feature_fixtures"):
        lines.extend([
            "",
            "## Feature Fixtures (#298 Closures & #299 Wide Integers)",
            "",
            "| Fixture | Mode | Exit | Analyzed | Skipped | Encoded | Hits | Reused | Store (B) | Parity | Runtime | Notes |",
            "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |",
        ])
        for fx in report["feature_fixtures"]:
            lines.append(
                f"| `{fx['fixture']}` | `{fx['mode']}` | `{fx['returncode']}` "
                f"| {fx['modules_analyzed']} | {fx['modules_skipped_frontend']} "
                f"| {fx['hir_snapshots_encoded']} | {fx['exact_hits']} | {fx['transport_modules_reused']} "
                f"| {fx['store_bytes']:,} | {fx['parity_ok']} | {fx['runtime_ok']} | {fx['detail']} |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Low-level command execution helpers
# ---------------------------------------------------------------------------


def _run_cmd_with_accounting(
    *,
    cmd: list[str],
    base_env: dict[str, str],
    cache_env: dict[str, str],
    package_dir: pathlib.Path,
    source_roots: list[pathlib.Path],
    out_dir: pathlib.Path | None,
    repeat: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> dict[str, Any]:
    run_env = dict(base_env)
    no_ir_cache = bool(cache_env.get("__no_ir_cache"))
    for k, v in cache_env.items():
        if k != "__no_ir_cache":
            run_env[k] = v
    if no_ir_cache and "--no-ir-cache" not in cmd:
        cmd = [*cmd, "--no-ir-cache"]

    before_src = snapshot_source_hashes(source_roots)
    before_store = d5.snapshot_cache_store(package_dir)

    with tempfile.TemporaryDirectory(prefix="faber-j4-counts-") as tmp:
        counts_path = pathlib.Path(tmp) / "counts.json"
        run_env[PHASE_COUNTS_ENV] = str(counts_path)
        res = base._run_with_pgid_sampling(
            cmd,
            run_env,
            repeat=repeat,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            timeout_s=timeout_s,
            out_dir=out_dir or pathlib.Path(tmp),
            max_swap_delta_mib=max_swap_delta_mib,
            capture_stdio=True,
        )
        assert isinstance(res, tuple)
        metrics, stdout, stderr = res
        phase_counts = (
            json.loads(counts_path.read_text(encoding="utf-8"))
            if counts_path.is_file()
            else {}
        )

    after_store = d5.snapshot_cache_store(package_dir)
    after_src = snapshot_source_hashes(source_roots)
    sources_ok, source_diffs = verify_sources_unchanged(before_src, after_src)
    store_delta = d5.diff_store_snapshots(before_store, after_store)

    wasm_path: pathlib.Path | None = None
    wasm_bytes: int | None = None
    wasm_sha256: str | None = None
    if out_dir is not None and out_dir.is_dir():
        wasm_files = sorted(out_dir.glob("*.wasm"))
        if wasm_files:
            wasm_path = wasm_files[0]
            wasm_bytes = wasm_path.stat().st_size
            wasm_sha256 = hashlib.sha256(wasm_path.read_bytes()).hexdigest()

    return {
        "metrics": dataclasses.asdict(metrics),
        "stdout": stdout,
        "stderr": stderr,
        "phase_counts": phase_counts,
        "store_delta": store_delta,
        "sources_unchanged": sources_ok,
        "source_diffs": source_diffs,
        "wasm_path": str(wasm_path) if wasm_path is not None else None,
        "wasm_bytes": wasm_bytes,
        "wasm_sha256": wasm_sha256,
    }


def _verify_wasm_stdout(node_path: str, wasm_path: pathlib.Path) -> str:
    host_uri = (base.RUNTIME_DIR / "host.mjs").as_uri()
    script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_uri)};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const inst = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
(inst.exports.incipit ?? inst.exports.main)();
console.log(JSON.stringify({{ lines }}));
"""
    r = subprocess.run(
        [node_path, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"node runtime failed: {r.stderr}\n{r.stdout}")
    payload = json.loads(r.stdout)
    lines = payload["lines"]
    return "\n".join(lines) if len(lines) > 1 else "".join(lines)


def _apply_edit(path: pathlib.Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"pattern {old!r} not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Matched incremental matrix on synthetic diamonds
# ---------------------------------------------------------------------------


def run_incremental_matrix_for_profile(
    *,
    profile: base.Profile,
    complexity_budget: int | None,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> dict[str, Any]:
    label = matrix._profile_key(profile)
    print(f"\n[INCREMENTAL] {label} (repeats={repeats}, budget={complexity_budget})", flush=True)
    by_scenario: dict[str, list[dict[str, Any]]] = {s: [] for s in INCREMENTAL_SCENARIOS}
    failures: list[str] = []
    expected_modules = 0

    with tempfile.TemporaryDirectory(prefix=f"faber-j4-inc-{label}-") as tmp:
        work_root = pathlib.Path(tmp)
        home_dir = work_root / "home"
        env = d5._setup_plugin_home(home_dir, plugin_path)
        out_dir = work_root / "out"
        ref_out = work_root / "ref-out"

        # Build a clean template once; copy per scenario-step so every edit starts cleanly.
        tmpl_vendor, tmpl_pkg, fstats = base.build_diamond_fixture(work_root / "template", profile)
        if complexity_budget is not None:
            d5._apply_complexity_budget_override(tmpl_pkg, complexity_budget)
        expected_modules = fstats.local_modules

        def _make_fresh_copy(tag: str) -> tuple[pathlib.Path, pathlib.Path]:
            sub = work_root / tag
            if sub.exists():
                shutil.rmtree(sub)
            v = sub / "vendor"
            p = sub / "consumer"
            shutil.copytree(tmpl_vendor, v)
            shutil.copytree(tmpl_pkg, p, ignore=shutil.ignore_patterns("target"))
            return v, p

        def _run_build(
            pkg: pathlib.Path,
            vendor: pathlib.Path,
            dst_out: pathlib.Path,
            cache_env: dict[str, str],
            rep: int,
        ) -> dict[str, Any]:
            d5._clear_dir(dst_out)
            cmd = [
                faber_path,
                "build",
                "--target",
                "wasm",
                "--package",
                "--library-home",
                str(vendor),
                "-o",
                str(dst_out),
                str(pkg),
            ]
            return _run_cmd_with_accounting(
                cmd=cmd,
                base_env=env,
                cache_env=cache_env,
                package_dir=pkg,
                source_roots=[pkg, vendor],
                out_dir=dst_out,
                repeat=rep,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib,
                timeout_s=timeout_s,
            )

        def _verify_diamond_node(wasm_path: pathlib.Path | None, expected_checksum: int | None = None) -> bool:
            if wasm_path is None:
                return False
            if expected_checksum is None:
                out_txt = _verify_wasm_stdout(node_path, wasm_path)
                return bool(out_txt.strip())
            res = base.verify_wasm_runtime(
                node_path,
                wasm_path,
                expected_checksum,
                fstats.expected_answers,
                missing_route="dia:nonexistent",
            )
            return bool(res)

        for rep in range(1, repeats + 1):
            # A. clean / cold / warm_noop share one fresh copy (unmutated).
            v, p = _make_fresh_copy(f"r{rep}-base")

            clean_res = _run_build(p, v, out_dir, {}, rep)
            clean_res["runtime_verified"] = _verify_diamond_node(
                pathlib.Path(clean_res["wasm_path"]) if clean_res["wasm_path"] else None,
                fstats.expected_checksum,
            )
            clean_res["invariants"] = evaluate_scenario_invariants(
                "clean",
                clean_res["phase_counts"],
                clean_res["store_delta"],
                expected_modules=expected_modules,
                expected_wasm_sha256=clean_res["wasm_sha256"],
                actual_wasm_sha256=clean_res["wasm_sha256"],
                returncode=clean_res["metrics"]["returncode"],
                sources_unchanged=clean_res["sources_unchanged"],
            )
            by_scenario["clean"].append(clean_res)

            cold_res = _run_build(p, v, out_dir, {}, rep)
            cold_res["runtime_verified"] = _verify_diamond_node(
                pathlib.Path(cold_res["wasm_path"]) if cold_res["wasm_path"] else None,
                fstats.expected_checksum,
            )
            cold_res["invariants"] = evaluate_scenario_invariants(
                "cold",
                cold_res["phase_counts"],
                cold_res["store_delta"],
                expected_modules=expected_modules,
                expected_wasm_sha256=clean_res["wasm_sha256"],
                actual_wasm_sha256=cold_res["wasm_sha256"],
                returncode=cold_res["metrics"]["returncode"],
                sources_unchanged=cold_res["sources_unchanged"],
            )
            by_scenario["cold"].append(cold_res)

            warm_res = _run_build(p, v, out_dir, {}, rep)
            warm_res["runtime_verified"] = _verify_diamond_node(
                pathlib.Path(warm_res["wasm_path"]) if warm_res["wasm_path"] else None,
                fstats.expected_checksum,
            )
            warm_res["invariants"] = evaluate_scenario_invariants(
                "warm_noop",
                warm_res["phase_counts"],
                warm_res["store_delta"],
                expected_modules=expected_modules,
                expected_wasm_sha256=clean_res["wasm_sha256"],
                actual_wasm_sha256=warm_res["wasm_sha256"],
                returncode=warm_res["metrics"]["returncode"],
                sources_unchanged=warm_res["sources_unchanged"],
            )
            by_scenario["warm_noop"].append(warm_res)

            # B. Mutation scenarios each start from a warmed copy of the baseline.
            mutations: list[tuple[str, Any, bool]] = [
                (
                    "leaf_body_edit",
                    lambda pkg, _v: _apply_edit(pkg / "src/core/leaf.fab", "return 13", "return 14"),
                    True,
                ),
                (
                    "mid_helper_edit",
                    lambda pkg, _v: _apply_edit(pkg / "src/mid/branch_0/helper.fab", "+ 500 +", "+ 501 +"),
                    True,
                ),
                (
                    "root_edit",
                    lambda pkg, _v: _apply_edit(pkg / "src/main.fab", "mut int total ← 0", "mut int total ← 9"),
                    True,
                ),
                (
                    "interface_signature_edit",
                    lambda pkg, _v: _apply_edit(
                        pkg / "src/core/leaf.fab",
                        "fn leaf_sel() → int {\n    return 13\n}",
                        'fn leaf_sel() → text {\n    return "oops"\n}',
                    ),
                    False,
                ),
                (
                    "external_edit",
                    lambda _pkg, vendor: _apply_edit(vendor / "extlib/src/badge.fab", "7001", "7002"),
                    True,
                ),
            ]
            for sc_name, mutate_fn, expect_success in mutations:
                mv, mp = _make_fresh_copy(f"r{rep}-{sc_name}")
                # Seed baseline generation on this isolated copy (untimed setup).
                seed = _run_build(mp, mv, ref_out, {}, rep)
                if seed["metrics"]["returncode"] != 0:
                    raise RuntimeError(f"seed build failed for {label}/{sc_name}: {seed['stderr']}")
                mutate_fn(mp, mv)
                # Timed cached incremental build.
                cand = _run_build(mp, mv, out_dir, {}, rep)
                # Fresh clean oracle on the exact same mutated sources (separate copy without cache).
                rv, rp = _make_fresh_copy(f"r{rep}-{sc_name}-ref")
                mutate_fn(rp, rv)
                ref = _run_build(rp, rv, ref_out, {}, rep)

                if expect_success:
                    cand_rt = _verify_wasm_stdout(node_path, pathlib.Path(cand["wasm_path"])) if cand["wasm_path"] else ""
                    ref_rt = _verify_wasm_stdout(node_path, pathlib.Path(ref["wasm_path"])) if ref["wasm_path"] else ""
                    cand["runtime_verified"] = bool(cand_rt) and (cand_rt == ref_rt)
                else:
                    # Normalize temp paths when comparing diagnostic refusal output.
                    cand_diags = d5._normalize_diags(cand["stderr"], [(mp, "<PKG>"), (mv, "<VENDOR>"), (out_dir, "<OUT>")])
                    ref_diags = d5._normalize_diags(ref["stderr"], [(rp, "<PKG>"), (rv, "<VENDOR>"), (ref_out, "<OUT>")])
                    cand["runtime_verified"] = (cand_diags == ref_diags) and (cand["metrics"]["returncode"] != 0)

                cand["invariants"] = evaluate_scenario_invariants(
                    sc_name,
                    cand["phase_counts"],
                    cand["store_delta"],
                    expected_modules=expected_modules,
                    expected_wasm_sha256=ref["wasm_sha256"] if expect_success else None,
                    actual_wasm_sha256=cand["wasm_sha256"],
                    returncode=cand["metrics"]["returncode"],
                    expected_returncode=ref["metrics"]["returncode"],
                    sources_unchanged=cand["sources_unchanged"],
                )
                if not expect_success:
                    cand["invariants"]["diagnostics_match_clean"] = cand["runtime_verified"]
                by_scenario[sc_name].append(cand)

            for sc_name in INCREMENTAL_SCENARIOS:
                rec = by_scenario[sc_name][-1]
                pre = rec["phase_counts"].get("preflight", {})
                prep = rec["phase_counts"].get("prepare", {})
                ic = rec["phase_counts"].get("ir_cache", {})
                bad = [k for k, v in rec["invariants"].items() if not v]
                if bad or not rec["runtime_verified"]:
                    failures.append(f"r{rep}/{sc_name}: inv={bad} rt={rec['runtime_verified']}")
                print(
                    f"  [r{rep}/{sc_name:24s}] {rec['metrics']['elapsed_s']:.3f}s "
                    f"rss={_mib(rec['metrics']['concurrent_peak_rss_bytes']):6.1f}M "
                    f"swap={rec['metrics']['swap_delta_mib']:+.1f}M "
                    f"A={pre.get('modules_analyzed')} S={pre.get('modules_skipped_frontend')} "
                    f"L={pre.get('modules_reloaded_lazy')} E={prep.get('hir_snapshots_encoded')} "
                    f"R={ic.get('transport_modules_reused')} "
                    f"store={rec['store_delta']['store_total_bytes_after']:,}B "
                    f"ok={not bad and rec['runtime_verified']}",
                    flush=True,
                )

    summary = {sc: summarize_scenario_runs(sc, by_scenario[sc]) for sc in INCREMENTAL_SCENARIOS}
    return {
        "label": label,
        "kind": "synthetic_diamond",
        "complexity_budget": complexity_budget,
        "expected_modules": expected_modules,
        "repeats": repeats,
        "summary": summary,
        "failures": failures,
        "passed": not failures,
        "runs": by_scenario,
    }


# ---------------------------------------------------------------------------
# 2. Real multi-module package benchmark
# ---------------------------------------------------------------------------


def run_real_package(
    *,
    pkg_dir: pathlib.Path,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> dict[str, Any]:
    label = pkg_dir.name
    print(f"\n[REAL PKG] {label} (repeats={repeats})", flush=True)
    modes = ("clean", "cold", "warm_noop", "bypass")
    by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix=f"faber-j4-pkg-{label}-") as tmp:
        work_root = pathlib.Path(tmp)
        dst_pkg = work_root / label
        d5._copy_package_fixture(pkg_dir, dst_pkg)
        _entry, expected_stdout, _locale = matrix._extract_package_entry_and_stdout(dst_pkg)
        expected_modules = len(list(dst_pkg.rglob("*.fab")))
        env = d5._setup_plugin_home(work_root / "home", plugin_path)
        out_dir = work_root / "out"

        def _rt_check(wasm_path: pathlib.Path | None) -> bool:
            if wasm_path is None:
                return False
            if expected_stdout is None:
                return True
            got = _verify_wasm_stdout(node_path, wasm_path).strip()
            return got == expected_stdout.strip()

        for rep in range(1, repeats + 1):
            d5._clear_cache_store(dst_pkg)
            clean_res = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out_dir), str(dst_pkg)],
                base_env=env,
                cache_env={},
                package_dir=dst_pkg,
                source_roots=[dst_pkg],
                out_dir=out_dir,
                repeat=rep,
                sample_ms=sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib,
                timeout_s=timeout_s,
            )
            clean_res["runtime_verified"] = _rt_check(pathlib.Path(clean_res["wasm_path"]) if clean_res["wasm_path"] else None)
            clean_res["invariants"] = evaluate_scenario_invariants(
                "clean",
                clean_res["phase_counts"],
                clean_res["store_delta"],
                expected_modules=expected_modules,
                expected_wasm_sha256=clean_res["wasm_sha256"],
                actual_wasm_sha256=clean_res["wasm_sha256"],
                returncode=clean_res["metrics"]["returncode"],
                sources_unchanged=clean_res["sources_unchanged"],
            )
            by_mode["clean"].append(clean_res)

            for mode_name, cache_env in (
                ("cold", {}),
                ("warm_noop", {}),
                ("bypass", {"__no_ir_cache": "1"}),
            ):
                if mode_name == "cold":
                    d5._clear_cache_store(dst_pkg)
                d5._clear_dir(out_dir)
                res = _run_cmd_with_accounting(
                    cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out_dir), str(dst_pkg)],
                    base_env=env,
                    cache_env=cache_env,
                    package_dir=dst_pkg,
                    source_roots=[dst_pkg],
                    out_dir=out_dir,
                    repeat=rep,
                    sample_ms=sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=max_swap_delta_mib,
                    timeout_s=timeout_s,
                )
                res["runtime_verified"] = _rt_check(pathlib.Path(res["wasm_path"]) if res["wasm_path"] else None)
                res["invariants"] = evaluate_scenario_invariants(
                    mode_name,
                    res["phase_counts"],
                    res["store_delta"],
                    expected_modules=expected_modules,
                    expected_wasm_sha256=clean_res["wasm_sha256"],
                    actual_wasm_sha256=res["wasm_sha256"],
                    returncode=res["metrics"]["returncode"],
                    sources_unchanged=res["sources_unchanged"],
                )
                by_mode[mode_name].append(res)
                bad = [k for k, v in res["invariants"].items() if not v]
                if bad or not res["runtime_verified"]:
                    failures.append(f"r{rep}/{mode_name}: inv={bad} rt={res['runtime_verified']}")
                print(
                    f"  [r{rep}/{mode_name:10s}] {res['metrics']['elapsed_s']:.3f}s "
                    f"rss={_mib(res['metrics']['concurrent_peak_rss_bytes']):5.1f}M "
                    f"store={res['store_delta']['store_total_bytes_after']:,}B "
                    f"sha={(res['wasm_sha256'] or '')[:12]} ok={not bad and res['runtime_verified']}",
                    flush=True,
                )

    return {
        "label": label,
        "kind": "real_package",
        "expected_modules": expected_modules,
        "repeats": repeats,
        "summary": {m: summarize_scenario_runs(m, by_mode[m]) for m in modes},
        "failures": failures,
        "passed": not failures,
    }


# ---------------------------------------------------------------------------
# 3. Command x tier support matrix probes
# ---------------------------------------------------------------------------


def _write_minimal_test_package(root: pathlib.Path) -> pathlib.Path:
    pkg = root / "testpkg"
    (pkg / "src").mkdir(parents=True, exist_ok=True)
    (pkg / "faber.toml").write_text(
        '[package]\nname = "j4-probe"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[locale]\nlocale = "en"\n',
        encoding="utf-8",
    )
    (pkg / "src/helper.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule helper\n\n'
        '@ public\nfn value() → int {\n    return 42\n}\n',
        encoding="utf-8",
    )
    (pkg / "src/main.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "norma:console"\n'
        'import from "./helper" let helper\n\n'
        'main {\n    console.write_line("§"(helper.value()))\n}\n\n'
        '+++ faber test\n'
        'import from "./helper" let helper\n'
        'test "helper value" {\n    assert helper.value() ≡ 42\n}\n',
        encoding="utf-8",
    )
    return pkg


def run_command_probes(
    *,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    host_hir_schema: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> list[dict[str, Any]]:
    print("\n[COMMAND PROBES] check / test / emit / build / old-plugin / signed / clif / standalone", flush=True)
    rows: list[dict[str, Any]] = []

    def _record(
        case: str,
        command: str,
        mode: str,
        support: str,
        *,
        passed: bool,
        cache_hit: bool,
        store_created: bool,
        returncode: int,
        sources_unchanged: bool,
        detail: str,
    ) -> None:
        rows.append({
            "case": case,
            "command": command,
            "mode": mode,
            "support": support,
            "passed": passed,
            "cache_hit": cache_hit,
            "store_created": store_created,
            "returncode": returncode,
            "sources_unchanged": sources_unchanged,
            "detail": detail,
        })
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {case:32s} {support:12s} rc={returncode} store={store_created} hit={cache_hit} {detail}", flush=True)

    with tempfile.TemporaryDirectory(prefix="faber-j4-probes-") as tmp:
        root = pathlib.Path(tmp)
        env = d5._setup_plugin_home(root / "home", plugin_path)
        env_old = d5._setup_plugin_home(
            root / "home-old",
            plugin_path,
            caps_override={"package_omit_local_providers": False},
        )
        env_bad_schema = d5._setup_plugin_home(
            root / "home-bad-schema",
            plugin_path,
            caps_override={"schema_versions": {"hir": host_hir_schema - 1}},
        )

        # Helper to run against fresh copy of minimal testpkg.
        def _fresh_pkg(name: str) -> pathlib.Path:
            dst = root / f"pkg-{name}"
            if dst.exists():
                shutil.rmtree(dst)
            return _write_minimal_test_package(dst)

        # 1. Default opt-out: build --target wasm --package (--no-ir-cache)
        pkg = _fresh_pkg("default-optout")
        out = root / "out-default"
        d5._clear_dir(out)
        res = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        default_sha = res["wasm_sha256"]
        store_created = res["store_delta"]["store_total_bytes_after"] > 0
        _record(
            "build_wasm_pkg_default_off", "build", "wasm package (default)", "Opt-in only",
            passed=(res["metrics"]["returncode"] == 0 and not store_created and res["sources_unchanged"]),
            cache_hit=False, store_created=store_created, returncode=res["metrics"]["returncode"],
            sources_unchanged=res["sources_unchanged"],
            detail="no target/faber/ir/v1 store created when --no-ir-cache",
        )

        # 2. build --target wasm --package (default-on IR cache) cold + warm
        pkg = _fresh_pkg("build-wasm-pkg")
        out = root / "out-build-wasm-pkg"
        d5._clear_dir(out)
        _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        d5._clear_dir(out)
        warm = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        wic = warm["phase_counts"].get("ir_cache", {})
        _record(
            "build_wasm_pkg_opt_in", "build", "wasm package (reduced HIR)", "Supported",
            passed=(
                warm["metrics"]["returncode"] == 0
                and wic.get("exact_hits") == 1
                and warm["phase_counts"].get("preflight", {}).get("modules_analyzed") == 0
                and warm["wasm_sha256"] == default_sha
                and warm["sources_unchanged"]
            ),
            cache_hit=(wic.get("exact_hits") == 1),
            store_created=(warm["store_delta"]["store_total_bytes_after"] > 0),
            returncode=warm["metrics"]["returncode"],
            sources_unchanged=warm["sources_unchanged"],
            detail="warm exact hit; 0 analyzed, 0 encoded, 0 blob rewrites; byte-exact .wasm",
        )

        # 3. build --target wasm --package (--no-ir-cache)
        d5._clear_dir(out)
        byp = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"},
            package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        bic = byp["phase_counts"].get("ir_cache", {})
        _record(
            "build_wasm_pkg_bypass", "build", "wasm package (bypass=1)", "Bypass",
            passed=(
                byp["metrics"]["returncode"] == 0
                and bic.get("exact_hits") == 0
                and bic.get("generations_published") == 0
                and bic.get("last_miss_reason") == "bypassed"
                and byp["wasm_sha256"] == default_sha
                and byp["sources_unchanged"]
            ),
            cache_hit=False, store_created=True, returncode=byp["metrics"]["returncode"],
            sources_unchanged=byp["sources_unchanged"],
            detail=f"last_miss_reason={bic.get('last_miss_reason')!r}; byte-exact .wasm",
        )

        # 4. emit --target wasm --package (default-on IR cache) cold + warm
        pkg = _fresh_pkg("emit-wasm-pkg")
        emit_out = root / "out-emit-wasm-pkg"
        d5._clear_dir(emit_out)
        cold_wasm = emit_out / "cold.wasm"
        warm_wasm = emit_out / "warm.wasm"
        cold_e = _run_cmd_with_accounting(
            cmd=[faber_path, "emit", "--target", "wasm", "--package", "-o", str(cold_wasm), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        warm_e = _run_cmd_with_accounting(
            cmd=[faber_path, "emit", "--target", "wasm", "--package", "-o", str(warm_wasm), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        cold_e_sha = hashlib.sha256(cold_wasm.read_bytes()).hexdigest() if cold_wasm.is_file() else None
        warm_e_sha = hashlib.sha256(warm_wasm.read_bytes()).hexdigest() if warm_wasm.is_file() else None
        eic = warm_e["phase_counts"].get("ir_cache", {})
        _record(
            "emit_wasm_pkg_opt_in", "emit", "wasm package (reduced HIR)", "Supported",
            passed=(
                cold_e["metrics"]["returncode"] == 0
                and warm_e["metrics"]["returncode"] == 0
                and eic.get("exact_hits") == 1
                and warm_e["phase_counts"].get("preflight", {}).get("modules_analyzed") == 0
                and cold_e_sha is not None
                and warm_e_sha == cold_e_sha
                and warm_e["sources_unchanged"]
            ),
            cache_hit=(eic.get("exact_hits") == 1),
            store_created=(warm_e["store_delta"]["store_total_bytes_after"] > 0),
            returncode=warm_e["metrics"]["returncode"],
            sources_unchanged=warm_e["sources_unchanged"],
            detail="warm exact hit; 0 analyzed, 0 encoded, 0 blob rewrites; byte-exact .wasm",
        )

        # 5. build --target wasm (standalone single-file)
        pkg = _fresh_pkg("build-wasm-single")
        single_file = pkg / "src/helper.fab"
        single_standalone = pkg / "standalone.fab"
        single_standalone.write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n'
            'main {\n    console.write_line("ok")\n}\n',
            encoding="utf-8",
        )
        out = root / "out-wasm-single"
        d5._clear_dir(out)
        s_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "-o", str(out), str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        d5._clear_dir(out)
        s_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "-o", str(out), str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "build_wasm_standalone", "build", "wasm standalone single-file", "Unsupported",
            passed=(
                s_cache["metrics"]["returncode"] == 0
                and s_cache["store_delta"]["store_total_bytes_after"] == 0
                and s_cache["wasm_sha256"] == s_clean["wasm_sha256"]
                and s_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(s_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=s_cache["metrics"]["returncode"], sources_unchanged=s_cache["sources_unchanged"],
            detail="no cache store created; byte-exact .wasm vs clean",
        )

        # 6. emit --target wasm (standalone single-file)
        emit_s_out = root / "out-emit-wasm-single"
        d5._clear_dir(emit_s_out)
        es_clean_wasm = emit_s_out / "clean.wasm"
        es_cache_wasm = emit_s_out / "cache.wasm"
        e_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "emit", "--target", "wasm", "-o", str(es_clean_wasm), str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        e_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "emit", "--target", "wasm", "-o", str(es_cache_wasm), str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        es_clean_sha = hashlib.sha256(es_clean_wasm.read_bytes()).hexdigest() if es_clean_wasm.is_file() else None
        es_cache_sha = hashlib.sha256(es_cache_wasm.read_bytes()).hexdigest() if es_cache_wasm.is_file() else None
        _record(
            "emit_wasm_standalone", "emit", "wasm standalone single-file", "Unsupported",
            passed=(
                e_cache["metrics"]["returncode"] == 0
                and e_cache["store_delta"]["store_total_bytes_after"] == 0
                and es_clean_sha is not None
                and es_cache_sha == es_clean_sha
                and e_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(e_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=e_cache["metrics"]["returncode"], sources_unchanged=e_cache["sources_unchanged"],
            detail="no cache store created; byte-exact .wasm vs clean",
        )
        _ = single_file

        # 7. Old plugin compatibility (package_omit_local_providers = false)
        pkg = _fresh_pkg("old-plugin")
        out = root / "out-old"
        d5._clear_dir(out)
        old_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env_old, cache_env={}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        d5._clear_dir(out)
        old_res = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env_old, cache_env={}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        oic = old_res["phase_counts"].get("ir_cache", {})
        _record(
            "build_wasm_old_plugin", "build", "wasm old plugin (full carriage)", "Ineligible",
            passed=(
                old_res["metrics"]["returncode"] == 0
                and oic.get("exact_hits") == 0
                and oic.get("generations_published") == 0
                and old_res["store_delta"]["store_total_bytes_after"] == 0
                and old_res["wasm_sha256"] == old_clean["wasm_sha256"]
                and old_res["sources_unchanged"]
            ),
            cache_hit=False, store_created=(old_res["store_delta"]["store_total_bytes_after"] > 0),
            returncode=old_res["metrics"]["returncode"], sources_unchanged=old_res["sources_unchanged"],
            detail=f"miss={oic.get('last_miss_reason')!r}; byte-exact .wasm",
        )

        # 8. Schema mismatch refusal (E1933, exit 70)
        pkg = _fresh_pkg("schema-mismatch")
        out = root / "out-schema"
        d5._clear_dir(out)
        sm = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env_bad_schema, cache_env={}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "build_wasm_schema_mismatch", "build", f"wasm schema {host_hir_schema - 1} vs {host_hir_schema}", "Refused",
            passed=(
                sm["metrics"]["returncode"] == 70
                and "E1933" in sm["stderr"]
                and sm["phase_counts"].get("plugin", {}).get("launches") == 0
                and sm["store_delta"]["store_total_bytes_after"] == 0
                and sm["sources_unchanged"]
            ),
            cache_hit=False, store_created=(sm["store_delta"]["store_total_bytes_after"] > 0),
            returncode=sm["metrics"]["returncode"], sources_unchanged=sm["sources_unchanged"],
            detail="E1933 before plugin launch; empty store",
        )

        # 9. Corrupt cached blob fail-open heal
        pkg = _fresh_pkg("corrupt-blob")
        out = root / "out-corrupt"
        d5._clear_dir(out)
        _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        blob = d5._find_first_blob(pkg)
        buf = bytearray(blob.read_bytes())
        buf[0] ^= 0xFF
        blob.write_bytes(bytes(buf))
        d5._clear_dir(out)
        heal = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        hic = heal["phase_counts"].get("ir_cache", {})
        _record(
            "build_wasm_corrupt_blob_heal", "build", "wasm package (bitflip blob)", "Fail-open heal",
            passed=(
                heal["metrics"]["returncode"] == 0
                and hic.get("exact_hits") == 0
                and hic.get("generations_published") == 1
                and heal["wasm_sha256"] == default_sha
                and heal["sources_unchanged"]
            ),
            cache_hit=False, store_created=True, returncode=heal["metrics"]["returncode"],
            sources_unchanged=heal["sources_unchanged"],
            detail=f"miss={hic.get('last_miss_reason')!r}; healed & byte-exact .wasm",
        )

        # 10. Warning-bearing unmodified m8-x2-b535
        wp_vendor, wp_pkg, _ = base.build_diamond_fixture(root / "warn-m8", pmm.parse_profile("2:2:535"))
        out = root / "out-warn"
        d5._clear_dir(out)
        wb = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "--library-home", str(wp_vendor), "-o", str(out), str(wp_pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=wp_pkg, source_roots=[wp_pkg, wp_vendor], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        wbic = wb["phase_counts"].get("ir_cache", {})
        _record(
            "build_wasm_warning_bearing", "build", "wasm package (warning W0046)", "Ineligible",
            passed=(
                wb["metrics"]["returncode"] == 0
                and "W0046" in wb["stderr"]
                and wbic.get("generations_published") == 0
                and wb["store_delta"]["store_total_bytes_after"] == 0
                and wb["sources_unchanged"]
            ),
            cache_hit=False, store_created=(wb["store_delta"]["store_total_bytes_after"] > 0),
            returncode=wb["metrics"]["returncode"], sources_unchanged=wb["sources_unchanged"],
            detail="warning[W0046] refuses v1 publication; empty store",
        )

        # 11. build --target clif (package)
        pkg = _fresh_pkg("build-clif-pkg")
        out = root / "out-clif-pkg"
        d5._clear_dir(out)
        cp = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "-t", "clif", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "build_clif_package", "build", "clif package", "Unsupported",
            passed=(cp["store_delta"]["store_total_bytes_after"] == 0 and cp["sources_unchanged"]),
            cache_hit=False, store_created=(cp["store_delta"]["store_total_bytes_after"] > 0),
            returncode=cp["metrics"]["returncode"], sources_unchanged=cp["sources_unchanged"],
            detail="no IR cache store created; clif path unaffected by IR cache",
        )

        # 12. build --target clif (standalone)
        d5._clear_dir(out)
        cs = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "-t", "clif", "-o", str(out), str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "build_clif_standalone", "build", "clif standalone single-file", "Unsupported",
            passed=(cs["store_delta"]["store_total_bytes_after"] == 0 and cs["sources_unchanged"]),
            cache_hit=False, store_created=(cs["store_delta"]["store_total_bytes_after"] > 0),
            returncode=cs["metrics"]["returncode"], sources_unchanged=cs["sources_unchanged"],
            detail="no IR cache store created; clif path unaffected by IR cache",
        )

        # 13. check (package)
        pkg = _fresh_pkg("check-pkg")
        ck_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "check", str(pkg / "src/main.fab")],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ck_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "check", str(pkg / "src/main.fab")],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "check_package", "check", "package check", "Unsupported",
            passed=(
                ck_cache["metrics"]["returncode"] == ck_clean["metrics"]["returncode"]
                and ck_cache["stdout"] == ck_clean["stdout"]
                and ck_cache["stderr"] == ck_clean["stderr"]
                and ck_cache["store_delta"]["store_total_bytes_after"] == 0
                and ck_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(ck_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=ck_cache["metrics"]["returncode"], sources_unchanged=ck_cache["sources_unchanged"],
            detail="no IR cache store created; identical diagnostics/exit vs clean",
        )

        # 14. check (standalone)
        cks_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "check", str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        cks_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "check", str(single_standalone)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[single_standalone], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "check_standalone", "check", "standalone single-file check", "Unsupported",
            passed=(
                cks_cache["metrics"]["returncode"] == cks_clean["metrics"]["returncode"]
                and cks_cache["stdout"] == cks_clean["stdout"]
                and cks_cache["stderr"] == cks_clean["stderr"]
                and cks_cache["store_delta"]["store_total_bytes_after"] == 0
                and cks_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(cks_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=cks_cache["metrics"]["returncode"], sources_unchanged=cks_cache["sources_unchanged"],
            detail="no IR cache store created; identical diagnostics/exit vs clean",
        )

        # 15. test (package)
        pkg = _fresh_pkg("test-pkg")
        tp_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "test", str(pkg / "src/main.fab")],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        tp_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "test", str(pkg / "src/main.fab")],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "test_package", "test", "package test", "Unsupported",
            passed=(
                tp_cache["metrics"]["returncode"] == 0
                and tp_clean["metrics"]["returncode"] == 0
                and tp_cache["store_delta"]["store_total_bytes_after"] == 0
                and tp_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(tp_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=tp_cache["metrics"]["returncode"], sources_unchanged=tp_cache["sources_unchanged"],
            detail="no IR cache store created; test path unaffected by IR cache",
        )

        # 16. test (standalone)
        st_file = pkg / "standalone_test.fab"
        st_file.write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn add(int a, int b) → int { return a + b }\n\n'
            '+++ faber test\ntest "add" { assert 2 + 3 ≡ 5 }\n',
            encoding="utf-8",
        )
        ts_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "test", str(st_file)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[st_file], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ts_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "test", str(st_file)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[st_file], out_dir=None,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "test_standalone", "test", "standalone single-file test", "Unsupported",
            passed=(
                ts_cache["metrics"]["returncode"] == 0
                and ts_clean["metrics"]["returncode"] == 0
                and ts_cache["store_delta"]["store_total_bytes_after"] == 0
                and ts_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(ts_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=ts_cache["metrics"]["returncode"], sources_unchanged=ts_cache["sources_unchanged"],
            detail="no IR cache store created; test path unaffected by IR cache",
        )

        # 17. Signed input preservation (`+++ signature ed25519 sha256:<hex>` trailer)
        pkg = _fresh_pkg("signed-input")
        unsigned_text = (pkg / "src/helper.fab").read_text(encoding="utf-8").rstrip("\n")
        unsigned_digest = hashlib.sha256(unsigned_text.encode("utf-8")).hexdigest()
        signed_text = f"{unsigned_text}\n\n+++ signature ed25519 sha256:{unsigned_digest}\nversion = 1\n"
        (pkg / "src/helper.fab").write_text(signed_text, encoding="utf-8")
        out = root / "out-signed"
        d5._clear_dir(out)
        sg_clean = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        d5._clear_dir(out)
        sg_cache = _run_cmd_with_accounting(
            cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg)],
            base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg, source_roots=[pkg], out_dir=out,
            repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        _record(
            "build_wasm_signed_input", "build", "wasm package (+++ signature trailer)", "Unregistered / refused",
            passed=(
                sg_cache["metrics"]["returncode"] == sg_clean["metrics"]["returncode"]
                and sg_cache["stderr"] == sg_clean["stderr"]
                and sg_cache["store_delta"]["store_total_bytes_after"] == 0
                and sg_cache["sources_unchanged"]
            ),
            cache_hit=False, store_created=(sg_cache["store_delta"]["store_total_bytes_after"] > 0),
            returncode=sg_cache["metrics"]["returncode"], sources_unchanged=sg_cache["sources_unchanged"],
            detail=f"bytes/SHA-256 preserved; empty store; rc={sg_cache['metrics']['returncode']}",
        )

        # Ensure node_path parameter stays intentionally acknowledged for future route checks.
        _ = node_path

    return rows


# ---------------------------------------------------------------------------
# 4. #298 Closures & #299 Wide Integers fixtures
# ---------------------------------------------------------------------------


def _wrap_fixture_as_package(
    dst_dir: pathlib.Path,
    pkg_name: str,
    fixture_path: pathlib.Path,
) -> pathlib.Path:
    """Copy a standalone Wasm fixture into a minimal 2-module package with a leaf helper."""
    src_dir = dst_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "faber.toml").write_text(
        f'[package]\nname = "{pkg_name}"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[locale]\nlocale = "en"\n',
        encoding="utf-8",
    )
    (src_dir / "leaf.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule leaf\n\n'
        '@ public\nfn marker() → int {\n    return 11\n}\n',
        encoding="utf-8",
    )
    fixture_text = fixture_path.read_text(encoding="utf-8")
    # Insert local module import immediately after `import from "norma:console"`
    needle = 'import from "norma:console"'
    if needle not in fixture_text:
        raise ValueError(f"{needle!r} not found in {fixture_path}")
    wrapped = fixture_text.replace(
        needle,
        f'{needle}\nimport from "./leaf" let leaf',
        1,
    )
    # Reference leaf.marker() inside main so there is no unused-import warning.
    main_needle = "main {\n"
    if main_needle not in wrapped:
        raise ValueError(f"{main_needle!r} not found in {fixture_path}")
    wrapped = wrapped.replace(
        main_needle,
        f'{main_needle}    console.write_line("§"(leaf.marker()))\n',
        1,
    )
    (src_dir / "main.fab").write_text(wrapped, encoding="utf-8")
    return dst_dir


def run_feature_fixtures(
    *,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> list[dict[str, Any]]:
    print("\n[FEATURE FIXTURES] #298 closures & #299 wide integers", flush=True)
    fixture_specs = [
        ("closures_298", HERE / "fixtures" / "closures.fab"),
        ("wide_299", HERE / "fixtures" / "wide.fab"),
        ("wide_when_join_299", HERE / "fixtures" / "wide_when_join.fab"),
    ]
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="faber-j4-features-") as tmp:
        root = pathlib.Path(tmp)
        env = d5._setup_plugin_home(root / "home", plugin_path)
        out = root / "out"

        for name, fx_path in fixture_specs:
            # 1. Standalone unmodified fixture (sanity + no cache store)
            d5._clear_dir(out)
            st_clean = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "-o", str(out), str(fx_path)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=fx_path.parent, source_roots=[fx_path], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            st_stdout = _verify_wasm_stdout(node_path, pathlib.Path(st_clean["wasm_path"])) if st_clean["wasm_path"] else ""
            d5._clear_dir(out)
            st_cache = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "-o", str(out), str(fx_path)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=fx_path.parent, source_roots=[fx_path], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            st_cache_stdout = _verify_wasm_stdout(node_path, pathlib.Path(st_cache["wasm_path"])) if st_cache["wasm_path"] else ""
            st_ok = (
                st_cache["metrics"]["returncode"] == 0
                and st_cache["wasm_sha256"] == st_clean["wasm_sha256"]
                and st_cache_stdout == st_stdout
                and st_cache["store_delta"]["store_total_bytes_after"] == 0
                and st_cache["sources_unchanged"]
            )
            rows.append({
                "fixture": name,
                "mode": "standalone",
                "passed": st_ok,
                "returncode": st_cache["metrics"]["returncode"],
                "modules_analyzed": st_cache["phase_counts"].get("preflight", {}).get("modules_analyzed", 0),
                "modules_skipped_frontend": 0,
                "hir_snapshots_encoded": 0,
                "exact_hits": 0,
                "transport_modules_reused": 0,
                "store_bytes": st_cache["store_delta"]["store_total_bytes_after"],
                "parity_ok": st_cache["wasm_sha256"] == st_clean["wasm_sha256"],
                "runtime_ok": st_cache_stdout == st_stdout and bool(st_stdout),
                "wasm_sha256": st_cache["wasm_sha256"],
                "detail": "standalone not cached; byte-exact .wasm & Node stdout parity",
            })

            # 2. Multi-module package: clean, cold, warm_noop, leaf_body_edit
            pkg_dir = _wrap_fixture_as_package(root / f"pkg-{name}", f"j4-{name}", fx_path)
            d5._clear_dir(out)
            pk_clean = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg_dir)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg_dir, source_roots=[pkg_dir], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            clean_stdout = _verify_wasm_stdout(node_path, pathlib.Path(pk_clean["wasm_path"])) if pk_clean["wasm_path"] else ""

            d5._clear_dir(out)
            pk_cold = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg_dir)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg_dir, source_roots=[pkg_dir], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            has_warnings = "warning[" in pk_cold["stderr"]

            d5._clear_dir(out)
            pk_warm = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg_dir)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg_dir, source_roots=[pkg_dir], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            warm_stdout = _verify_wasm_stdout(node_path, pathlib.Path(pk_warm["wasm_path"])) if pk_warm["wasm_path"] else ""
            warm_ic = pk_warm["phase_counts"].get("ir_cache", {})
            warm_pre = pk_warm["phase_counts"].get("preflight", {})
            warm_prep = pk_warm["phase_counts"].get("prepare", {})

            if has_warnings:
                warm_ok = (
                    pk_warm["metrics"]["returncode"] == 0
                    and pk_warm["wasm_sha256"] == pk_clean["wasm_sha256"]
                    and warm_stdout == clean_stdout
                    and warm_ic.get("generations_published") == 0
                )
                detail = "warning-bearing fixture refused v1 publication (byte-exact parity)"
            else:
                warm_ok = (
                    pk_warm["metrics"]["returncode"] == 0
                    and warm_ic.get("exact_hits") == 1
                    and warm_pre.get("modules_analyzed") == 0
                    and warm_prep.get("hir_snapshots_encoded") == 0
                    and pk_warm["wasm_sha256"] == pk_clean["wasm_sha256"]
                    and warm_stdout == clean_stdout
                    and pk_warm["sources_unchanged"]
                )
                detail = "warm exact hit; 0 analyzed, 0 encoded; byte-exact .wasm & Node stdout"
            rows.append({
                "fixture": name,
                "mode": "package_warm",
                "passed": warm_ok,
                "returncode": pk_warm["metrics"]["returncode"],
                "modules_analyzed": warm_pre.get("modules_analyzed", 0),
                "modules_skipped_frontend": warm_pre.get("modules_skipped_frontend", 0),
                "hir_snapshots_encoded": warm_prep.get("hir_snapshots_encoded", 0),
                "exact_hits": warm_ic.get("exact_hits", 0),
                "transport_modules_reused": warm_ic.get("transport_modules_reused", 0),
                "store_bytes": pk_warm["store_delta"]["store_total_bytes_after"],
                "parity_ok": pk_warm["wasm_sha256"] == pk_clean["wasm_sha256"],
                "runtime_ok": warm_stdout == clean_stdout and bool(clean_stdout),
                "wasm_sha256": pk_warm["wasm_sha256"],
                "detail": detail,
            })

            # Leaf edit (unchanged main closure/wide module must be skipped in frontend or safely fall back)
            _apply_edit(pkg_dir / "src/leaf.fab", "return 11", "return 12")
            d5._clear_dir(out)
            pk_leaf = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg_dir)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg_dir, source_roots=[pkg_dir], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            leaf_stdout = _verify_wasm_stdout(node_path, pathlib.Path(pk_leaf["wasm_path"])) if pk_leaf["wasm_path"] else ""
            d5._clear_dir(out)
            pk_leaf_clean = _run_cmd_with_accounting(
                cmd=[faber_path, "build", "--target", "wasm", "--package", "-o", str(out), str(pkg_dir)],
                base_env=env, cache_env={"__no_ir_cache": "1"}, package_dir=pkg_dir, source_roots=[pkg_dir], out_dir=out,
                repeat=1, sample_ms=sample_ms, max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
            )
            leaf_ic = pk_leaf["phase_counts"].get("ir_cache", {})
            leaf_pre = pk_leaf["phase_counts"].get("preflight", {})
            leaf_prep = pk_leaf["phase_counts"].get("prepare", {})
            expected_leaf_stdout = clean_stdout.replace("11", "12", 1) if clean_stdout.startswith("11") else clean_stdout
            leaf_ok = (
                pk_leaf["metrics"]["returncode"] == 0
                and pk_leaf["wasm_sha256"] == pk_leaf_clean["wasm_sha256"]
                and leaf_stdout == expected_leaf_stdout
                and pk_leaf["sources_unchanged"]
            )
            rows.append({
                "fixture": name,
                "mode": "package_leaf_edit",
                "passed": leaf_ok,
                "returncode": pk_leaf["metrics"]["returncode"],
                "modules_analyzed": leaf_pre.get("modules_analyzed", 0),
                "modules_skipped_frontend": leaf_pre.get("modules_skipped_frontend", 0),
                "hir_snapshots_encoded": leaf_prep.get("hir_snapshots_encoded", 0),
                "exact_hits": leaf_ic.get("exact_hits", 0),
                "transport_modules_reused": leaf_ic.get("transport_modules_reused", 0),
                "store_bytes": pk_leaf["store_delta"]["store_total_bytes_after"],
                "parity_ok": pk_leaf["wasm_sha256"] == pk_leaf_clean["wasm_sha256"],
                "runtime_ok": leaf_stdout == expected_leaf_stdout and bool(leaf_stdout),
                "wasm_sha256": pk_leaf["wasm_sha256"],
                "detail": "leaf edit (11->12); byte-exact .wasm & Node stdout parity",
            })

            for row in rows[-3:]:
                status = "PASS" if row["passed"] else "FAIL"
                print(
                    f"  [{status}] {row['fixture']:20s} {row['mode']:18s} "
                    f"A={row['modules_analyzed']} S={row['modules_skipped_frontend']} "
                    f"E={row['hir_snapshots_encoded']} H={row['exact_hits']} "
                    f"R={row['transport_modules_reused']} parity={row['parity_ok']} rt={row['runtime_ok']}",
                    flush=True,
                )

    return rows


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--faber", required=True, help="Path to matched faber binary")
    p.add_argument("--plugin", required=True, help="Path to matched faber-emit-wasm binary")
    p.add_argument("--node", default="node", help="Path to node binary (default: node)")
    p.add_argument("--profiles", default=DEFAULT_PROFILES, help=f"Comma-separated diamond profiles (default: {DEFAULT_PROFILES})")
    p.add_argument("--package", action="append", default=[], help="Real multi-module package directory (repeatable)")
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help=f"Repeats per incremental cell (default: {DEFAULT_REPEATS})")
    p.add_argument("--complexity-budget", type=int, default=1000, help="Override [check] complexity-budget on synthetic b535 diamond copies")
    p.add_argument("--sample-ms", type=int, default=15, help="RSS/swap sampling interval in ms (default: 15)")
    p.add_argument("--max-rss-gib", type=float, default=8.0, help="Concurrent PGID RSS abort cap in GiB (default: 8.0)")
    p.add_argument("--max-swap-delta-mib", type=float, default=DEFAULT_MAX_SWAP_DELTA_MIB, help="Swap delta cap in MiB")
    p.add_argument("--timeout-s", type=float, default=180.0, help="Per-invocation timeout in seconds")
    p.add_argument("--skip-probes", action="store_true", help="Skip command x tier support matrix probes")
    p.add_argument("--skip-features", action="store_true", help="Skip #298/#299 feature fixtures")
    p.add_argument("--json-out", type=pathlib.Path, default=None, help="Write sanitized JSON report to path")
    p.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Write markdown summary tables to path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = _parse_args(argv)
    faber_path = str(pathlib.Path(shutil.which(args.faber) or args.faber).resolve())
    plugin_path = pathlib.Path(shutil.which(args.plugin) or args.plugin).resolve()
    node_path = str(pathlib.Path(shutil.which(args.node) or args.node).resolve())

    faber_ver = subprocess.run([faber_path, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    plugin_caps = json.loads(subprocess.run([str(plugin_path), "capabilities"], capture_output=True, text=True, check=True).stdout)
    host_hir_schema = pmm._detect_host_hir_schema(faber_path, plugin_caps)
    if host_hir_schema is None:
        host_hir_schema = int(plugin_caps["input_tiers"][0]["schema_version"])

    max_rss_bytes = int(args.max_rss_gib * (1024 ** 3))
    profiles = base._parse_profiles(args.profiles)
    rev = pmm._git_revision_info(REPO_ROOT)

    print(
        f"[ENV] rev={rev['commit'][:8]} dirty={rev['dirty']} faber={faber_ver} "
        f"hir_schema={host_hir_schema} node={d5._node_version(node_path)}",
        flush=True,
    )

    command_probes: list[dict[str, Any]] = []
    if not args.skip_probes:
        command_probes = run_command_probes(
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            host_hir_schema=host_hir_schema,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
        )

    incremental_matrix: list[dict[str, Any]] = []
    for profile in profiles:
        budget = args.complexity_budget if profile.body_lines >= 100 else None
        incremental_matrix.append(
            run_incremental_matrix_for_profile(
                profile=profile,
                complexity_budget=budget,
                faber_path=faber_path,
                plugin_path=plugin_path,
                node_path=node_path,
                repeats=args.repeats,
                sample_ms=args.sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=args.max_swap_delta_mib,
                timeout_s=args.timeout_s,
            )
        )

    real_packages: list[dict[str, Any]] = []
    for pkg_arg in args.package:
        real_packages.append(
            run_real_package(
                pkg_dir=pathlib.Path(pkg_arg).resolve(),
                faber_path=faber_path,
                plugin_path=plugin_path,
                node_path=node_path,
                repeats=args.repeats,
                sample_ms=args.sample_ms,
                max_rss_bytes=max_rss_bytes,
                max_swap_delta_mib=args.max_swap_delta_mib,
                timeout_s=args.timeout_s,
            )
        )

    feature_fixtures: list[dict[str, Any]] = []
    if not args.skip_features:
        feature_fixtures = run_feature_fixtures(
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
        )

    all_passed = (
        all(r["passed"] for r in command_probes)
        and all(r["passed"] for r in incremental_matrix)
        and all(r["passed"] for r in real_packages)
        and all(r["passed"] for r in feature_fixtures)
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "elapsed_total_s": round(time.monotonic() - t0, 3),
        "git": rev,
        "host": d5._host_metadata(),
        "node_version": d5._node_version(node_path),
        "tools": {
            "faber_version": faber_ver,
            "faber_sha256_short": hashlib.sha256(pathlib.Path(faber_path).read_bytes()).hexdigest()[:12],
            "plugin_sha256_short": hashlib.sha256(plugin_path.read_bytes()).hexdigest()[:12],
            "host_hir_schema": host_hir_schema,
            "plugin_capabilities": plugin_caps,
        },
        "config": {
            "profiles": [matrix._profile_key(p) for p in profiles],
            "packages": [pathlib.Path(p).name for p in args.package],
            "repeats": args.repeats,
            "complexity_budget": args.complexity_budget,
        },
        "command_probes": command_probes,
        "incremental_matrix": incremental_matrix,
        "real_packages": real_packages,
        "feature_fixtures": feature_fixtures,
        "passed": all_passed,
    }

    replacements = [
        (str(REPO_ROOT), "<REPO>"),
        (str(pathlib.Path.home()), "<HOME>"),
        (faber_path, "<FABER_BIN>"),
        (str(plugin_path), "<WASM_PLUGIN>"),
        (node_path, "<NODE_BIN>"),
    ]
    sanitized = d5.sanitize_report_paths(report, replacements)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")

    md = format_markdown_summary(sanitized)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    print(
        f"\n[SUMMARY] passed={all_passed} "
        f"probes={sum(r['passed'] for r in command_probes)}/{len(command_probes)} "
        f"incremental={sum(r['passed'] for r in incremental_matrix)}/{len(incremental_matrix)} "
        f"packages={sum(r['passed'] for r in real_packages)}/{len(real_packages)} "
        f"features={sum(r['passed'] for r in feature_fixtures)}/{len(feature_fixtures)} "
        f"elapsed={report['elapsed_total_s']:.1f}s",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
