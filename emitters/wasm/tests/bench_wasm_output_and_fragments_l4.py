#!/usr/bin/env python3
"""L4 benchmark & parity harness for Wasm output caching (L1 #606) and fragments (L3 #608) (#609).

Measures across `m8`, `m12`, `m36`, and `m80` shared-import diamond packages:
  1. `clean`          — default build (`FABER_IR_CACHE` unset; zero cache store I/O)
  2. `cold`           — `FABER_IR_CACHE=1` on empty store (populates L1 outputs, L2 HIR, L3 fragments)
  3. `warm_noop`      — `FABER_IR_CACHE=1` immediately after `cold` (L1 hit: 0 plugin launches)
  4. `leaf_body_edit` — body-only edit in `src/core/leaf.fab` (L3 fragment lowering reuse)
  5. `mid_body_edit`  — cumulative body-only edit in `src/mid/branch_<mid>/helper.fab` (L3 reuse)
  6. `root_body_edit` — cumulative body-only edit in `src/main.fab` (L3 reuse)
  7. `revert`         — revert all edits back to exact baseline (L3 full-module replay)
  8. `revert_warm`    — immediate no-op after `revert` (L1 output hit: 0 plugin launches)

For every scenario, records:
  - wall-clock elapsed time (raw repeats + median)
  - parent peak RSS, child peak RSS, concurrent PGID peak RSS, swap delta
  - compiler phase counts (`preflight`, `prepare`, `decodes`, `transport`, `plugin.launches`, `ir_cache`)
  - L3 Wasm fragment stats from `FABER_WASM_FRAGMENT_STATS_FILE`
    (`hits`, `misses`, `uncacheable`, `corrupt_fallbacks`, `stored_modules`, `skipped_funcs`, `lowered_funcs`)
  - on-disk cache footprint breakdown (`outputs/`, `blobs/`, `generations/`, `wasm-fragments/`)
  - `.wasm` byte count, SHA-256 parity against isolated clean oracle builds, and Node `host.mjs` +
    `browser.mjs` execution parity (stdout checksum, all `@ answer` routes, missing-route outcome)

All executions use isolated temporary `HOME` directories so `~/.faber/` is never read or modified.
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
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as base  # noqa: E402
import verify_noop_milestone_d5 as d5  # noqa: E402

SCHEMA_VERSION = 1
FRAGMENT_STATS_ENV = "FABER_WASM_FRAGMENT_STATS_FILE"
DEFAULT_PROFILES = "m8,m12,m36,m80"
DEFAULT_REPEATS = 3
DEFAULT_SAMPLE_MS = 10
DEFAULT_MAX_RSS_GIB = 12.0
DEFAULT_MAX_SWAP_DELTA_MIB = 256.0
DEFAULT_TIMEOUT_S = 240.0
DEFAULT_COMPLEXITY_BUDGET = 1000

SCENARIO_ORDER = (
    "clean",
    "cold",
    "warm_noop",
    "leaf_body_edit",
    "mid_body_edit",
    "root_body_edit",
    "revert",
    "revert_warm",
)

EDIT_SCENARIOS = ("leaf_body_edit", "mid_body_edit", "root_body_edit")
FRAGMENT_SCENARIOS = ("cold", "leaf_body_edit", "mid_body_edit", "root_body_edit", "revert")
L1_HIT_SCENARIOS = ("warm_noop", "revert_warm")

LEAF_OLD_EXPR = "return leaf_work(x) + 11"
LEAF_NEW_EXPR = "return leaf_work(x) + 12"
LEAF_OLD_EXPR_NO_BODY = "return x + 11"
LEAF_NEW_EXPR_NO_BODY = "return x + 12"

ROOT_OLD_INIT = "mut int total ← 0"
ROOT_NEW_INIT = "mut int total ← 17"


@dataclasses.dataclass(frozen=True)
class EditExpectation:
    scenario: str
    expected_checksum: int
    expected_answers: dict[str, str]
    edited_rel_path: str | None


def _mid_branch_index(profile: base.Profile) -> int:
    return profile.fan_out // 2


def compute_edit_expectations(
    profile: base.Profile,
    baseline: base.FixtureStats,
) -> dict[str, EditExpectation]:
    """Compute exact expected stdout checksums and `@ answer` routes for each cumulative edit."""
    mid = _mid_branch_index(profile)
    last = profile.fan_out - 1

    # Leaf delta: +1 to every call to leaf_base(x).
    # In main:
    #   tpl_leaf.leaf_base(1) (+1), rel_leaf.leaf_base(2) (+1),
    #   core_util.code() (+1), alt_util.code() (+1), and
    #   each branch node.eval() (+4: core_leaf.leaf_base, core_util.code,
    #   alt_util.code, and local_helper.helper_val).
    leaf_delta = 4 + 4 * profile.fan_out
    leaf_answers = dict(baseline.expected_answers)
    leaf_answers["dia:core_util"] = str(int(leaf_answers["dia:core_util"]) + 1)
    leaf_answers["dia:alt_util"] = str(int(leaf_answers["dia:alt_util"]) + 1)
    leaf_answers["dia:branch_0"] = str(int(leaf_answers["dia:branch_0"]) + 4)
    leaf_answers["dia:branch_mid"] = str(int(leaf_answers["dia:branch_mid"]) + 4)
    leaf_answers[f"dia:branch_{last}"] = str(int(leaf_answers[f"dia:branch_{last}"]) + 4)
    leaf_checksum = baseline.expected_checksum + leaf_delta

    # Mid delta: +100 inside src/mid/branch_<mid>/helper.fab::helper_val().
    # Affects branch_<mid>.eval() (and therefore dia:branch_mid and main checksum;
    # also dia:branch_0 if mid == 0 or dia:branch_<last> if mid == last).
    mid_delta = 100
    mid_answers = dict(leaf_answers)
    mid_answers["dia:branch_mid"] = str(int(mid_answers["dia:branch_mid"]) + mid_delta)
    if mid == 0:
        mid_answers["dia:branch_0"] = str(int(mid_answers["dia:branch_0"]) + mid_delta)
    if mid == last:
        mid_answers[f"dia:branch_{last}"] = str(int(mid_answers[f"dia:branch_{last}"]) + mid_delta)
    mid_checksum = leaf_checksum + mid_delta

    # Root delta: +17 inside src/main.fab `main { mut int total ← 17 ... }`.
    # Does not affect any `@ answer` route.
    root_delta = 17
    root_answers = dict(mid_answers)
    root_checksum = mid_checksum + root_delta

    return {
        "clean": EditExpectation("clean", baseline.expected_checksum, dict(baseline.expected_answers), None),
        "cold": EditExpectation("cold", baseline.expected_checksum, dict(baseline.expected_answers), None),
        "warm_noop": EditExpectation("warm_noop", baseline.expected_checksum, dict(baseline.expected_answers), None),
        "leaf_body_edit": EditExpectation("leaf_body_edit", leaf_checksum, leaf_answers, "src/core/leaf.fab"),
        "mid_body_edit": EditExpectation(
            "mid_body_edit",
            mid_checksum,
            mid_answers,
            f"src/mid/branch_{mid}/helper.fab",
        ),
        "root_body_edit": EditExpectation("root_body_edit", root_checksum, root_answers, "src/main.fab"),
        "revert": EditExpectation("revert", baseline.expected_checksum, dict(baseline.expected_answers), None),
        "revert_warm": EditExpectation("revert_warm", baseline.expected_checksum, dict(baseline.expected_answers), None),
    }


def apply_diamond_body_edit(
    package_dir: pathlib.Path,
    profile: base.Profile,
    scenario: str,
) -> str:
    """Apply one body-only edit (keeping signatures intact) and return its relative path."""
    if scenario == "leaf_body_edit":
        rel = "src/core/leaf.fab"
        target = package_dir / rel
        text = target.read_text(encoding="utf-8")
        if LEAF_OLD_EXPR in text:
            updated = text.replace(LEAF_OLD_EXPR, LEAF_NEW_EXPR, 1)
        elif LEAF_OLD_EXPR_NO_BODY in text:
            updated = text.replace(LEAF_OLD_EXPR_NO_BODY, LEAF_NEW_EXPR_NO_BODY, 1)
        else:
            raise ValueError(f"could not locate leaf return expression in {rel}")
        target.write_text(updated, encoding="utf-8")
        return rel

    if scenario == "mid_body_edit":
        mid = _mid_branch_index(profile)
        rel = f"src/mid/branch_{mid}/helper.fab"
        target = package_dir / rel
        text = target.read_text(encoding="utf-8")
        old_base = 500 + mid * 13
        new_base = old_base + 100
        old_tok = f"{old_base} + helper_leaf.leaf_base(0)"
        new_tok = f"{new_base} + helper_leaf.leaf_base(0)"
        if old_tok not in text:
            raise ValueError(f"could not locate helper return expression {old_tok!r} in {rel}")
        target.write_text(text.replace(old_tok, new_tok, 1), encoding="utf-8")
        return rel

    if scenario == "root_body_edit":
        rel = "src/main.fab"
        target = package_dir / rel
        text = target.read_text(encoding="utf-8")
        if ROOT_OLD_INIT not in text:
            raise ValueError(f"could not locate root initializer {ROOT_OLD_INIT!r} in {rel}")
        target.write_text(text.replace(ROOT_OLD_INIT, ROOT_NEW_INIT, 1), encoding="utf-8")
        return rel

    raise ValueError(f"unsupported edit scenario: {scenario!r}")


def snapshot_store_breakdown(package_dir: pathlib.Path) -> dict[str, int]:
    """Measure byte footprint and file counts of each v1 cache subtree."""
    root = package_dir / d5.CACHE_REL_ROOT
    buckets = {
        "blobs": root / "blobs",
        "generations": root / "generations",
        "outputs": root / "outputs",
        "wasm_fragments": root / "wasm-fragments",
    }
    out: dict[str, int] = {
        "exists": int(root.is_dir()),
        "total_bytes": 0,
        "total_files": 0,
        "pins": 0,
    }
    for name, subdir in buckets.items():
        s_bytes = 0
        s_files = 0
        if subdir.is_dir():
            for fp in subdir.rglob("*"):
                if fp.is_file():
                    s_bytes += fp.stat().st_size
                    s_files += 1
        out[f"{name}_bytes"] = s_bytes
        out[f"{name}_files"] = s_files
        out["total_bytes"] += s_bytes
        out["total_files"] += s_files
    pins_dir = root / "pins"
    if pins_dir.is_dir():
        out["pins"] = sum(1 for fp in pins_dir.iterdir() if fp.is_file())
    if root.is_dir():
        for name in ("head.json", "commit.lock"):
            fp = root / name
            if fp.is_file():
                out["total_bytes"] += fp.stat().st_size
                out["total_files"] += 1
    return out


def parse_fragment_stats(stats_path: pathlib.Path) -> dict[str, Any] | None:
    """Parse JSON emitted by `FABER_WASM_FRAGMENT_STATS_FILE`, if present."""
    if not stats_path.is_file():
        return None
    raw = json.loads(stats_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"expected JSON object in fragment stats file {stats_path}")
    return raw


def evaluate_l4_invariants(
    scenario: str,
    phase_counts: dict[str, Any],
    fragment_stats: dict[str, Any] | None,
    store_breakdown: dict[str, int],
    *,
    expected_modules: int,
    expected_wasm_sha256: str | None,
    actual_wasm_sha256: str | None,
    returncode: int,
    max_unkeyed_lowered_on_revert: int = 0,
) -> dict[str, bool]:
    """Check strict fail-closed L1/L3 invariants for each L4 benchmark scenario."""
    pre = phase_counts.get("preflight", {})
    prep = phase_counts.get("prepare", {})
    tr = phase_counts.get("transport", {})
    pl = phase_counts.get("plugin", {})
    ic = phase_counts.get("ir_cache", {})

    checks: dict[str, bool] = {
        "exit_zero": returncode == 0,
        "wasm_sha256_matches_oracle": (
            expected_wasm_sha256 is not None
            and actual_wasm_sha256 is not None
            and actual_wasm_sha256 == expected_wasm_sha256
        ),
        "zero_lingering_pins": store_breakdown.get("pins", 0) == 0,
    }

    if scenario == "clean":
        checks["cache_disabled"] = ic.get("enabled") is False
        checks["no_store_created"] = store_breakdown.get("exists", 0) == 0
        checks["plugin_launched_once"] = pl.get("launches") == 1
        checks["no_fragment_stats"] = fragment_stats is None
    elif scenario in L1_HIT_SCENARIOS:
        checks["cache_enabled"] = ic.get("enabled") is True
        checks["exact_hit"] = ic.get("exact_hits") == 1
        checks["zero_plugin_launches"] = pl.get("launches") == 0
        checks["zero_preflight_analyses"] = pre.get("analyses") == 0
        checks["zero_modules_analyzed"] = pre.get("modules_analyzed") == 0
        checks["zero_hir_encodes"] = prep.get("hir_snapshots_encoded") == 0
        checks["zero_transport_docs"] = tr.get("document_writes") == 0
        checks["zero_blob_writes"] = ic.get("blobs_written") == 0
        checks["no_fragment_stats_on_l1_hit"] = fragment_stats is None
    elif scenario == "cold":
        checks["cache_enabled"] = ic.get("enabled") is True
        checks["exact_miss"] = ic.get("exact_hits") == 0
        checks["published_generation"] = ic.get("generations_published") == 1
        checks["plugin_launched_once"] = pl.get("launches") == 1
        checks["fragment_stats_present"] = fragment_stats is not None
        if fragment_stats is not None:
            checks["frag_zero_hits"] = fragment_stats.get("hits") == 0
            checks["frag_all_missed"] = fragment_stats.get("misses") == expected_modules
            checks["frag_all_stored"] = fragment_stats.get("stored_modules") == expected_modules
            checks["frag_zero_corrupt"] = fragment_stats.get("corrupt_fallbacks") == 0
            checks["frag_zero_skipped_funcs"] = fragment_stats.get("skipped_funcs") == 0
            checks["frag_positive_lowered_funcs"] = int(fragment_stats.get("lowered_funcs") or 0) > 0
    elif scenario in EDIT_SCENARIOS:
        checks["cache_enabled"] = ic.get("enabled") is True
        checks["exact_miss"] = ic.get("exact_hits") == 0
        checks["plugin_launched_once"] = pl.get("launches") == 1
        checks["fragment_stats_present"] = fragment_stats is not None
        if fragment_stats is not None:
            checks["frag_unchanged_hit"] = fragment_stats.get("hits") == expected_modules - 1
            checks["frag_one_miss"] = fragment_stats.get("misses") == 1
            checks["frag_zero_corrupt"] = fragment_stats.get("corrupt_fallbacks") == 0
            checks["frag_skipped_funcs_positive"] = int(fragment_stats.get("skipped_funcs") or 0) > 0
            checks["frag_lowered_funcs_positive"] = int(fragment_stats.get("lowered_funcs") or 0) > 0
    elif scenario == "revert":
        checks["cache_enabled"] = ic.get("enabled") is True
        checks["plugin_launched_once"] = pl.get("launches") == 1
        checks["fragment_stats_present"] = fragment_stats is not None
        if fragment_stats is not None:
            checks["frag_all_hit"] = fragment_stats.get("hits") == expected_modules
            checks["frag_zero_misses"] = fragment_stats.get("misses") == 0
            checks["frag_zero_corrupt"] = fragment_stats.get("corrupt_fallbacks") == 0
            checks["frag_lowered_within_unkeyed"] = (
                int(fragment_stats.get("lowered_funcs") or 0) <= max_unkeyed_lowered_on_revert
            )
            checks["frag_skipped_funcs_positive"] = int(fragment_stats.get("skipped_funcs") or 0) > 0
    else:
        raise ValueError(f"unknown scenario: {scenario!r}")

    return checks


def _run_build_with_stats(
    *,
    faber_path: str,
    base_env: dict[str, str],
    vendor_home: pathlib.Path,
    package_dir: pathlib.Path,
    out_dir: pathlib.Path,
    ir_cache: bool,
    repeat: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> dict[str, Any]:
    d5._clear_dir(out_dir)
    run_env = dict(base_env)
    run_env.pop(d5.IR_CACHE_ENV, None)
    run_env.pop(d5.IR_CACHE_BYPASS_ENV, None)
    run_env.pop(FRAGMENT_STATS_ENV, None)
    if ir_cache:
        run_env[d5.IR_CACHE_ENV] = "1"

    with tempfile.TemporaryDirectory(prefix="faber-l4-stats-") as tmp:
        tmp_root = pathlib.Path(tmp)
        counts_path = tmp_root / "phase_counts.json"
        frag_stats_path = tmp_root / "fragment_stats.json"
        run_env[d5.PHASE_COUNTS_ENV] = str(counts_path)
        if ir_cache:
            run_env[FRAGMENT_STATS_ENV] = str(frag_stats_path)

        cmd = [
            faber_path,
            "build",
            "--target",
            "wasm",
            "--package",
            "--library-home",
            str(vendor_home),
            "-o",
            str(out_dir),
            str(package_dir),
        ]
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
        phase_counts = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else {}
        frag_stats = parse_fragment_stats(frag_stats_path)

    breakdown = snapshot_store_breakdown(package_dir)
    wasm_files = sorted(out_dir.glob("*.wasm"))
    wasm_path = wasm_files[0] if wasm_files else None
    wasm_bytes = wasm_path.stat().st_size if wasm_path is not None else None
    wasm_sha256 = (
        hashlib.sha256(wasm_path.read_bytes()).hexdigest() if wasm_path is not None else None
    )
    return {
        "metrics": dataclasses.asdict(metrics),
        "stdout": stdout,
        "stderr": stderr,
        "phase_counts": phase_counts,
        "fragment_stats": frag_stats,
        "store_breakdown": breakdown,
        "wasm_path": str(wasm_path) if wasm_path is not None else None,
        "wasm_bytes": wasm_bytes,
        "wasm_sha256": wasm_sha256,
    }


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mib(b: int | float) -> float:
    return float(b) / float(base.MIB)


def _gib(b: int | float) -> float:
    return float(b) / float(base.GIB)


def summarize_scenario(scenario: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = [float(r["metrics"]["elapsed_s"]) for r in runs]
    peak_rss = [int(r["metrics"]["concurrent_peak_rss_bytes"]) for r in runs]
    parent_rss = [int(r["metrics"]["parent_peak_rss_bytes"]) for r in runs]
    child_rss = [int(r["metrics"]["child_peak_rss_bytes"]) for r in runs]
    swap_d = [float(r["metrics"]["swap_delta_mib"]) for r in runs]
    last = runs[-1]
    shas = sorted({r["wasm_sha256"] for r in runs if r["wasm_sha256"] is not None})
    all_checks_ok = all(all(r["invariants"].values()) for r in runs)
    all_runtime_ok = all(bool(r.get("runtime_verified")) for r in runs)
    return {
        "scenario": scenario,
        "repeat_count": len(runs),
        "median_s": base._median(elapsed),
        "raw_elapsed_s": [round(x, 4) for x in elapsed],
        "peak_pgid_rss_mib": round(_mib(max(peak_rss)), 1),
        "parent_peak_rss_mib": round(_mib(max(parent_rss)), 1),
        "child_peak_rss_mib": round(_mib(max(child_rss)), 1),
        "max_swap_delta_mib": round(max(swap_d), 1),
        "wasm_bytes": last["wasm_bytes"],
        "wasm_sha256": last["wasm_sha256"],
        "unique_wasm_sha256_count": len(shas),
        "plugin_launches": int(last["phase_counts"].get("plugin", {}).get("launches") or 0),
        "exact_hits": int(last["phase_counts"].get("ir_cache", {}).get("exact_hits") or 0),
        "preflight_analyses": int(last["phase_counts"].get("preflight", {}).get("analyses") or 0),
        "modules_analyzed": int(last["phase_counts"].get("preflight", {}).get("modules_analyzed") or 0),
        "modules_skipped_frontend": int(
            last["phase_counts"].get("preflight", {}).get("modules_skipped_frontend") or 0
        ),
        "modules_reloaded_lazy": int(
            last["phase_counts"].get("preflight", {}).get("modules_reloaded_lazy") or 0
        ),
        "hir_snapshots_encoded": int(
            last["phase_counts"].get("prepare", {}).get("hir_snapshots_encoded") or 0
        ),
        "transport_document_writes": int(
            last["phase_counts"].get("transport", {}).get("document_writes") or 0
        ),
        "transport_modules_reused": int(
            last["phase_counts"].get("ir_cache", {}).get("transport_modules_reused") or 0
        ),
        "last_frontend_skip_reason": last["phase_counts"]
        .get("ir_cache", {})
        .get("last_frontend_skip_reason"),
        "fragment_stats": last["fragment_stats"],
        "store_breakdown": last["store_breakdown"],
        "all_invariants_passed": all_checks_ok,
        "all_runtime_verified": all_runtime_ok,
    }


def _collect_oracle_hashes(
    *,
    faber_path: str,
    base_env: dict[str, str],
    vendor_home: pathlib.Path,
    oracle_pkg: pathlib.Path,
    out_dir: pathlib.Path,
    profile: base.Profile,
    expectations: dict[str, EditExpectation],
    node_path: str,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> tuple[dict[str, str], dict[str, int]]:
    """Build clean (uncached) oracle `.wasm` binaries for every cumulative edit state."""
    oracle_shas: dict[str, str] = {}
    oracle_bytes: dict[str, int] = {}
    for state in ("clean", "leaf_body_edit", "mid_body_edit", "root_body_edit"):
        if state != "clean":
            apply_diamond_body_edit(oracle_pkg, profile, state)
        res = _run_build_with_stats(
            faber_path=faber_path,
            base_env=base_env,
            vendor_home=vendor_home,
            package_dir=oracle_pkg,
            out_dir=out_dir,
            ir_cache=False,
            repeat=0,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        if res["metrics"]["returncode"] != 0 or res["metrics"]["aborted_reason"] is not None:
            raise RuntimeError(
                f"clean oracle failed for {profile.label} {state}: {res['metrics']['aborted_reason']}"
            )
        exp = expectations[state]
        base.verify_wasm_runtime(
            node_path,
            pathlib.Path(res["wasm_path"]),
            exp.expected_checksum,
            exp.expected_answers,
        )
        oracle_shas[state] = res["wasm_sha256"]
        oracle_bytes[state] = res["wasm_bytes"]
    return oracle_shas, oracle_bytes


def run_profile(
    profile: base.Profile,
    *,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    complexity_budget: int | None,
) -> dict[str, Any]:
    print(f"\n[PROFILE] {profile.label} (modules={profile.local_modules}, repeats={repeats})", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"faber-l4-{profile.label}-") as tmp:
        root = pathlib.Path(tmp)
        vendor_home, template_pkg, fstats = base.build_diamond_fixture(root / "template", profile)
        if complexity_budget is not None:
            d5._apply_complexity_budget_override(template_pkg, complexity_budget)
        expectations = compute_edit_expectations(profile, fstats)

        home_dir = root / "home"
        base_env = d5._setup_plugin_home(home_dir, plugin_path)

        # 1. Build isolated clean oracles for every edit state.
        oracle_pkg = root / "oracle_pkg"
        shutil.copytree(template_pkg, oracle_pkg)
        oracle_shas, oracle_bytes = _collect_oracle_hashes(
            faber_path=faber_path,
            base_env=base_env,
            vendor_home=vendor_home,
            oracle_pkg=oracle_pkg,
            out_dir=root / "oracle_out",
            profile=profile,
            expectations=expectations,
            node_path=node_path,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        print(
            f"  [oracle] verified 4 clean states (base={oracle_bytes['clean']:,}B {oracle_shas['clean'][:12]})",
            flush=True,
        )

        # Save baseline files for exact revert.
        revert_files = [
            "src/core/leaf.fab",
            f"src/mid/branch_{_mid_branch_index(profile)}/helper.fab",
            "src/main.fab",
        ]
        baseline_contents = {
            rel: (template_pkg / rel).read_bytes() for rel in revert_files
        }

        by_scenario: dict[str, list[dict[str, Any]]] = {sc: [] for sc in SCENARIO_ORDER}
        expected_oracle_for_scenario = {
            "clean": oracle_shas["clean"],
            "cold": oracle_shas["clean"],
            "warm_noop": oracle_shas["clean"],
            "leaf_body_edit": oracle_shas["leaf_body_edit"],
            "mid_body_edit": oracle_shas["mid_body_edit"],
            "root_body_edit": oracle_shas["root_body_edit"],
            "revert": oracle_shas["clean"],
            "revert_warm": oracle_shas["clean"],
        }

        # 2. Run repeated end-to-end sequences on fresh package copies.
        for rep in range(1, repeats + 1):
            clean_pkg = root / f"clean_r{rep}"
            shutil.copytree(template_pkg, clean_pkg)
            clean_out = root / f"clean_out_r{rep}"

            pkg = root / f"work_r{rep}"
            shutil.copytree(template_pkg, pkg)
            out_dir = root / f"out_r{rep}"

            for sc in SCENARIO_ORDER:
                if sc in EDIT_SCENARIOS:
                    apply_diamond_body_edit(pkg, profile, sc)
                elif sc == "revert":
                    for rel, data in baseline_contents.items():
                        (pkg / rel).write_bytes(data)

                is_clean = sc == "clean"
                res = _run_build_with_stats(
                    faber_path=faber_path,
                    base_env=base_env,
                    vendor_home=vendor_home,
                    package_dir=clean_pkg if is_clean else pkg,
                    out_dir=clean_out if is_clean else out_dir,
                    ir_cache=not is_clean,
                    repeat=rep,
                    sample_ms=sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=max_swap_delta_mib,
                    timeout_s=timeout_s,
                )

                exp_sha = expected_oracle_for_scenario[sc]
                invariants = evaluate_l4_invariants(
                    sc,
                    res["phase_counts"],
                    res["fragment_stats"],
                    res["store_breakdown"],
                    expected_modules=profile.local_modules,
                    expected_wasm_sha256=exp_sha,
                    actual_wasm_sha256=res["wasm_sha256"],
                    returncode=res["metrics"]["returncode"],
                    # Diamond fixtures import 1 embedded external provider function
                    # (`extlib:badge::tag()`) that intentionally lacks a local `module_digest`.
                    max_unkeyed_lowered_on_revert=1,
                )
                runtime_verified = False
                runtime_error: str | None = None
                if res["wasm_path"] is not None and res["metrics"]["returncode"] == 0:
                    exp = expectations[sc]
                    try:
                        base.verify_wasm_runtime(
                            node_path,
                            pathlib.Path(res["wasm_path"]),
                            exp.expected_checksum,
                            exp.expected_answers,
                        )
                        runtime_verified = True
                    except Exception as exc:  # noqa: BLE001
                        runtime_error = str(exc)

                entry = {
                    "metrics": res["metrics"],
                    "phase_counts": res["phase_counts"],
                    "fragment_stats": res["fragment_stats"],
                    "store_breakdown": res["store_breakdown"],
                    "wasm_bytes": res["wasm_bytes"],
                    "wasm_sha256": res["wasm_sha256"],
                    "invariants": invariants,
                    "runtime_verified": runtime_verified,
                    "runtime_error": runtime_error,
                }
                by_scenario[sc].append(entry)

                frag = res["fragment_stats"]
                frag_desc = (
                    f"frag={frag.get('hits')}/{frag.get('misses')}"
                    f"(skip={frag.get('skipped_funcs')},low={frag.get('lowered_funcs')},corrupt={frag.get('corrupt_fallbacks')})"
                    if frag is not None
                    else "frag=-"
                )
                pl_launches = res["phase_counts"].get("plugin", {}).get("launches")
                ok_tag = "OK" if (all(invariants.values()) and runtime_verified) else "FAIL"
                failed = [k for k, v in invariants.items() if not v]
                if runtime_error:
                    failed.append(f"runtime:{runtime_error[:80]}")
                fail_suffix = f" FAILED={failed}" if failed else ""
                print(
                    f"  r{rep} {sc:<15} {res['metrics']['elapsed_s']:6.3f}s "
                    f"pgid={_mib(res['metrics']['concurrent_peak_rss_bytes']):6.1f}M "
                    f"(p={_mib(res['metrics']['parent_peak_rss_bytes']):5.1f}M,"
                    f"c={_mib(res['metrics']['child_peak_rss_bytes']):6.1f}M) "
                    f"swap={res['metrics']['swap_delta_mib']:+.1f}M "
                    f"plugin={pl_launches} {frag_desc} [{ok_tag}]{fail_suffix}",
                    flush=True,
                )

        summaries = {sc: summarize_scenario(sc, by_scenario[sc]) for sc in SCENARIO_ORDER}
        clean_med = summaries["clean"]["median_s"]
        cold_med = summaries["cold"]["median_s"]
        warm_med = summaries["warm_noop"]["median_s"]
        speedups = {
            "warm_vs_clean": round(clean_med / warm_med, 2) if warm_med > 0 else None,
            "warm_vs_cold": round(cold_med / warm_med, 2) if warm_med > 0 else None,
            "leaf_vs_clean": (
                round(clean_med / summaries["leaf_body_edit"]["median_s"], 2)
                if summaries["leaf_body_edit"]["median_s"] > 0
                else None
            ),
            "revert_vs_clean": (
                round(clean_med / summaries["revert"]["median_s"], 2)
                if summaries["revert"]["median_s"] > 0
                else None
            ),
        }

        return {
            "profile": {"label": profile.label, **dataclasses.asdict(profile)},
            "fixture": dataclasses.asdict(fstats),
            "oracle_sha256": oracle_shas,
            "oracle_bytes": oracle_bytes,
            "speedups": speedups,
            "summaries": summaries,
            "runs": by_scenario,
        }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    for prof in report["profiles"]:
        p = prof["profile"]
        mods = prof["fixture"]["local_modules"]
        lines.append(f"### `{p['label']}` ({mods} modules)")
        lines.append("")
        lines.append(
            "| Scenario | Median (s) | Raw Repeats (s) | Peak PGID (MiB) | Parent / Child (MiB) | "
            "Swap Δ (MiB) | Plugin | `A / S / L` | Enc / Docs | Frag `H / M` | Funcs `skip / low` | "
            "Corrupt | `.wasm` SHA-256 | Parity |"
        )
        lines.append(
            "| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |"
        )
        for sc in SCENARIO_ORDER:
            s = prof["summaries"][sc]
            frag = s.get("fragment_stats")
            if frag is not None:
                f_hm = f"`{frag.get('hits')} / {frag.get('misses')}`"
                f_sl = f"`{frag.get('skipped_funcs')} / {frag.get('lowered_funcs')}`"
                f_cor = str(frag.get("corrupt_fallbacks"))
            else:
                f_hm = f_sl = f_cor = "—"
            raw_str = ", ".join(f"{v:.3f}" for v in s["raw_elapsed_s"])
            sha_short = f"`{s['wasm_sha256'][:12]}`" if s["wasm_sha256"] else "—"
            parity = "PASS" if (s["all_invariants_passed"] and s["all_runtime_verified"]) else "FAIL"
            lines.append(
                f"| `{sc}` | {s['median_s']:.3f} | `{raw_str}` | {s['peak_pgid_rss_mib']:.1f} | "
                f"`{s['parent_peak_rss_mib']:.1f} / {s['child_peak_rss_mib']:.1f}` | "
                f"{s['max_swap_delta_mib']:+.1f} | {s['plugin_launches']} | "
                f"`{s['modules_analyzed']} / {s['modules_skipped_frontend']} / {s['modules_reloaded_lazy']}` | "
                f"`{s['hir_snapshots_encoded']} / {s['transport_document_writes']}` | "
                f"{f_hm} | {f_sl} | {f_cor} | {sha_short} | {parity} |"
            )
        lines.append("")
    return "\n".join(lines)


def _git_revision() -> str:
    r = subprocess.run(
        ["git", "-C", str(HERE), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faber", required=True, help="Path to matched faber binary")
    ap.add_argument("--plugin", required=True, help="Path to matched faber-emit-wasm binary")
    ap.add_argument("--node", default="node", help="Path to node binary (default: node)")
    ap.add_argument("--profiles", default=DEFAULT_PROFILES, help=f"Comma-separated profiles (default: {DEFAULT_PROFILES})")
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help=f"Repeats per profile (default: {DEFAULT_REPEATS})")
    ap.add_argument("--sample-ms", type=int, default=DEFAULT_SAMPLE_MS, help=f"RSS polling interval ms (default: {DEFAULT_SAMPLE_MS})")
    ap.add_argument("--max-rss-gib", type=float, default=DEFAULT_MAX_RSS_GIB, help="PGID RSS abort cap GiB")
    ap.add_argument("--max-swap-delta-mib", type=float, default=DEFAULT_MAX_SWAP_DELTA_MIB, help="Swap delta cap MiB")
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="Per-build timeout seconds")
    ap.add_argument("--complexity-budget", type=int, default=DEFAULT_COMPLEXITY_BUDGET, help="Ephemeral [check] complexity-budget override (pass 0 to disable)")
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Write JSON report")
    ap.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Write Markdown tables")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    faber_path = str(pathlib.Path(shutil.which(args.faber) or args.faber).resolve())
    plugin_path = pathlib.Path(shutil.which(args.plugin) or args.plugin).resolve()
    node_path = shutil.which(args.node) or args.node
    profiles = base._parse_profiles(args.profiles)
    max_rss_bytes = int(args.max_rss_gib * base.GIB)
    budget = args.complexity_budget if args.complexity_budget and args.complexity_budget > 0 else None

    faber_ver = subprocess.run([faber_path, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    caps = json.loads(subprocess.run([str(plugin_path), "capabilities"], capture_output=True, text=True, check=True).stdout)
    faber_sha = _file_sha256(pathlib.Path(faber_path))
    plugin_sha = _file_sha256(plugin_path)

    print(
        f"[INFO] rev={_git_revision()[:12]} faber={faber_ver} ({faber_sha[:12]}) "
        f"plugin=({plugin_sha[:12]}) hir_schema={caps.get('schema_versions', {}).get('hir')} "
        f"profiles={[p.label for p in profiles]} repeats={args.repeats}",
        flush=True,
    )

    profile_reports: list[dict[str, Any]] = []
    all_ok = True
    for profile in profiles:
        pr = run_profile(
            profile,
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            repeats=args.repeats,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
            complexity_budget=budget,
        )
        profile_reports.append(pr)
        for sc in SCENARIO_ORDER:
            s = pr["summaries"][sc]
            if not (s["all_invariants_passed"] and s["all_runtime_verified"]):
                all_ok = False

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_revision": _git_revision(),
        "faber_version": faber_ver,
        "faber_sha256": faber_sha,
        "plugin_sha256": plugin_sha,
        "plugin_capabilities": caps,
        "node_version": d5._node_version(node_path),
        "host": d5._host_metadata(),
        "complexity_budget": budget,
        "repeats": args.repeats,
        "sample_ms": args.sample_ms,
        "max_rss_gib": args.max_rss_gib,
        "max_swap_delta_mib": args.max_swap_delta_mib,
        "all_passed": all_ok,
        "profiles": profile_reports,
    }

    # Strip absolute local temp paths from serialized JSON.
    for pr in report["profiles"]:
        for runs in pr["runs"].values():
            for entry in runs:
                entry.pop("wasm_path", None)

    md = render_markdown(report)
    print("\n" + md + "\n", flush=True)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
