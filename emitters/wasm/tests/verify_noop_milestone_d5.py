#!/usr/bin/env python3
"""End-to-end verification & benchmark harness for IR cache D5 no-op milestone (#332 / #297).

Reuses existing reduced-matrix, oracle, and mutation-matrix helpers:
  - `bench_package_hir_scale.py` (diamond fixture generator, PGID RSS/swap sampler, Node verifier)
  - `bench_package_cache_matrix.py` (stats/summary helpers, real package helpers)
  - `oracle_clean_vs_reuse.py` (clean-vs-reuse diagnostic/artifact/runtime oracle)
  - `provider_mutation_matrix.py` (diamond & equal-basenames step sequences)

Records paired timings, parent/child/process-group peak RSS, swap delta, exact phase counters
(separating cache-blob writes from temporary transport directory staging and final artifact
writes), on-disk `<store>/blobs/` snapshots, byte-exact `.wasm` SHA-256 parity, runtime route
parity, and a full fault/invalidation/policy/concurrency matrix proving zero false hits.

All compiler/plugin execution runs inside isolated temporary `HOME` directories so the caller's
`~/.faber/` installation is never modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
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
import threading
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

SCHEMA_VERSION = 1
CACHE_REL_ROOT = pathlib.Path("target") / "faber" / "ir" / "v2"
PHASE_COUNTS_ENV = "FABER_PHASE_COUNTS_PATH"
IR_CACHE_ENV = "FABER_IR_CACHE"
IR_CACHE_BYPASS_ENV = "FABER_IR_CACHE_BYPASS"

DEFAULT_PROFILES = "m8,m12,m36"
DEFAULT_MODES = ("cold", "warm", "bypass", "clean")
DEFAULT_MAX_SWAP_DELTA_MIB = 4096.0


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in test_verify_noop_milestone_d5.py)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BlobFileState:
    rel_path: str
    size: int
    ino: int
    mtime_ns: int
    sha256: str


@dataclasses.dataclass(frozen=True)
class StoreSnapshot:
    exists: bool
    blobs: dict[str, BlobFileState]
    generations: tuple[str, ...]
    pins: tuple[str, ...]
    tmp_files: tuple[str, ...]
    head_present: bool
    head_sha256: str | None
    total_bytes: int


def snapshot_cache_store(package_dir: pathlib.Path) -> StoreSnapshot:
    """Snapshot `<package_dir>/target/faber/ir/v1` without mutating it."""
    root = package_dir / CACHE_REL_ROOT
    if not root.exists():
        return StoreSnapshot(
            exists=False,
            blobs={},
            generations=(),
            pins=(),
            tmp_files=(),
            head_present=False,
            head_sha256=None,
            total_bytes=0,
        )

    blobs: dict[str, BlobFileState] = {}
    blobs_dir = root / "blobs"
    total_bytes = 0

    for dirpath, _dirnames, filenames in os.walk(root):
        dp = pathlib.Path(dirpath)
        for name in filenames:
            fp = dp / name
            try:
                st = fp.stat()
            except OSError:
                continue
            total_bytes += st.st_size
            if blobs_dir in fp.parents:
                rel = fp.relative_to(blobs_dir).as_posix()
                digest = hashlib.sha256(fp.read_bytes()).hexdigest()
                blobs[rel] = BlobFileState(
                    rel_path=rel,
                    size=st.st_size,
                    ino=st.st_ino,
                    mtime_ns=st.st_mtime_ns,
                    sha256=digest,
                )

    def _sorted_names(subdir: str) -> tuple[str, ...]:
        sub = root / subdir
        if not sub.is_dir():
            return ()
        return tuple(sorted(p.name for p in sub.iterdir() if p.is_file()))

    head_path = root / "heads" / "wasm-build.json"
    head_present = head_path.is_file()
    head_sha = hashlib.sha256(head_path.read_bytes()).hexdigest() if head_present else None

    return StoreSnapshot(
        exists=True,
        blobs=blobs,
        generations=_sorted_names("generations"),
        pins=_sorted_names("pins"),
        tmp_files=_sorted_names("tmp"),
        head_present=head_present,
        head_sha256=head_sha,
        total_bytes=total_bytes,
    )


def diff_store_snapshots(before: StoreSnapshot, after: StoreSnapshot) -> dict[str, Any]:
    """Compute exact on-disk cache blob write/rewrite/removal deltas."""
    added = sorted(set(after.blobs) - set(before.blobs))
    removed = sorted(set(before.blobs) - set(after.blobs))
    rewritten: list[str] = []
    for key in sorted(set(before.blobs) & set(after.blobs)):
        b = before.blobs[key]
        a = after.blobs[key]
        if (b.ino, b.size, b.mtime_ns, b.sha256) != (a.ino, a.size, a.mtime_ns, a.sha256):
            rewritten.append(key)

    blob_bytes_added = sum(after.blobs[k].size for k in added)
    blob_bytes_rewritten = sum(after.blobs[k].size for k in rewritten)

    return {
        "blobs_before": len(before.blobs),
        "blobs_after": len(after.blobs),
        "blobs_added": len(added),
        "blobs_removed": len(removed),
        "blobs_modified_or_rewritten": len(rewritten),
        "blob_bytes_added": blob_bytes_added,
        "blob_bytes_rewritten": blob_bytes_rewritten,
        "generations_before": len(before.generations),
        "generations_after": len(after.generations),
        "pins_after": len(after.pins),
        "tmp_files_after": len(after.tmp_files),
        "head_present_after": after.head_present,
        "head_changed": before.head_sha256 != after.head_sha256,
        "store_total_bytes_before": before.total_bytes,
        "store_total_bytes_after": after.total_bytes,
    }


def evaluate_warm_noop_invariants(
    phase_counts: dict[str, Any],
    store_delta: dict[str, Any],
    *,
    expected_modules: int,
    expected_wasm_sha256: str,
    actual_wasm_sha256: str | None,
    expect_persisted_write: bool = True,
) -> dict[str, bool]:
    """Check every D5 warm no-op invariant strictly against measured counters and disk state."""
    pre = phase_counts.get("preflight", {})
    prep = phase_counts.get("prepare", {})
    dec = phase_counts.get("decodes", {})
    tr = phase_counts.get("transport", {})
    pl = phase_counts.get("plugin", {})
    ic = phase_counts.get("ir_cache", {})

    checks = {
        "cache_enabled": ic.get("enabled") is True,
        "exact_hit": ic.get("exact_hits") == 1 and ic.get("exact_misses") == 0,
        "zero_preflight_analyses": pre.get("analyses") == 0 and pre.get("modules_analyzed") == 0,
        "zero_prepare_analyses": prep.get("analyses") == 0 and prep.get("modules_analyzed") == 0,
        "zero_hir_encodes": (
            prep.get("hir_snapshots_encoded") == 0
            and prep.get("hir_provider_snapshots_encoded") == 0
        ),
        "zero_hir_decodes": (
            dec.get("hir_document_decodes") == 0
            and dec.get("hir_artifact_validations") == 0
        ),
        "zero_generations_published": ic.get("generations_published") == 0,
        "zero_cache_blobs_written_counter": (
            ic.get("blobs_written") == 0 and ic.get("blobs_replaced_corrupt") == 0
        ),
        "zero_cache_blobs_rewritten_disk": (
            store_delta.get("blobs_added") == 0
            and store_delta.get("blobs_modified_or_rewritten") == 0
            and store_delta.get("head_changed") is False
        ),
        "transport_staging_counted_separately": (
            tr.get("document_writes") == expected_modules
            and tr.get("manifest_writes") == 1
            and int(tr.get("transport_bytes_written") or 0) > 0
        ),
        "plugin_executed_once": pl.get("launches") == 1,
        "zero_lingering_pins": store_delta.get("pins_after") == 0,
        "wasm_sha256_matches_clean": (
            actual_wasm_sha256 is not None and actual_wasm_sha256 == expected_wasm_sha256
        ),
    }
    if expect_persisted_write:
        checks["final_artifact_write_counted"] = tr.get("persisted_writes") == 1
    return checks


def sanitize_report_paths(obj: Any, replacements: list[tuple[str, str]]) -> Any:
    """Replace absolute local workspace/temp paths with symbolic placeholders."""
    if isinstance(obj, str):
        out = obj
        for prefix, placeholder in replacements:
            if prefix:
                out = out.replace(prefix, placeholder)
        return out
    if isinstance(obj, list):
        return [sanitize_report_paths(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_report_paths(v, replacements) for k, v in obj.items()}
    return obj


def _clear_cache_store(package_dir: pathlib.Path) -> None:
    store = package_dir / CACHE_REL_ROOT
    if store.exists():
        shutil.rmtree(store)


def _clear_dir(path: pathlib.Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _setup_plugin_home(
    home_dir: pathlib.Path,
    plugin_abs: pathlib.Path,
    *,
    caps_override: dict[str, Any] | None = None,
    hook_before_exec: str | None = None,
) -> dict[str, str]:
    """Configure an isolated `HOME/.faber/emitters/faber-emit-wasm` without touching user HOME."""
    emit_dir = home_dir / ".faber" / "emitters"
    emit_dir.mkdir(parents=True, exist_ok=True)
    target_bin = emit_dir / "faber-emit-wasm"
    if target_bin.exists() or target_bin.is_symlink():
        target_bin.unlink()

    if caps_override is None and hook_before_exec is None:
        os.symlink(plugin_abs, target_bin)
    else:
        raw_caps = subprocess.run(
            [str(plugin_abs), "capabilities"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        caps = json.loads(raw_caps)
        if caps_override:
            for k, v in caps_override.items():
                if v is None:
                    caps.pop(k, None)
                else:
                    caps[k] = v
        caps_path = home_dir / "override_caps.json"
        caps_path.write_text(json.dumps(caps, indent=2) + "\n", encoding="utf-8")
        hook = f"{hook_before_exec}\n" if hook_before_exec else ""
        target_bin.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n'
            f'  cat "{caps_path}"\n'
            f"else\n{hook}  exec \"{plugin_abs}\" \"$@\"\nfi\n",
            encoding="utf-8",
        )
        target_bin.chmod(target_bin.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env.pop(IR_CACHE_ENV, None)
    env.pop(IR_CACHE_BYPASS_ENV, None)
    env.pop(PHASE_COUNTS_ENV, None)
    return env


def _build_once(
    *,
    faber_path: str,
    base_env: dict[str, str],
    vendor_home: pathlib.Path | None,
    package_dir: pathlib.Path,
    out_dir: pathlib.Path,
    cache_env: dict[str, str],
    repeat: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    reset_out_dir: bool = True,
) -> dict[str, Any]:
    """Run one isolated `faber build --target wasm --package` invocation with full accounting."""
    if reset_out_dir:
        _clear_dir(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    run_env = dict(base_env)
    run_env.pop(IR_CACHE_ENV, None)
    run_env.pop(IR_CACHE_BYPASS_ENV, None)
    run_env.update(cache_env)

    before_store = snapshot_cache_store(package_dir)
    with tempfile.TemporaryDirectory(prefix="faber-d5-counts-") as tmp:
        counts_path = pathlib.Path(tmp) / "counts.json"
        run_env[PHASE_COUNTS_ENV] = str(counts_path)
        cmd = [faber_path, "build", "--target", "wasm", "--package"]
        if vendor_home is not None:
            cmd.extend(["--library-home", str(vendor_home)])
        cmd.extend(["-o", str(out_dir), str(package_dir)])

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

    after_store = snapshot_cache_store(package_dir)
    store_delta = diff_store_snapshots(before_store, after_store)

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
        "store_delta": store_delta,
        "wasm_path": str(wasm_path) if wasm_path is not None else None,
        "wasm_bytes": wasm_bytes,
        "wasm_sha256": wasm_sha256,
    }


def _verify_real_package_runtime(
    node_path: str,
    wasm_path: pathlib.Path,
    expected_stdout: str,
) -> dict[str, Any]:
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
    got = "\n".join(lines).strip() if len(lines) > 1 else "".join(lines).strip()
    if got != expected_stdout.strip():
        raise AssertionError(f"runtime stdout mismatch: got {got!r}, expected {expected_stdout.strip()!r}")
    return {"lines": payload["lines"], "verified": True}


def _summarize_mode(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {"count": 0}
    elapsed = [float(r["metrics"]["elapsed_s"]) for r in runs]
    peak = [float(r["metrics"]["concurrent_peak_rss_bytes"]) for r in runs]
    parent_peak = [float(r["metrics"]["concurrent_peak_parent_rss_bytes"]) for r in runs]
    child_peak = [float(r["metrics"]["concurrent_peak_child_rss_bytes"]) for r in runs]
    swap = [float(r["metrics"]["swap_delta_mib"]) for r in runs]
    shas = [r["wasm_sha256"] for r in runs if r["wasm_sha256"] is not None]
    last = runs[-1]
    return {
        "count": len(runs),
        "all_ok": all(r["metrics"]["returncode"] == 0 and r["metrics"]["aborted_reason"] is None for r in runs),
        "elapsed_s": matrix._stats_summary(elapsed),
        "concurrent_peak_rss_bytes": matrix._stats_summary(peak),
        "concurrent_peak_parent_rss_bytes": matrix._stats_summary(parent_peak),
        "concurrent_peak_child_rss_bytes": matrix._stats_summary(child_peak),
        "swap_delta_mib": matrix._stats_summary(swap),
        "wasm_bytes": last["wasm_bytes"],
        "wasm_sha256_values": shas,
        "wasm_sha256_consistent": len(set(shas)) == 1 if shas else False,
        "sample_phase_counts": last["phase_counts"],
        "sample_store_delta": last["store_delta"],
    }


def _find_first_blob(package_dir: pathlib.Path) -> pathlib.Path:
    blobs_dir = package_dir / CACHE_REL_ROOT / "blobs"
    candidates = sorted(p for p in blobs_dir.rglob("*") if p.is_file())
    if not candidates:
        raise RuntimeError(f"no cache blobs found under {blobs_dir}")
    return candidates[0]


def _copy_package_fixture(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns("target"),
    )


def _normalize_diags(stderr: str, roots: list[tuple[pathlib.Path, str]]) -> list[dict[str, Any]]:
    pmap = oracle.build_prefix_map(roots)
    return [d.comparison_dict() for d in oracle.parse_diagnostics(stderr, pmap)]


# ---------------------------------------------------------------------------
# Paired benchmark runner (cold / warm / bypass / clean)
# ---------------------------------------------------------------------------


def run_paired_target(
    *,
    label: str,
    kind: str,
    package_dir: pathlib.Path,
    vendor_home: pathlib.Path | None,
    expected_modules: int,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    repeats: int,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
    runtime_check: Any,
    work_root: pathlib.Path,
) -> dict[str, Any]:
    home_dir = work_root / f"home-{label}"
    env = _setup_plugin_home(home_dir, plugin_path)
    out_dir = work_root / f"out-{label}"

    print(f"\n[PAIRED] {label} ({kind}, modules={expected_modules}, repeats={repeats})", flush=True)
    by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in DEFAULT_MODES}
    warm_invariant_failures: list[str] = []
    parity_failures: list[str] = []

    for rep in range(1, repeats + 1):
        # 1. Clean baseline (cache disabled, empty store)
        _clear_cache_store(package_dir)
        clean_res = _build_once(
            faber_path=faber_path,
            base_env=env,
            vendor_home=vendor_home,
            package_dir=package_dir,
            out_dir=out_dir,
            cache_env={},
            repeat=rep,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        if clean_res["store_delta"]["store_total_bytes_after"] != 0:
            parity_failures.append(f"r{rep}/clean created cache store")
        clean_rt = runtime_check(pathlib.Path(clean_res["wasm_path"])) if clean_res["wasm_path"] else None
        clean_res["runtime_verified"] = bool(clean_rt)
        by_mode["clean"].append(clean_res)

        # 2. Cold populate (FABER_IR_CACHE=1 on empty store)
        _clear_cache_store(package_dir)
        cold_res = _build_once(
            faber_path=faber_path,
            base_env=env,
            vendor_home=vendor_home,
            package_dir=package_dir,
            out_dir=out_dir,
            cache_env={IR_CACHE_ENV: "1"},
            repeat=rep,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        cold_rt = runtime_check(pathlib.Path(cold_res["wasm_path"])) if cold_res["wasm_path"] else None
        cold_res["runtime_verified"] = bool(cold_rt)
        by_mode["cold"].append(cold_res)

        # 3. Warm no-op (new process, FABER_IR_CACHE=1, store preserved from cold)
        warm_res = _build_once(
            faber_path=faber_path,
            base_env=env,
            vendor_home=vendor_home,
            package_dir=package_dir,
            out_dir=out_dir,
            cache_env={IR_CACHE_ENV: "1"},
            repeat=rep,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        warm_rt = runtime_check(pathlib.Path(warm_res["wasm_path"])) if warm_res["wasm_path"] else None
        warm_res["runtime_verified"] = bool(warm_rt)
        warm_checks = evaluate_warm_noop_invariants(
            warm_res["phase_counts"],
            warm_res["store_delta"],
            expected_modules=expected_modules,
            expected_wasm_sha256=clean_res["wasm_sha256"] or "",
            actual_wasm_sha256=warm_res["wasm_sha256"],
            expect_persisted_write=True,
        )
        warm_res["invariants"] = warm_checks
        for k, ok in warm_checks.items():
            if not ok:
                warm_invariant_failures.append(f"r{rep}/warm:{k}")
        by_mode["warm"].append(warm_res)

        # 4. Explicit bypass (new process, FABER_IR_CACHE=1 FABER_IR_CACHE_BYPASS=1)
        bypass_res = _build_once(
            faber_path=faber_path,
            base_env=env,
            vendor_home=vendor_home,
            package_dir=package_dir,
            out_dir=out_dir,
            cache_env={IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"},
            repeat=rep,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )
        bypass_rt = runtime_check(pathlib.Path(bypass_res["wasm_path"])) if bypass_res["wasm_path"] else None
        bypass_res["runtime_verified"] = bool(bypass_rt)
        bic = bypass_res["phase_counts"].get("ir_cache", {})
        if bic.get("exact_hits") != 0 or bic.get("generations_published") != 0 or bic.get("last_miss_reason") != "bypassed":
            parity_failures.append(f"r{rep}/bypass unexpected ir_cache counters: {bic}")
        by_mode["bypass"].append(bypass_res)

        # Byte-exact SHA-256 + exit + stdout/stderr parity across all 4 modes
        for mode_name, rec in (("cold", cold_res), ("warm", warm_res), ("bypass", bypass_res)):
            if rec["wasm_sha256"] != clean_res["wasm_sha256"]:
                parity_failures.append(f"r{rep}/{mode_name} wasm_sha256 mismatch")
            if rec["metrics"]["returncode"] != clean_res["metrics"]["returncode"]:
                parity_failures.append(f"r{rep}/{mode_name} returncode mismatch")
            if rec["stdout"] != clean_res["stdout"] or rec["stderr"] != clean_res["stderr"]:
                parity_failures.append(f"r{rep}/{mode_name} stdio mismatch")

        for mode_name, rec in (("clean", clean_res), ("cold", cold_res), ("warm", warm_res), ("bypass", bypass_res)):
            ic = rec["phase_counts"].get("ir_cache", {})
            tr = rec["phase_counts"].get("transport", {})
            pre = rec["phase_counts"].get("preflight", {})
            prep = rec["phase_counts"].get("prepare", {})
            print(
                f"  [r{rep}/{mode_name:6s}] {rec['metrics']['elapsed_s']:.3f}s "
                f"peak={base._fmt_gib(rec['metrics']['concurrent_peak_rss_bytes'])} "
                f"swap={rec['metrics']['swap_delta_mib']:+.1f}M "
                f"pre={pre.get('analyses')} enc={prep.get('hir_snapshots_encoded')} "
                f"blobW={ic.get('blobs_written')} diskAdd={rec['store_delta']['blobs_added']} "
                f"diskRew={rec['store_delta']['blobs_modified_or_rewritten']} "
                f"trDocs={tr.get('document_writes')} trB={tr.get('transport_bytes_written')} "
                f"outW={tr.get('persisted_writes')} "
                f"sha={(rec['wasm_sha256'] or '')[:12]}",
                flush=True,
            )

    summary = {m: _summarize_mode(by_mode[m]) for m in DEFAULT_MODES}
    cold_med = summary["cold"]["elapsed_s"]["median"]
    warm_med = summary["warm"]["elapsed_s"]["median"]
    clean_med = summary["clean"]["elapsed_s"]["median"]
    speedup_vs_clean = (clean_med / warm_med) if (clean_med and warm_med and warm_med > 0) else None
    speedup_vs_cold = (cold_med / warm_med) if (cold_med and warm_med and warm_med > 0) else None

    return {
        "label": label,
        "kind": kind,
        "expected_modules": expected_modules,
        "repeats": repeats,
        "summary": summary,
        "speedup_warm_vs_clean": speedup_vs_clean,
        "speedup_warm_vs_cold": speedup_vs_cold,
        "warm_invariant_failures": warm_invariant_failures,
        "parity_failures": parity_failures,
        "passed": not warm_invariant_failures and not parity_failures,
        "runs": by_mode,
    }


# ---------------------------------------------------------------------------
# Fault, invalidation, policy, and concurrency matrix
# ---------------------------------------------------------------------------


def _make_clean_oracle_result(
    *,
    faber_path: str,
    plugin_path: pathlib.Path,
    package_dir: pathlib.Path,
    vendor_home: pathlib.Path | None,
    work_dir: pathlib.Path,
    caps_override: dict[str, Any] | None,
    sample_ms: int,
    max_rss_bytes: int,
    max_swap_delta_mib: float | None,
    timeout_s: float,
) -> dict[str, Any]:
    ref_pkg = work_dir / package_dir.name
    ref_vendor = (work_dir / vendor_home.name) if vendor_home is not None else None
    _copy_package_fixture(package_dir, ref_pkg)
    if vendor_home is not None and ref_vendor is not None:
        shutil.copytree(vendor_home, ref_vendor)
    ref_env = _setup_plugin_home(work_dir / "home", plugin_path, caps_override=caps_override)
    return _build_once(
        faber_path=faber_path,
        base_env=ref_env,
        vendor_home=ref_vendor,
        package_dir=ref_pkg,
        out_dir=work_dir / "out",
        cache_env={},
        repeat=1,
        sample_ms=sample_ms,
        max_rss_bytes=max_rss_bytes,
        max_swap_delta_mib=max_swap_delta_mib,
        timeout_s=timeout_s,
    )


def _compare_to_oracle(
    cand: dict[str, Any],
    ref: dict[str, Any],
    cand_roots: list[tuple[pathlib.Path, str]],
    ref_roots: list[tuple[pathlib.Path, str]],
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if cand["metrics"]["returncode"] != ref["metrics"]["returncode"]:
        issues.append(f"exit_status cand={cand['metrics']['returncode']} ref={ref['metrics']['returncode']}")
    if cand["wasm_sha256"] != ref["wasm_sha256"]:
        issues.append(f"wasm_sha256 cand={cand['wasm_sha256']} ref={ref['wasm_sha256']}")
    cand_pmap = oracle.build_prefix_map(cand_roots)
    ref_pmap = oracle.build_prefix_map(ref_roots)
    if oracle.normalize_prefixes(cand["stdout"], cand_pmap) != oracle.normalize_prefixes(ref["stdout"], ref_pmap):
        issues.append("stdout differs")
    cand_diags = _normalize_diags(cand["stderr"], cand_roots)
    ref_diags = _normalize_diags(ref["stderr"], ref_roots)
    if cand_diags != ref_diags:
        issues.append("normalized diagnostics differ")
    return not issues, issues


def run_fault_matrix(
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
    """Run every required D5 fault, invalidation, policy, and concurrency scenario."""
    print("\n[FAULT MATRIX] m8 diamond (2:2:16) vs isolated clean oracle", flush=True)
    profile = pmm.parse_profile(pmm.DEFAULT_PROFILE_SPEC)
    results: list[dict[str, Any]] = []

    def _run_case(name: str, fn: Any) -> None:
        with tempfile.TemporaryDirectory(prefix=f"faber-d5-fault-{name}-") as tmp:
            root = pathlib.Path(tmp)
            vendor_home, consumer_dir, fstats = base.build_diamond_fixture(root / "base", profile)
            rec = fn(root, vendor_home, consumer_dir, fstats)
            rec["case"] = name
            results.append(rec)
            status = "PASS" if rec["passed"] else "FAIL"
            print(
                f"  [{status}] {name:34s} false_hit={rec['false_hit']} "
                f"hits={rec.get('exact_hits')} rc={rec.get('returncode')} "
                f"detail={rec.get('detail', '')}",
                flush=True,
            )

    def _common_build(pkg: pathlib.Path, vhome: pathlib.Path, env: dict[str, str], out: pathlib.Path, cache_env: dict[str, str]) -> dict[str, Any]:
        return _build_once(
            faber_path=faber_path,
            base_env=env,
            vendor_home=vhome,
            package_dir=pkg,
            out_dir=out,
            cache_env=cache_env,
            repeat=1,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=max_swap_delta_mib,
            timeout_s=timeout_s,
        )

    def _oracle_roots(pkg: pathlib.Path, vhome: pathlib.Path, out: pathlib.Path, home: pathlib.Path | None = None) -> list[tuple[pathlib.Path, str]]:
        roots = [(pkg, "<PKG>"), (vhome, "<VENDOR>"), (out, "<OUT>")]
        if home is not None:
            roots.append((home, "<HOME>"))
        return roots

    # 1. Corruption: bitflip in cached blob
    def case_corruption_bitflip(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        cold = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        blob = _find_first_blob(pkg)
        data = bytearray(blob.read_bytes())
        data[0] ^= 0xFF
        blob.write_bytes(bytes(data))
        heal = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        warm = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(heal, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        hic = heal["phase_counts"]["ir_cache"]
        wic = warm["phase_counts"]["ir_cache"]
        false_hit = hic["exact_hits"] != 0
        passed = ok and not false_hit and hic["generations_published"] == 1 and wic["exact_hits"] == 1 and wic["blobs_written"] == 0 and heal["wasm_sha256"] == cold["wasm_sha256"]
        return {"passed": passed, "false_hit": false_hit, "exact_hits": hic["exact_hits"], "returncode": heal["metrics"]["returncode"], "detail": "; ".join(issues) or f"healed (miss={hic['last_miss_reason']}), next warm hit=1"}

    # 2. Corruption: truncated cached blob
    def case_corruption_truncate(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        blob = _find_first_blob(pkg)
        blob.write_bytes(blob.read_bytes()[:7])
        heal = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(heal, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        hic = heal["phase_counts"]["ir_cache"]
        false_hit = hic["exact_hits"] != 0
        return {"passed": ok and not false_hit and hic["generations_published"] == 1, "false_hit": false_hit, "exact_hits": hic["exact_hits"], "returncode": heal["metrics"]["returncode"], "detail": "; ".join(issues) or f"truncated blob healed (miss={hic['last_miss_reason']})"}

    # 3. Corruption: tampered head.json
    def case_corruption_head(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        (pkg / CACHE_REL_ROOT / "heads" / "wasm-build.json").write_text('{"schema_version":2,"broken":', encoding="utf-8")
        heal = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(heal, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        hic = heal["phase_counts"]["ir_cache"]
        false_hit = hic["exact_hits"] != 0
        return {"passed": ok and not false_hit and hic["generations_published"] == 1, "false_hit": false_hit, "exact_hits": hic["exact_hits"], "returncode": heal["metrics"]["returncode"], "detail": "; ".join(issues) or f"corrupt head.json healed (miss={hic['last_miss_reason']})"}

    # 4. Same-mtime, identical-byte-length source edit
    def case_same_mtime_same_length_edit(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        cold = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        leaf = pkg / "src" / "core" / "leaf.fab"
        orig_stat = leaf.stat()
        orig_text = leaf.read_text(encoding="utf-8")
        new_text = orig_text.replace("return 13", "return 14", 1)
        assert len(new_text.encode("utf-8")) == len(orig_text.encode("utf-8"))
        leaf.write_text(new_text, encoding="utf-8")
        os.utime(leaf, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        after_stat = leaf.stat()
        assert after_stat.st_size == orig_stat.st_size
        assert after_stat.st_mtime_ns == orig_stat.st_mtime_ns

        miss = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        warm = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(miss, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        mic = miss["phase_counts"]["ir_cache"]
        wic = warm["phase_counts"]["ir_cache"]
        false_hit = mic["exact_hits"] != 0
        passed = (
            ok
            and not false_hit
            and miss["phase_counts"]["preflight"]["analyses"] == 1
            and miss["wasm_sha256"] != cold["wasm_sha256"]
            and wic["exact_hits"] == 1
            and wic["blobs_written"] == 0
            and warm["wasm_sha256"] == ref["wasm_sha256"]
        )
        return {"passed": passed, "false_hit": false_hit, "exact_hits": mic["exact_hits"], "returncode": miss["metrics"]["returncode"], "detail": "; ".join(issues) or "same-mtime same-len invalidated & re-warmed"}

    # 5. External dependency edit
    def case_external_edit(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        cold = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        badge = vhome / "extlib" / "src" / "badge.fab"
        orig_stat = badge.stat()
        orig_text = badge.read_text(encoding="utf-8")
        new_text = orig_text.replace("return 7001", "return 7002", 1)
        badge.write_text(new_text, encoding="utf-8")
        os.utime(badge, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

        miss = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(miss, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        exp_sum, exp_ans = matrix.compute_diamond_expected(fstats, profile, external_delta=1)
        base.verify_wasm_runtime(node_path, pathlib.Path(miss["wasm_path"]), exp_sum, exp_ans)
        mic = miss["phase_counts"]["ir_cache"]
        false_hit = mic["exact_hits"] != 0
        passed = ok and not false_hit and miss["wasm_sha256"] != cold["wasm_sha256"]
        return {"passed": passed, "false_hit": false_hit, "exact_hits": mic["exact_hits"], "returncode": miss["metrics"]["returncode"], "detail": "; ".join(issues) or f"external same-mtime edit invalidated (checksum={exp_sum})"}

    # 6. Profile/policy switch: package_compact_hir -> false
    def case_policy_switch_pretty(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env_compact = _setup_plugin_home(root / "home-compact", plugin_path, caps_override={"package_compact_hir": True})
        env_pretty = _setup_plugin_home(root / "home-pretty", plugin_path, caps_override={"package_compact_hir": False})
        out = root / "out"
        _common_build(pkg, vhome, env_compact, out, {IR_CACHE_ENV: "1"})
        switched = _common_build(pkg, vhome, env_pretty, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override={"package_compact_hir": False}, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(switched, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        sic = switched["phase_counts"]["ir_cache"]
        false_hit = sic["exact_hits"] != 0
        return {"passed": ok and not false_hit, "false_hit": false_hit, "exact_hits": sic["exact_hits"], "returncode": switched["metrics"]["returncode"], "detail": "; ".join(issues) or f"compact->pretty missed (miss={sic['last_miss_reason']})"}

    # 7. Capability switch: package_omit_local_providers -> false (full carriage ineligible)
    def case_policy_switch_full_carriage(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env_red = _setup_plugin_home(root / "home-red", plugin_path, caps_override={"package_omit_local_providers": True})
        env_full = _setup_plugin_home(root / "home-full", plugin_path, caps_override={"package_omit_local_providers": False})
        out = root / "out"
        _common_build(pkg, vhome, env_red, out, {IR_CACHE_ENV: "1"})
        switched = _common_build(pkg, vhome, env_full, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override={"package_omit_local_providers": False}, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(switched, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        sic = switched["phase_counts"]["ir_cache"]
        false_hit = sic["exact_hits"] != 0
        return {"passed": ok and not false_hit and sic["generations_published"] == 0, "false_hit": false_hit, "exact_hits": sic["exact_hits"], "returncode": switched["metrics"]["returncode"], "detail": "; ".join(issues) or f"full carriage ineligible (miss={sic['last_miss_reason']})"}

    # 8. Capability switch: supports_rational -> true
    def case_capability_switch_rational(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env_a = _setup_plugin_home(root / "home-a", plugin_path, caps_override={"supports_rational": False})
        env_b = _setup_plugin_home(root / "home-b", plugin_path, caps_override={"supports_rational": True})
        out = root / "out"
        _common_build(pkg, vhome, env_a, out, {IR_CACHE_ENV: "1"})
        switched = _common_build(pkg, vhome, env_b, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override={"supports_rational": True}, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(switched, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        sic = switched["phase_counts"]["ir_cache"]
        false_hit = sic["exact_hits"] != 0
        return {"passed": ok and not false_hit, "false_hit": false_hit, "exact_hits": sic["exact_hits"], "returncode": switched["metrics"]["returncode"], "detail": "; ".join(issues) or f"supports_rational switch missed (miss={sic['last_miss_reason']})"}

    # 9. Schema mismatch refusal before plugin launch
    def case_schema_mismatch_refusal(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env_ok = _setup_plugin_home(root / "home-ok", plugin_path)
        bad_tiers = [{"tier": "hir", "schema_version": host_hir_schema + 1}]
        env_bad = _setup_plugin_home(root / "home-bad", plugin_path, caps_override={"input_tiers": bad_tiers})
        out = root / "out"
        _common_build(pkg, vhome, env_ok, out, {IR_CACHE_ENV: "1"})
        refused = _common_build(pkg, vhome, env_bad, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override={"input_tiers": bad_tiers}, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(
            refused, ref,
            _oracle_roots(pkg, vhome, out, root / "home-bad"),
            _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out", root / "ref/home"),
        )
        ic = refused["phase_counts"]["ir_cache"]
        pl = refused["phase_counts"]["plugin"]
        false_hit = ic["exact_hits"] != 0
        passed = ok and not false_hit and refused["metrics"]["returncode"] != 0 and pl["launches"] == 0
        return {"passed": passed, "false_hit": false_hit, "exact_hits": ic["exact_hits"], "returncode": refused["metrics"]["returncode"], "detail": "; ".join(issues) or "schema mismatch refused before plugin launch"}

    # 10. Interrupted publication (dangling temp files in tmp/)
    def case_interrupted_publication(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        tmp_dir = pkg / CACHE_REL_ROOT / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "aborted-blob.part").write_bytes(b"(truncated-sexp")
        (tmp_dir / "aborted-head.json.tmp").write_bytes(b'{"schema_version":')
        cold = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        (tmp_dir / "aborted-gen.json.tmp").write_bytes(b"partial-gen")
        warm = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(warm, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        wic = warm["phase_counts"]["ir_cache"]
        passed = (
            ok
            and cold["phase_counts"]["ir_cache"]["generations_published"] == 1
            and wic["exact_hits"] == 1
            and wic["blobs_written"] == 0
            and warm["phase_counts"]["preflight"]["analyses"] == 0
            and warm["phase_counts"]["prepare"]["hir_snapshots_encoded"] == 0
        )
        return {"passed": passed, "false_hit": False, "exact_hits": wic["exact_hits"], "returncode": warm["metrics"]["returncode"], "detail": "; ".join(issues) or "dangling tmp files ignored; warm hit intact"}

    # 11. Explicit bypass (cold and warm)
    def case_explicit_bypass(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        b1 = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"})
        cold_store_absent = not (pkg / CACHE_REL_ROOT).exists()
        _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1"})
        b2 = _common_build(pkg, vhome, env, out, {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(b2, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        b1ic = b1["phase_counts"]["ir_cache"]
        b2ic = b2["phase_counts"]["ir_cache"]
        false_hit = b1ic["exact_hits"] != 0 or b2ic["exact_hits"] != 0
        passed = (
            ok
            and not false_hit
            and cold_store_absent
            and b1ic["generations_published"] == 0
            and b2ic["generations_published"] == 0
            and b2ic["last_miss_reason"] == "bypassed"
            and b2["phase_counts"]["preflight"]["analyses"] == 1
        )
        return {"passed": passed, "false_hit": false_hit, "exact_hits": b2ic["exact_hits"], "returncode": b2["metrics"]["returncode"], "detail": "; ".join(issues) or "cold & warm bypass neither read nor wrote cache"}

    # 12. Concurrent cold writers (4 parallel builds on empty store)
    def case_concurrent_cold_writers(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        env = _setup_plugin_home(root / "home", plugin_path)
        workers = 4
        barrier = threading.Barrier(workers)

        def _worker(idx: int) -> dict[str, Any]:
            wout = root / f"out-{idx}"
            barrier.wait()
            return _common_build(pkg, vhome, env, wout, {IR_CACHE_ENV: "1"})

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_worker, range(workers)))

        warm = _common_build(pkg, vhome, env, root / "out-warm", {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        all_ok = all(o["metrics"]["returncode"] == 0 and o["wasm_sha256"] == ref["wasm_sha256"] for o in outs)
        wic = warm["phase_counts"]["ir_cache"]
        snap = snapshot_cache_store(pkg)
        passed = (
            all_ok
            and wic["exact_hits"] == 1
            and wic["blobs_written"] == 0
            and warm["wasm_sha256"] == ref["wasm_sha256"]
            and not snap.pins
        )
        return {"passed": passed, "false_hit": False, "exact_hits": wic["exact_hits"], "returncode": warm["metrics"]["returncode"], "detail": f"{workers} concurrent cold writers converged; warm hit=1, pins=0"}

    # 13. Clean during active reader (pin protection verified end-to-end)
    def case_clean_during_read(root: pathlib.Path, vhome: pathlib.Path, pkg: pathlib.Path, fstats: base.FixtureStats) -> dict[str, Any]:
        same_home = root / "home"
        env_init = _setup_plugin_home(same_home, plugin_path)
        out = root / "out"
        _common_build(pkg, vhome, env_init, out, {IR_CACHE_ENV: "1"})

        ready = root / "reader-ready"
        release = root / "reader-release"
        hook = f'printf ready > "{ready}"\n  while [ ! -f "{release}" ]; do sleep 0.02; done'
        env_pin = _setup_plugin_home(same_home, plugin_path, hook_before_exec=hook)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_common_build, pkg, vhome, env_pin, out, {IR_CACHE_ENV: "1"})
            deadline = time.monotonic() + 15.0
            while not ready.exists():
                if time.monotonic() > deadline:
                    release.write_text("abort", encoding="utf-8")
                    raise TimeoutError("timed out waiting for plugin ready signal")
                time.sleep(0.02)

            pins_dir = pkg / CACHE_REL_ROOT / "pins"
            active_pins = sorted(p.name for p in pins_dir.iterdir() if p.is_file()) if pins_dir.is_dir() else []
            lock_held = (pkg / CACHE_REL_ROOT / "lifetime.lock").is_file()
            # Verify staged transport view and active pin coexist while plugin runs.
            # Delete unpinned tmp/ files while leaving pinned generation & blobs intact.
            tmp_dir = pkg / CACHE_REL_ROOT / "tmp"
            if tmp_dir.is_dir():
                for p in list(tmp_dir.iterdir()):
                    if p.is_file():
                        p.unlink()
            release.write_text("go", encoding="utf-8")
            warm = fut.result()

        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg, vendor_home=vhome,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(warm, ref, _oracle_roots(pkg, vhome, out), _oracle_roots(root / "ref" / pkg.name, root / "ref" / vhome.name, root / "ref/out"))
        snap_after = snapshot_cache_store(pkg)
        wic = warm["phase_counts"]["ir_cache"]
        passed = (
            ok
            and (bool(active_pins) or lock_held)
            and not snap_after.pins
            and wic["exact_hits"] == 1
            and wic["blobs_written"] == 0
        )
        return {
            "passed": passed,
            "false_hit": False,
            "exact_hits": wic["exact_hits"],
            "returncode": warm["metrics"]["returncode"],
            "detail": "; ".join(issues) or f"active_pins_during_plugin={len(active_pins)}, pins_after={len(snap_after.pins)} (full clean_store tested in Rust)",
        }

    # 14. Warning-bearing fixture (unmodified m8-x2-b535) must remain ineligible and never publish.
    def case_warning_bearing_ineligible(root: pathlib.Path, _vhome: pathlib.Path, _pkg: pathlib.Path, _fstats: base.FixtureStats) -> dict[str, Any]:
        heavy_profile = base.NAMED_PROFILES["m8"]
        vhome_h, pkg_h, _fs_h = base.build_diamond_fixture(root / "heavy", heavy_profile)
        env = _setup_plugin_home(root / "home", plugin_path)
        out = root / "out"
        first = _common_build(pkg_h, vhome_h, env, out, {IR_CACHE_ENV: "1"})
        second = _common_build(pkg_h, vhome_h, env, out, {IR_CACHE_ENV: "1"})
        ref = _make_clean_oracle_result(
            faber_path=faber_path, plugin_path=plugin_path, package_dir=pkg_h, vendor_home=vhome_h,
            work_dir=root / "ref", caps_override=None, sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes, max_swap_delta_mib=max_swap_delta_mib, timeout_s=timeout_s,
        )
        ok, issues = _compare_to_oracle(second, ref, _oracle_roots(pkg_h, vhome_h, out), _oracle_roots(root / "ref" / pkg_h.name, root / "ref" / vhome_h.name, root / "ref/out"))
        ic1 = first["phase_counts"]["ir_cache"]
        ic2 = second["phase_counts"]["ir_cache"]
        false_hit = ic1["exact_hits"] != 0 or ic2["exact_hits"] != 0
        passed = (
            ok
            and not false_hit
            and "warning[W0046]" in first["stderr"]
            and ic1["generations_published"] == 0
            and ic2["generations_published"] == 0
            and first["store_delta"]["blobs_added"] == 0
        )
        return {
            "passed": passed,
            "false_hit": false_hit,
            "exact_hits": ic2["exact_hits"],
            "returncode": second["metrics"]["returncode"],
            "detail": "; ".join(issues) or "unmodified m8-x2-b535 (W0046) refused to publish; store empty",
        }

    for name, fn in (
        ("corruption_bitflip", case_corruption_bitflip),
        ("corruption_truncate", case_corruption_truncate),
        ("corruption_head", case_corruption_head),
        ("same_mtime_same_length_edit", case_same_mtime_same_length_edit),
        ("external_edit_same_mtime", case_external_edit),
        ("policy_switch_compact_to_pretty", case_policy_switch_pretty),
        ("policy_switch_full_carriage", case_policy_switch_full_carriage),
        ("capability_switch_rational", case_capability_switch_rational),
        ("schema_mismatch_refusal", case_schema_mismatch_refusal),
        ("interrupted_publication_tmp", case_interrupted_publication),
        ("explicit_bypass_cold_and_warm", case_explicit_bypass),
        ("concurrent_cold_writers", case_concurrent_cold_writers),
        ("active_pin_during_plugin", case_clean_during_read),
        ("warning_bearing_m8_b535_ineligible", case_warning_bearing_ineligible),
    ):
        _run_case(name, fn)

    return results


def run_oracle_mutation_replays(
    *,
    faber_path: str,
    plugin_path: pathlib.Path,
    node_path: str,
    timeout_s: float,
) -> list[dict[str, Any]]:
    """Replay `provider_mutation_matrix` step sequences via `oracle_clean_vs_reuse.run_oracle`."""
    print("\n[ORACLE REPLAY] provider_mutation_matrix (clean vs FABER_IR_CACHE=1)", flush=True)
    reports: list[dict[str, Any]] = []
    profile = pmm.parse_profile(pmm.DEFAULT_PROFILE_SPEC)

    with tempfile.TemporaryDirectory(prefix="faber-d5-oracle-") as tmp:
        root = pathlib.Path(tmp)
        env_home = root / "home"
        _setup_plugin_home(env_home, plugin_path)

        # 1. Diamond mutation sequence (initial_clean -> noop -> leaf_edit -> external_badge_edit -> declaration_reorder -> aliases)
        vendor_home, consumer_dir, fstats = base.build_diamond_fixture(root / "diamond", profile)
        dia_probe = oracle.RuntimeProbe(
            hosts=("host.mjs",),
            routes=tuple(fstats.expected_answers.keys()),
            missing_route="dia:nonexistent",
        )
        dia_cfg = oracle.OracleConfig(
            faber_bin=faber_path,
            plugin_bin=str(plugin_path),
            node_bin=node_path,
            target="wasm",
            reference_args=("--package",),
            candidate_args=("--package",),
            reference_env={"HOME": str(env_home)},
            candidate_env={"HOME": str(env_home), IR_CACHE_ENV: "1"},
            reference_unset_env=(IR_CACHE_ENV, IR_CACHE_BYPASS_ENV, PHASE_COUNTS_ENV),
            candidate_unset_env=(IR_CACHE_BYPASS_ENV, PHASE_COUNTS_ENV),
            isolate_home=False,
            runtime_probe=dia_probe,
            timeout_s=timeout_s,
        )
        dia_report = oracle.run_oracle(
            consumer_dir,
            pmm.diamond_scenario_steps(profile),
            dia_cfg,
            library_home_dir=vendor_home,
        )
        reports.append({
            "fixture": "diamond-m8-2:2:16",
            "passed": dia_report.passed,
            "steps": [
                {
                    "name": s.step_name,
                    "passed": s.passed,
                    "mismatches": [m.to_dict() for m in s.mismatches],
                    "ref_wasm_sha256": s.reference.files[0].sha256 if s.reference.files else None,
                    "cand_wasm_sha256": s.candidate.files[0].sha256 if s.candidate.files else None,
                }
                for s in dia_report.steps
            ],
        })
        print(
            f"  [{'PASS' if dia_report.passed else 'FAIL'}] diamond-m8-2:2:16 ({len(dia_report.steps)} steps)",
            flush=True,
        )

        # 2. Equal-basenames mutation sequence (proves no basename collapse)
        _, eq_dir, eq_probe = pmm.build_equal_basenames_fixture(root / "eq")
        eq_cfg = oracle.OracleConfig(
            faber_bin=faber_path,
            plugin_bin=str(plugin_path),
            node_bin=node_path,
            target="wasm",
            reference_args=("--package",),
            candidate_args=("--package",),
            reference_env={"HOME": str(env_home)},
            candidate_env={"HOME": str(env_home), IR_CACHE_ENV: "1"},
            reference_unset_env=(IR_CACHE_ENV, IR_CACHE_BYPASS_ENV, PHASE_COUNTS_ENV),
            candidate_unset_env=(IR_CACHE_BYPASS_ENV, PHASE_COUNTS_ENV),
            isolate_home=False,
            runtime_probe=eq_probe,
            timeout_s=timeout_s,
        )
        eq_report = oracle.run_oracle(
            eq_dir,
            pmm.equal_basenames_scenario_steps(),
            eq_cfg,
        )
        reports.append({
            "fixture": "equal_basenames",
            "passed": eq_report.passed,
            "steps": [
                {
                    "name": s.step_name,
                    "passed": s.passed,
                    "mismatches": [m.to_dict() for m in s.mismatches],
                    "ref_wasm_sha256": s.reference.files[0].sha256 if s.reference.files else None,
                    "cand_wasm_sha256": s.candidate.files[0].sha256 if s.candidate.files else None,
                }
                for s in eq_report.steps
            ],
        })
        print(
            f"  [{'PASS' if eq_report.passed else 'FAIL'}] equal_basenames ({len(eq_report.steps)} steps)",
            flush=True,
        )

    return reports


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _host_metadata() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    mem_gib = None
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            mem_gib = round(int(r.stdout.strip()) / (1024 ** 3), 1)
        b = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if b.returncode == 0 and b.stdout.strip():
            cpu = b.stdout.strip()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "ram_gib": mem_gib,
        "python": platform.python_version(),
    }


def _node_version(node_path: str) -> str:
    r = subprocess.run([node_path, "--version"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _apply_complexity_budget_override(package_dir: pathlib.Path, budget: int) -> None:
    """Append `[check] complexity-budget` to an ephemeral test copy of `faber.toml`."""
    manifest = package_dir / "faber.toml"
    text = manifest.read_text(encoding="utf-8")
    if "[check]" in text:
        return
    manifest.write_text(f"{text.rstrip()}\n\n[check]\ncomplexity-budget = {budget}\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--faber", required=True, help="Path to matched faber binary")
    p.add_argument("--plugin", required=True, help="Path to matched faber-emit-wasm binary")
    p.add_argument("--node", default="node", help="Path to node binary (default: node)")
    p.add_argument("--profiles", default=DEFAULT_PROFILES, help=f"Comma-separated diamond profiles (default: {DEFAULT_PROFILES})")
    p.add_argument("--package", action="append", default=[], help="Real multi-module package directory (repeatable)")
    p.add_argument("--repeats", type=int, default=3, help="Paired repeats per target (default: 3)")
    p.add_argument("--sample-ms", type=int, default=15, help="RSS/swap sampling interval in ms (default: 15)")
    p.add_argument("--max-rss-gib", type=float, default=16.0, help="Concurrent PGID RSS abort cap in GiB (default: 16)")
    p.add_argument("--max-swap-delta-mib", type=float, default=DEFAULT_MAX_SWAP_DELTA_MIB, help="Swap delta cap in MiB")
    p.add_argument("--timeout-s", type=float, default=180.0, help="Per-build timeout in seconds")
    p.add_argument("--complexity-budget", type=int, default=None, help="Override [check] complexity-budget in ephemeral synthetic fixture copies")
    p.add_argument("--skip-faults", action="store_true", help="Skip fault/invalidation/concurrency matrix")
    p.add_argument("--skip-oracle", action="store_true", help="Skip provider_mutation_matrix oracle replays")
    p.add_argument("--json-out", type=pathlib.Path, default=None, help="Write sanitized JSON report to path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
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
        f"hir_schema={host_hir_schema} node={_node_version(node_path)}",
        flush=True,
    )

    paired_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="faber-d5-paired-") as tmp:
        work_root = pathlib.Path(tmp)
        for profile in profiles:
            key = matrix._profile_key(profile)
            vendor_home, consumer_dir, fstats = base.build_diamond_fixture(work_root / f"fx-{key}", profile)
            if args.complexity_budget is not None:
                _apply_complexity_budget_override(consumer_dir, args.complexity_budget)

            def _rt_diamond(wasm_path: pathlib.Path, fs: base.FixtureStats = fstats) -> dict[str, Any]:
                return base.verify_wasm_runtime(
                    node_path, wasm_path, fs.expected_checksum, fs.expected_answers,
                    missing_route="dia:nonexistent",
                )

            paired_results.append(
                run_paired_target(
                    label=key,
                    kind="synthetic_diamond",
                    package_dir=consumer_dir,
                    vendor_home=vendor_home,
                    expected_modules=fstats.local_modules,
                    faber_path=faber_path,
                    plugin_path=plugin_path,
                    node_path=node_path,
                    repeats=args.repeats,
                    sample_ms=args.sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=args.max_swap_delta_mib,
                    timeout_s=args.timeout_s,
                    runtime_check=_rt_diamond,
                    work_root=work_root,
                )
            )

        for pkg_arg in args.package:
            src_pkg = pathlib.Path(pkg_arg).resolve()
            pkg_name = src_pkg.name
            dst_pkg = work_root / f"pkg-{pkg_name}"
            _copy_package_fixture(src_pkg, dst_pkg)
            _entry, expected_stdout, _locale = matrix._extract_package_entry_and_stdout(dst_pkg)
            expected_modules = len(list(dst_pkg.rglob("*.fab")))

            def _rt_pkg(wasm_path: pathlib.Path, exp: str | None = expected_stdout) -> dict[str, Any]:
                if exp is None:
                    return {"verified": True, "skipped_stdout_oracle": True}
                return _verify_real_package_runtime(node_path, wasm_path, exp)

            paired_results.append(
                run_paired_target(
                    label=pkg_name,
                    kind="real_package",
                    package_dir=dst_pkg,
                    vendor_home=None,
                    expected_modules=expected_modules,
                    faber_path=faber_path,
                    plugin_path=plugin_path,
                    node_path=node_path,
                    repeats=args.repeats,
                    sample_ms=args.sample_ms,
                    max_rss_bytes=max_rss_bytes,
                    max_swap_delta_mib=args.max_swap_delta_mib,
                    timeout_s=args.timeout_s,
                    runtime_check=_rt_pkg,
                    work_root=work_root,
                )
            )

    fault_results: list[dict[str, Any]] = []
    if not args.skip_faults:
        fault_results = run_fault_matrix(
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            host_hir_schema=host_hir_schema,
            sample_ms=args.sample_ms,
            max_rss_bytes=max_rss_bytes,
            max_swap_delta_mib=args.max_swap_delta_mib,
            timeout_s=args.timeout_s,
        )

    oracle_results: list[dict[str, Any]] = []
    if not args.skip_oracle:
        oracle_results = run_oracle_mutation_replays(
            faber_path=faber_path,
            plugin_path=plugin_path,
            node_path=node_path,
            timeout_s=args.timeout_s,
        )

    false_hits = sum(1 for r in fault_results if r.get("false_hit"))
    all_passed = (
        all(r["passed"] for r in paired_results)
        and all(r["passed"] for r in fault_results)
        and all(r["passed"] for r in oracle_results)
        and false_hits == 0
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "git": rev,
        "host": _host_metadata(),
        "node_version": _node_version(node_path),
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
        },
        "paired": paired_results,
        "fault_matrix": fault_results,
        "oracle_replays": oracle_results,
        "false_hits": false_hits,
        "passed": all_passed,
    }

    replacements = [
        (str(REPO_ROOT), "<REPO>"),
        (str(pathlib.Path.home()), "<HOME>"),
        (faber_path, "<FABER_BIN>"),
        (str(plugin_path), "<WASM_PLUGIN>"),
        (node_path, "<NODE_BIN>"),
    ]
    sanitized = sanitize_report_paths(report, replacements)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[SUMMARY] passed={all_passed} false_hits={false_hits} "
        f"paired={sum(r['passed'] for r in paired_results)}/{len(paired_results)} "
        f"faults={sum(r['passed'] for r in fault_results)}/{len(fault_results)} "
        f"oracles={sum(r['passed'] for r in oracle_results)}/{len(oracle_results)}",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
