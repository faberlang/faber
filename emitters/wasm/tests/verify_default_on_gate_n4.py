#!/usr/bin/env python3
"""Multi-command IR cache default-on readiness gate (N4, #617).

Executes a reproducible, zero-mutation end-to-end differential matrix comparing
`FABER_IR_CACHE=1` against an isolated clean reference (`FABER_IR_CACHE` unset)
across:

  1. Opt-in invariant (unset `FABER_IR_CACHE` creates zero `target/faber/ir/v1`)
  2. Live CLI routes: `build --target wasm`, `emit --target wasm`,
     `build --target clif`, `check`, `test`, `run`, `emit --target air`,
     `emit --target lir`, and `emit --target kir` (when `--kir-fixture` given)
  3. Warning-bearing packages and `--deny-warnings`
  4. Signed `.fab` inputs (`+++ signature` valid, tampered, and malformed)
  5. Concurrent multi-process builds & checks on a shared package store
  6. Sustained edit loop disk growth tracking + `faber cache <status|doctor|gc|clean>` audit
  7. Fault injection (`head.json`, generation manifest, HIR blob, L1 output
     blob/index, L3 wasm fragment, and read-only store)
  8. Warm-hit write-trace verification (zero cache mutations inside
     `target/faber/ir/v2/`, reporting L2 staging, output materialization, and
     phase-counts instrumentation separately)

All executions use isolated temporary `HOME` directories and never modify
authored repository files or `~/.faber/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import stat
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

import bench_package_hir_scale as base  # noqa: E402
import verify_noop_milestone_d5 as d5  # noqa: E402

CACHE_REL_ROOT = d5.CACHE_REL_ROOT
PHASE_COUNTS_ENV = d5.PHASE_COUNTS_ENV
IR_CACHE_ENV = d5.IR_CACHE_ENV
IR_CACHE_BYPASS_ENV = d5.IR_CACHE_BYPASS_ENV
INTERNAL_MAX_BYTES_ENV = "FABER_INTERNAL_TEST_IR_CACHE_MAX_BYTES"
FRAGMENT_STATS_ENV = "FABER_WASM_FRAGMENT_STATS_FILE"

SAMPLE_SIG_PAYLOAD = (
    'version = 1\nkey = "n4-gate-test-key"\nrole = "publisher"\n'
    'created = "2026-12-20T00:00:00Z"\nsignature = "AAAA"\n'
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: pathlib.Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return _sha256_bytes(path.read_bytes())


def _write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _copy_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _snapshot_fab_sources(pkg: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for fp in sorted(pkg.rglob("*.fab")):
        if "target" in fp.parts:
            continue
        out[fp.relative_to(pkg).as_posix()] = _sha256_bytes(fp.read_bytes())
    return out


def _dir_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = pathlib.Path(root) / name
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


def _store_breakdown(store: pathlib.Path) -> dict[str, int]:
    if not store.exists():
        return {
            "exists": 0,
            "total": 0,
            "blobs": 0,
            "generations": 0,
            "outputs": 0,
            "wasm_fragments": 0,
            "check": 0,
            "test": 0,
            "pins": 0,
            "tmp": 0,
            "head_json": 0,
        }
    head = store / "heads" / "wasm-build.json"
    return {
        "exists": 1,
        "total": _dir_bytes(store),
        "blobs": _dir_bytes(store / "blobs"),
        "generations": _dir_bytes(store / "generations"),
        "outputs": _dir_bytes(store / "outputs"),
        "wasm_fragments": _dir_bytes(store / "wasm-fragments"),
        "check": _dir_bytes(store / "check"),
        "test": _dir_bytes(store / "test"),
        "pins": _dir_bytes(store / "pins"),
        "tmp": _dir_bytes(store / "tmp"),
        "head_json": head.stat().st_size if head.is_file() else 0,
    }


def _count_files(path: pathlib.Path, suffix: str | None = None) -> int:
    if not path.is_dir():
        return 0
    count = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            if suffix is None or name.endswith(suffix):
                count += 1
    return count


def _measure_cmd(
    faber_bin: pathlib.Path,
    args: list[str],
    cwd: pathlib.Path,
    home: pathlib.Path,
    env_extra: dict[str, str],
    phase_out: pathlib.Path,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["HOME"] = str(home)
    env[PHASE_COUNTS_ENV] = str(phase_out)
    env.pop(IR_CACHE_ENV, None)
    env.pop(IR_CACHE_BYPASS_ENV, None)
    env.update(env_extra)
    if phase_out.exists():
        phase_out.unlink()

    # Measure exact per-invocation peak RSS using POSIX wait4 via a tiny python shim.
    # Avoids RUSAGE_CHILDREN high-water contamination across sequential calls.
    shim = (
        "import json, os, platform, resource, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
        "out, err = b'', b''\n"
        "import selectors\n"
        "sel = selectors.DefaultSelector()\n"
        "sel.register(p.stdout, selectors.EVENT_READ, 'out')\n"
        "sel.register(p.stderr, selectors.EVENT_READ, 'err')\n"
        "while sel.get_map():\n"
        "  for key, _ in sel.select():\n"
        "    chunk = os.read(key.fileobj.fileno(), 65536)\n"
        "    if not chunk:\n"
        "      sel.unregister(key.fileobj)\n"
        "      key.fileobj.close()\n"
        "    elif key.data == 'out':\n"
        "      out += chunk\n"
        "    else:\n"
        "      err += chunk\n"
        "_, status, ru = os.wait4(p.pid, 0)\n"
        "elapsed = time.monotonic() - t0\n"
        "rc = os.waitstatus_to_exitcode(status)\n"
        "rss = ru.ru_maxrss / (1024*1024) if platform.system() == 'Darwin' else ru.ru_maxrss / 1024\n"
        "sys.stdout.write(json.dumps({'rc': rc, 'elapsed_s': elapsed, 'rss_mib': round(rss, 2), 'stdout': out.decode('utf-8', 'replace'), 'stderr': err.decode('utf-8', 'replace')}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", shim, str(faber_bin), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"measurement shim failed: rc={proc.returncode} stderr={proc.stderr}")
    payload = json.loads(proc.stdout)
    phases: dict[str, Any] = {}
    if phase_out.is_file():
        try:
            phases = json.loads(phase_out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            phases = {}
    return {
        "exit_code": int(payload["rc"]),
        "stdout": payload["stdout"],
        "stderr": payload["stderr"],
        "elapsed_s": round(float(payload["elapsed_s"]), 4),
        "rss_mib": float(payload["rss_mib"]),
        "phases": phases,
    }


def _phase_metrics(phases: dict[str, Any]) -> dict[str, Any]:
    preflight = phases.get("preflight", {})
    prepare = phases.get("prepare", {})
    ir_cache = phases.get("ir_cache", {})
    plugin = phases.get("plugin", {})
    transport = phases.get("transport", {})
    return {
        "analyzed": int(preflight.get("modules_analyzed", 0))
        + int(prepare.get("modules_analyzed", 0)),
        "skipped": int(preflight.get("modules_skipped_frontend", 0)),
        "reloaded": int(preflight.get("modules_reloaded_lazy", 0)),
        "encoded": int(prepare.get("hir_snapshots_encoded", 0)),
        "doc_writes": int(transport.get("document_writes", 0)),
        "plugin_launches": int(plugin.get("launches", 0)),
        "reused": int(ir_cache.get("transport_modules_reused", 0)),
        "exact_hits": int(ir_cache.get("exact_hits", 0)),
        "generations_published": int(ir_cache.get("generations_published", 0)),
        "blobs_written": int(ir_cache.get("blobs_written", 0)),
        "blobs_deduped": int(ir_cache.get("blobs_deduped", 0)),
        "blobs_replaced_corrupt": int(ir_cache.get("blobs_replaced_corrupt", 0)),
        "last_miss_reason": ir_cache.get("last_miss_reason"),
    }


def _snapshot_output_tree(out_dir: pathlib.Path) -> dict[str, tuple[str, int]]:
    """Capture relative path -> (sha256, POSIX permission mode) for all files under `out_dir`."""
    snap: dict[str, tuple[str, int]] = {}
    if not out_dir.exists():
        return snap
    for root, dirs, files in os.walk(out_dir):
        dirs.sort()
        for name in sorted(files):
            fp = pathlib.Path(root) / name
            rel = fp.relative_to(out_dir).as_posix()
            mode = stat.S_IMODE(os.lstat(fp).st_mode)
            if fp.is_symlink():
                snap[rel] = (f"symlink:{os.readlink(fp)}", mode)
            else:
                snap[rel] = (_sha256_bytes(fp.read_bytes()), mode)
    return snap


def _ref_cache_clean(ref_pkg: pathlib.Path | None, ref_phases: dict[str, Any]) -> bool:
    """Assert forced `--no-ir-cache` oracle performed zero cache operations and created no store."""
    if ref_pkg is not None and (ref_pkg / CACHE_REL_ROOT).exists():
        return False
    m = _phase_metrics(ref_phases)
    return (
        m["exact_hits"] == 0
        and m["skipped"] == 0
        and m["reloaded"] == 0
        and m["reused"] == 0
        and m["generations_published"] == 0
        and m["blobs_written"] == 0
    )


def _find_first_wasm(out_dir: pathlib.Path) -> pathlib.Path | None:
    if not out_dir.exists():
        return None
    matches = sorted(p for p in out_dir.rglob("*.wasm") if p.is_file())
    return matches[0] if matches else None


def _norm_text(text: str, roots: list[tuple[pathlib.Path, str]]) -> str:
    out = text
    for root, label in roots:
        for form in {str(root), str(root.resolve())}:
            out = out.replace(form, label)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return "\n".join(lines)


def _norm_test_json(text: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    cases = data.get("cases")
    if isinstance(cases, list):
        for case in cases:
            if isinstance(case, dict) and "duration_ms" in case:
                case["duration_ms"] = 0
    return json.dumps(data, sort_keys=True)


def _make_multi_cmd_pkg(root: pathlib.Path) -> pathlib.Path:
    """Create a small multi-module package suitable for clif, check, test, and run."""
    pkg = root / "multicmd_pkg"
    src = pkg / "src"
    _write_text(
        pkg / "faber.toml",
        '[package]\nname = "n4_multicmd"\nversion = "0.1.0"\nedition = "balbus"\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n'
        '[build]\nkind = "bin"\n'
        '[locale]\nlocale = "en"\n',
    )
    _write_text(
        src / "math.fab",
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn compute(int x) → int {\n    return x * 3 + 7\n}\n",
    )
    _write_text(
        src / "main.fab",
        "+++\nlocale = \"en\"\n+++\n\n"
        'import from "./math" let math\n'
        'import from "norma:console" let console\n'
        "main {\n"
        '    console.print("§"(math.compute(10)))\n'
        "}\n",
    )
    _write_text(
        src / "math.proba",
        "+++\nlocale = \"en\"\n+++\n\n"
        'import from "./math" let math\n'
        'test "compute returns expected value" {\n'
        "    assert math.compute(10) ≡ 37\n"
        "}\n",
    )
    return pkg


def _make_eligible_kir_pkg(root: pathlib.Path) -> pathlib.Path:
    """Create the eligible `repeat_hit_demo` KIR package matching `kir_document_test.rs`."""
    pkg = root / "kir_eligible_pkg"
    _write_text(
        pkg / "faber.toml",
        '[package]\nname = "repeat_hit_demo"\nversion = "0.1.0"\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n'
        '[locale]\nlocale = "en"\n',
    )
    _write_text(
        pkg / "src" / "helpers.fab",
        "@ public\nfn shared_scale(f32 hi) → f32 ∴ (hi * hi) / hi\n",
    )
    _write_text(
        pkg / "src" / "main.fab",
        "+++ toml\nlocale = \"en\"\n+++ faber\n\n"
        'import from "./helpers" let helpers\n\n'
        "@ public\n"
        "kernel fill<size N>(mut tensor<f32, [N]> out) → void {\n"
        "    for from out at [i] thread lane let old {\n"
        "        out[[i]] ← ((i + 1) ↦ f32)\n"
        "    }\n"
        "}\n\n"
        "main {\n"
        "    let f32 hi ← 1.0e20\n"
        "    let f32 ? ← helpers.shared_scale(hi)\n"
        "    do eligible {\n"
        "        let f32 ? ← helpers.shared_scale(hi)\n"
        "    }\n"
        "    let size N ← 4\n"
        "    mut tensor<f32, [size N]> out ← tf32[size N] {}\n"
        "    fill(mut out)\n"
        "    let f32 ? ← out[[0]]\n"
        "}\n",
    )
    return pkg


def _make_signed_doc(unsigned: str, digest_override: str | None = None) -> str:
    digest = digest_override if digest_override is not None else _sha256_bytes(unsigned.encode("utf-8"))
    return f"{unsigned}\n+++ signature ed25519 sha256:{digest}\n{SAMPLE_SIG_PAYLOAD}"


def _run_section_opt_in_and_routes(
    faber_bin: pathlib.Path,
    plugin_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
    kir_fixture: pathlib.Path | None,
    require_lir: bool,
) -> tuple[list[dict[str, Any]], int]:
    results: list[dict[str, Any]] = []
    false_hits = 0

    phase_cand = tmp / "phase-cand.json"
    phase_ref = tmp / "phase-ref.json"

    # 1. Wasm diamond package (m8-x2-b16): build & emit
    cand_root = tmp / "wasm_cand"
    cand_vendor, cand_pkg, _ = base.build_diamond_fixture(
        root=cand_root,
        profile=base._parse_profiles("2:2:16")[0],
    )
    orig_sources = {
        fp.relative_to(cand_pkg).as_posix(): fp.read_text(encoding="utf-8")
        for fp in sorted(cand_pkg.rglob("*.fab"))
        if "target" not in fp.parts
    }
    leaf_rel = next(r for r in orig_sources if r.endswith("leaf.fab"))
    helper_rel = next(r for r in orig_sources if r.endswith("helper.fab"))
    main_rel = next(r for r in orig_sources if r.endswith("main.fab"))

    cand_out = tmp / "wasm_cand_out"
    ref_out = tmp / "wasm_ref_out"

    def run_wasm_step(
        name: str,
        route: str,
        args_fn: Any,
        env_extra: dict[str, str],
        expect_wasm: bool = True,
        expect_plugin_launches: int | None = None,
        expect_exact_hit: bool | None = None,
        expect_exit: int | None = None,
    ) -> dict[str, Any]:
        nonlocal false_hits
        for d in (cand_out, ref_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        ref_root = tmp / "wasm_ref"
        if ref_root.exists():
            shutil.rmtree(ref_root)
        _copy_tree(cand_root, ref_root)
        ref_vendor = ref_root / cand_vendor.relative_to(cand_root)
        ref_pkg = ref_root / cand_pkg.relative_to(cand_root)
        if (ref_pkg / CACHE_REL_ROOT).exists():
            shutil.rmtree(ref_pkg / CACHE_REL_ROOT)

        ref_args = args_fn(ref_vendor, ref_pkg, ref_out)
        if "--no-ir-cache" not in ref_args:
            ref_args = [*ref_args, "--no-ir-cache"]
        cand = _measure_cmd(
            faber_bin, args_fn(cand_vendor, cand_pkg, cand_out), cand_pkg, home_dir, env_extra, phase_cand
        )
        ref = _measure_cmd(
            faber_bin, ref_args, ref_pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_ref
        )
        m = _phase_metrics(cand["phases"])
        rm = _phase_metrics(ref["phases"])
        ref_clean = _ref_cache_clean(ref_pkg, ref["phases"])
        cand_wasm = _find_first_wasm(cand_out) if expect_wasm else None
        ref_wasm = _find_first_wasm(ref_out) if expect_wasm else None
        cand_sha = _sha256_file(cand_wasm) if cand_wasm else None
        ref_sha = _sha256_file(ref_wasm) if ref_wasm else None
        cand_tree = _snapshot_output_tree(cand_out)
        ref_tree = _snapshot_output_tree(ref_out)
        nc = _norm_text(cand["stderr"], [(cand_root, "<ROOT>"), (cand_out, "<OUT>")])
        nr = _norm_text(ref["stderr"], [(ref_root, "<ROOT>"), (ref_out, "<OUT>")])
        co = _norm_text(cand["stdout"], [(cand_root, "<ROOT>"), (cand_out, "<OUT>")])
        ro = _norm_text(ref["stdout"], [(ref_root, "<ROOT>"), (ref_out, "<OUT>")])
        exit_match = cand["exit_code"] == ref["exit_code"]
        wasm_match = (not expect_wasm) or (cand_sha is not None and cand_sha == ref_sha)
        tree_match = (not expect_wasm) or (cand_tree == ref_tree)
        stdout_match = co == ro
        diag_match = nc == nr
        hit_ok = expect_exact_hit is None or (m["exact_hits"] > 0) == expect_exact_hit
        plugin_ok = expect_plugin_launches is None or m["plugin_launches"] == expect_plugin_launches
        exit_ok = expect_exit is None or cand["exit_code"] == expect_exit
        fh = (m["exact_hits"] > 0 or m["skipped"] > 0 or m["reloaded"] > 0) and (
            not exit_match or not wasm_match or not tree_match or not stdout_match or not diag_match
        )
        if fh:
            false_hits += 1
        ok = (
            exit_match
            and wasm_match
            and tree_match
            and stdout_match
            and diag_match
            and hit_ok
            and plugin_ok
            and exit_ok
            and ref_clean
            and not fh
        )
        entry: dict[str, Any] = {
            "name": name,
            "route": route,
            "ok": ok,
            "false_hit": fh,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "ref_cache_clean": ref_clean,
            "wasm_match": wasm_match,
            "tree_match": tree_match,
            "stdout_match": stdout_match,
            "wasm_sha12": cand_sha[:12] if cand_sha else None,
            "ref_wasm_sha12": ref_sha[:12] if ref_sha else None,
            "diag_match": diag_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
            "ref_metrics": rm,
        }
        if not ok:
            entry["cand_stderr"] = nc
            entry["ref_stderr"] = nr
        results.append(entry)
        return entry

    build_wasm = lambda v, p, o: ["build", "-t", "wasm", "--package", "--library-home", str(v), "-o", str(o), str(p)]
    emit_wasm = lambda v, p, o: ["emit", "-t", "wasm", "--package", "--library-home", str(v), "-o", str(o / "out.wasm"), str(p)]
    check_args = lambda v, p, _o: ["check", "--library-home", str(v), str(p)]
    check_deny = lambda v, p, _o: ["check", "--deny-warnings", "--library-home", str(v), str(p)]
    build_deny = lambda v, p, o: ["build", "-t", "wasm", "--package", "--deny-warnings", "--library-home", str(v), "-o", str(o), str(p)]

    # Opt-in invariant check (env unset must not create cache store)
    opt_in = run_wasm_step("wasm_build_opt_in_unset", "build-wasm", build_wasm, {}, expect_exit=0)
    opt_in["store_created"] = (cand_pkg / CACHE_REL_ROOT).exists()
    if opt_in["store_created"]:
        opt_in["ok"] = False

    # Wasm build matrix: cold, warm (L1 0 plugin launches), leaf, mid, root, revert, revert warm
    cold_entry = run_wasm_step("wasm_build_cold", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_plugin_launches=1, expect_exit=0)
    baseline_sha = cold_entry["ref_wasm_sha12"]
    run_wasm_step("wasm_build_warm_noop", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)

    leaf_orig = orig_sources[leaf_rel]
    if "return 13" not in leaf_orig:
        raise RuntimeError(f"cannot apply semantic leaf edit to {leaf_rel}")
    leaf_edit = leaf_orig.replace("return 13", "return 14", 1)
    _write_text(cand_pkg / leaf_rel, leaf_edit)
    leaf_entry = run_wasm_step("wasm_build_leaf_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    leaf_sha = leaf_entry["ref_wasm_sha12"]
    leaf_entry["oracle_output_changed"] = leaf_sha != baseline_sha
    if not leaf_entry["oracle_output_changed"]:
        leaf_entry["ok"] = False

    helper_orig = orig_sources[helper_rel]
    if "helper_leaf.leaf_base(0)" not in helper_orig:
        raise RuntimeError(f"cannot apply semantic mid edit to {helper_rel}")
    helper_edit = helper_orig.replace("helper_leaf.leaf_base(0)", "helper_leaf.leaf_base(0) + 1", 1)
    _write_text(cand_pkg / helper_rel, helper_edit)
    mid_entry = run_wasm_step("wasm_build_mid_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    mid_sha = mid_entry["ref_wasm_sha12"]
    mid_entry["oracle_output_changed"] = mid_sha != leaf_sha
    if not mid_entry["oracle_output_changed"]:
        mid_entry["ok"] = False

    main_orig = orig_sources[main_rel]
    if 'console.out ⇇ "§\\n"(total)' not in main_orig:
        raise RuntimeError(f"cannot apply semantic root edit to {main_rel}")
    main_edit = main_orig.replace('console.out ⇇ "§\\n"(total)', 'console.out ⇇ "§\\n"(total + 5)', 1)
    _write_text(cand_pkg / main_rel, main_edit)
    root_entry = run_wasm_step("wasm_build_root_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    root_entry["oracle_output_changed"] = root_entry["ref_wasm_sha12"] != mid_sha
    if not root_entry["oracle_output_changed"]:
        root_entry["ok"] = False

    _write_text(cand_pkg / leaf_rel, leaf_orig)
    _write_text(cand_pkg / helper_rel, helper_orig)
    _write_text(cand_pkg / main_rel, main_orig)
    run_wasm_step("wasm_build_revert", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exit=0)
    run_wasm_step("wasm_build_revert_warm", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)

    # Wasm emit matrix: cold, warm, bypass, --no-ir-cache
    run_wasm_step("wasm_emit_cold", "emit-wasm", emit_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    run_wasm_step("wasm_emit_warm_noop", "emit-wasm", emit_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)
    run_wasm_step("wasm_emit_bypass", "emit-wasm", emit_wasm, {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    run_wasm_step(
        "wasm_emit_no_ir_cache_flag",
        "emit-wasm",
        lambda v, p, o: [*emit_wasm(v, p, o), "--no-ir-cache"],
        {IR_CACHE_ENV: "1"},
        expect_exact_hit=False,
        expect_exit=0,
    )

    # Check matrix (isolated ir/v1/check)
    run_wasm_step("check_cold", "check", check_args, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=False, expect_exit=0)
    run_wasm_step("check_warm_noop", "check", check_args, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)
    _write_text(cand_pkg / leaf_rel, leaf_edit)
    run_wasm_step("check_leaf_edit", "check", check_args, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=False, expect_exit=0)
    _write_text(cand_pkg / leaf_rel, leaf_orig)

    # Warning-bearing & --deny-warnings
    _write_text(
        cand_pkg / leaf_rel,
        leaf_orig + "\n@ public\nfn n4_warn() → int {\n    let int unused_local ← 42\n    return 7\n}\n",
    )
    run_wasm_step("warn_wasm_build_cold", "warnings", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)
    run_wasm_step("warn_wasm_build_warm", "warnings", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)
    run_wasm_step("warn_check_cold", "warnings", check_args, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=False, expect_exit=0)
    run_wasm_step("warn_check_warm", "warnings", check_args, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=True, expect_exit=0)
    run_wasm_step("warn_check_deny_warnings", "warnings", check_deny, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=False, expect_exit=65)
    run_wasm_step("warn_build_deny_warnings", "warnings", build_deny, {IR_CACHE_ENV: "1"}, expect_wasm=False, expect_exact_hit=False, expect_exit=64)
    _write_text(cand_pkg / leaf_rel, leaf_orig)

    # 2. Multi-command package: build --target clif, test, run
    mc_root = tmp / "mc_cand"
    mc_pkg = _make_multi_cmd_pkg(mc_root)
    mc_ref_root = tmp / "mc_ref"
    mc_math_orig = (mc_pkg / "src/math.fab").read_text(encoding="utf-8")
    mc_math_edit = mc_math_orig.replace("return x * 3 + 7", "return x * 3 + 8", 1)
    mc_proba_orig = (mc_pkg / "src/math.proba").read_text(encoding="utf-8")
    mc_proba_edit = mc_proba_orig.replace("compute(10) ≡ 37", "compute(10) ≡ 38", 1)

    def sync_mc_ref() -> pathlib.Path:
        if mc_ref_root.exists():
            shutil.rmtree(mc_ref_root)
        _copy_tree(mc_root, mc_ref_root)
        ref_pkg = mc_ref_root / "multicmd_pkg"
        if (ref_pkg / CACHE_REL_ROOT).exists():
            shutil.rmtree(ref_pkg / CACHE_REL_ROOT)
        return ref_pkg

    def run_clif_step(
        name: str,
        env_extra: dict[str, str],
        expected_stdout: str,
        expect_exact_hit: bool | None = None,
    ) -> None:
        nonlocal false_hits
        out_c = tmp / "clif_c_out"
        out_r = tmp / "clif_r_out"
        for d in (out_c, out_r):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        ref_pkg = sync_mc_ref()
        cand = _measure_cmd(faber_bin, ["build", "-t", "clif", "-o", str(out_c), str(mc_pkg)], mc_pkg, home_dir, env_extra, phase_cand)
        ref = _measure_cmd(faber_bin, ["build", "-t", "clif", "-o", str(out_r), str(ref_pkg), "--no-ir-cache"], ref_pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_ref)
        exe_c = out_c / "n4_multicmd"
        exe_r = out_r / "n4_multicmd"
        run_c = subprocess.run([str(exe_c)], capture_output=True, text=True, timeout=30) if exe_c.is_file() else None
        run_r = subprocess.run([str(exe_r)], capture_output=True, text=True, timeout=30) if exe_r.is_file() else None
        out_match = (
            run_c is not None
            and run_r is not None
            and run_c.returncode == run_r.returncode == 0
            and run_c.stdout == run_r.stdout == expected_stdout
        )
        c_tree = _snapshot_output_tree(out_c)
        r_tree = _snapshot_output_tree(out_r)
        tree_keys_match = sorted(c_tree.keys()) == sorted(r_tree.keys()) and all(
            c_tree[k][1] == r_tree[k][1] for k in c_tree
        )
        c_err = _norm_text(cand["stderr"], [(mc_root, "<ROOT>"), (out_c, "<OUT>")])
        r_err = _norm_text(ref["stderr"], [(mc_ref_root, "<ROOT>"), (out_r, "<OUT>")])
        diag_match = c_err == r_err
        m = _phase_metrics(cand["phases"])
        rm = _phase_metrics(ref["phases"])
        ref_clean = _ref_cache_clean(ref_pkg, ref["phases"])
        exit_match = cand["exit_code"] == ref["exit_code"] == 0
        hit_ok = expect_exact_hit is None or (m["exact_hits"] > 0) == expect_exact_hit
        fh = (m["exact_hits"] > 0 or m["skipped"] > 0 or m["reloaded"] > 0) and (
            not exit_match or not out_match or not tree_keys_match or not diag_match
        )
        if fh:
            false_hits += 1
        ok = exit_match and out_match and tree_keys_match and diag_match and hit_ok and ref_clean and not fh
        results.append({
            "name": name,
            "route": "build-clif",
            "ok": ok,
            "false_hit": fh,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "ref_cache_clean": ref_clean,
            "stdout_match": out_match,
            "tree_modes_match": tree_keys_match,
            "diag_match": diag_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
            "ref_metrics": rm,
        })

    # Opt-in unset check on clif
    run_clif_step("clif_opt_in_unset", {}, "37\n", expect_exact_hit=False)
    clif_unset_created = (mc_pkg / CACHE_REL_ROOT).exists()
    if clif_unset_created:
        results[-1]["ok"] = False
        results[-1]["store_created"] = True

    run_clif_step("clif_cold", {IR_CACHE_ENV: "1"}, "37\n", expect_exact_hit=False)
    run_clif_step("clif_warm_noop", {IR_CACHE_ENV: "1"}, "37\n", expect_exact_hit=True)
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    run_clif_step("clif_leaf_edit", {IR_CACHE_ENV: "1"}, "38\n", expect_exact_hit=False)
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    run_clif_step("clif_revert", {IR_CACHE_ENV: "1"}, "37\n", expect_exact_hit=False)
    run_clif_step("clif_revert_warm", {IR_CACHE_ENV: "1"}, "37\n", expect_exact_hit=True)

    def run_cmd_step(
        name: str,
        route: str,
        args_fn: Any,
        env_extra: dict[str, str],
        normalize_json: bool = False,
        expect_exact_hit: bool | None = None,
    ) -> dict[str, Any]:
        nonlocal false_hits
        ref_pkg = sync_mc_ref()
        cand = _measure_cmd(faber_bin, args_fn(mc_pkg), mc_pkg, home_dir, env_extra, phase_cand)
        ref = _measure_cmd(faber_bin, [*args_fn(ref_pkg), "--no-ir-cache"], ref_pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_ref)
        c_out = (
            _norm_text(_norm_test_json(cand["stdout"]), [(mc_root, "<ROOT>")])
            if normalize_json
            else _norm_text(cand["stdout"], [(mc_root, "<ROOT>")])
        )
        r_out = (
            _norm_text(_norm_test_json(ref["stdout"]), [(mc_ref_root, "<ROOT>")])
            if normalize_json
            else _norm_text(ref["stdout"], [(mc_ref_root, "<ROOT>")])
        )
        c_err = _norm_text(cand["stderr"], [(mc_root, "<ROOT>")])
        r_err = _norm_text(ref["stderr"], [(mc_ref_root, "<ROOT>")])
        m = _phase_metrics(cand["phases"])
        rm = _phase_metrics(ref["phases"])
        ref_clean = _ref_cache_clean(ref_pkg, ref["phases"])
        exit_match = cand["exit_code"] == ref["exit_code"]
        out_match = c_out == r_out
        err_match = c_err == r_err
        hit_ok = expect_exact_hit is None or (m["exact_hits"] > 0) == expect_exact_hit
        fh = m["exact_hits"] > 0 and (not exit_match or not out_match or not err_match)
        if fh:
            false_hits += 1
        ok = exit_match and out_match and err_match and hit_ok and ref_clean and not fh
        entry: dict[str, Any] = {
            "name": name,
            "route": route,
            "ok": ok,
            "false_hit": fh,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "ref_cache_clean": ref_clean,
            "stdout_match": out_match,
            "stderr_match": err_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
            "ref_metrics": rm,
        }
        if not ok:
            entry["cand_stdout"] = c_out
            entry["ref_stdout"] = r_out
            entry["cand_stderr"] = c_err
            entry["ref_stderr"] = r_err
        results.append(entry)
        return entry

    # Test matrix (isolated ir/v1/test)
    run_cmd_step("test_cold", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True, expect_exact_hit=False)
    run_cmd_step("test_warm_noop", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True, expect_exact_hit=True)
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    _write_text(mc_pkg / "src/math.proba", mc_proba_edit)
    run_cmd_step("test_source_and_proba_edit", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True, expect_exact_hit=False)
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    _write_text(mc_pkg / "src/math.proba", mc_proba_orig)
    run_cmd_step("test_revert", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True, expect_exact_hit=False)

    # Run matrix
    run_cmd_step("run_cold", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"}, expect_exact_hit=False)
    run_cmd_step("run_warm_noop", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"}, expect_exact_hit=True)
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    run_cmd_step("run_leaf_edit", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"}, expect_exact_hit=False)
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    run_cmd_step("run_revert", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"}, expect_exact_hit=False)

    # 3. Emit AIR (authored refusal vs standalone eligible reuse), LIR (standalone), KIR (eligible + fallback)
    air_dir = tmp / "air_route"
    air_file = air_dir / "model.fab"
    _write_text(
        air_file,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n"
        "@ faber { lane = \"air\" }\n"
        "fn scale_sum(tf32[2] x) → f32 {\n    return (x + x).sum()\n}\n",
    )
    air_ref_dir = tmp / "air_route_ref"
    for label, expect_hit in [("emit_air_canonical_cold", False), ("emit_air_canonical_warm", True)]:
        if air_ref_dir.exists():
            shutil.rmtree(air_ref_dir)
        _copy_tree(air_dir, air_ref_dir)
        if (air_ref_dir / CACHE_REL_ROOT).exists():
            shutil.rmtree(air_ref_dir / CACHE_REL_ROOT)
        c_air = _measure_cmd(faber_bin, ["emit", "--target", "air", str(air_file)], air_dir, home_dir, {IR_CACHE_ENV: "1"}, phase_cand)
        r_air = _measure_cmd(faber_bin, ["emit", "--target", "air", "--no-ir-cache", str(air_ref_dir / "model.fab")], air_ref_dir, home_dir, {IR_CACHE_ENV: "1"}, phase_ref)
        m_air = _phase_metrics(c_air["phases"])
        ref_clean_air = _ref_cache_clean(air_ref_dir, r_air["phases"])
        parity_air = (
            c_air["exit_code"] == r_air["exit_code"] == 0
            and c_air["stdout"] == r_air["stdout"]
            and c_air["stderr"] == r_air["stderr"]
        )
        head_exists = (air_dir / CACHE_REL_ROOT / "heads" / "air.json").is_file()
        hit_ok = (m_air["exact_hits"] == 1 and m_air["generations_published"] == 0) if expect_hit else (m_air["exact_hits"] == 0 and m_air["generations_published"] == 1)
        fh = m_air["exact_hits"] > 0 and not parity_air
        if fh:
            false_hits += 1
        ok_air = parity_air and ref_clean_air and hit_ok and head_exists and not fh
        results.append({
            "name": label,
            "route": "emit-air",
            "ok": ok_air,
            "false_hit": fh,
            "cand_exit": c_air["exit_code"],
            "ref_exit": r_air["exit_code"],
            "ref_cache_clean": ref_clean_air,
            "stdout_match": c_air["stdout"] == r_air["stdout"],
            "store_exists": head_exists,
            "elapsed_s": c_air["elapsed_s"],
            "ref_elapsed_s": r_air["elapsed_s"],
            "rss_mib": c_air["rss_mib"],
            "metrics": m_air,
        })

    # Eligible standalone AIR reuse (--internal-standalone-air inside a manifest-backed package)
    air_pkg = tmp / "air_standalone_pkg"
    _write_text(
        air_pkg / "faber.toml",
        '[package]\nname = "n4_air_standalone"\nversion = "0.1.0"\n'
        '[paths]\nsource = "src"\nentry = "model.fab"\n[locale]\nlocale = "en"\n',
    )
    air_pkg_file = air_pkg / "src" / "model.fab"
    _write_text(
        air_pkg_file,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n"
        "@ faber { lane = \"air\" }\n"
        "fn scale_sum(tf32[2] x) → f32 {\n    return (x + x).sum()\n}\n",
    )
    air_pkg_ref = tmp / "air_standalone_ref"
    for label, expect_hit in [("emit_air_standalone_cold", False), ("emit_air_standalone_warm", True)]:
        if air_pkg_ref.exists():
            shutil.rmtree(air_pkg_ref)
        _copy_tree(air_pkg, air_pkg_ref)
        if (air_pkg_ref / CACHE_REL_ROOT).exists():
            shutil.rmtree(air_pkg_ref / CACHE_REL_ROOT)
        c = _measure_cmd(
            faber_bin,
            ["emit", "--target", "air", "--internal-standalone-air", str(air_pkg_file)],
            air_pkg,
            home_dir,
            {IR_CACHE_ENV: "1"},
            phase_cand,
        )
        r = _measure_cmd(
            faber_bin,
            ["emit", "--target", "air", "--internal-standalone-air", "--no-ir-cache", str(air_pkg_ref / "src" / "model.fab")],
            air_pkg_ref,
            home_dir,
            {IR_CACHE_ENV: "1"},
            phase_ref,
        )
        m = _phase_metrics(c["phases"])
        ref_clean = _ref_cache_clean(air_pkg_ref, r["phases"])
        parity = c["exit_code"] == r["exit_code"] == 0 and c["stdout"] == r["stdout"] and c["stderr"] == r["stderr"]
        fh = m["exact_hits"] > 0 and not parity
        if fh:
            false_hits += 1
        ok = parity and ref_clean and (m["exact_hits"] > 0) == expect_hit and not fh
        results.append({
            "name": label,
            "route": "emit-air-standalone",
            "ok": ok,
            "false_hit": fh,
            "cand_exit": c["exit_code"],
            "ref_exit": r["exit_code"],
            "ref_cache_clean": ref_clean,
            "stdout_match": c["stdout"] == r["stdout"],
            "store_exists": (air_pkg / CACHE_REL_ROOT).exists(),
            "elapsed_s": c["elapsed_s"],
            "ref_elapsed_s": r["elapsed_s"],
            "rss_mib": c["rss_mib"],
            "metrics": m,
        })

    lir_dir = tmp / "lir_route"
    lir_file = lir_dir / "main.fab"
    _write_text(lir_file, "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}\n")
    lir_ref_dir = tmp / "lir_route_ref"
    for label, expect_hit in [("emit_lir_cold", False), ("emit_lir_warm", True)]:
        if lir_ref_dir.exists():
            shutil.rmtree(lir_ref_dir)
        _copy_tree(lir_dir, lir_ref_dir)
        if (lir_ref_dir / CACHE_REL_ROOT).exists():
            shutil.rmtree(lir_ref_dir / CACHE_REL_ROOT)
        c = _measure_cmd(faber_bin, ["emit", "--target", "lir", str(lir_file)], lir_dir, home_dir, {IR_CACHE_ENV: "1"}, phase_cand)
        r = _measure_cmd(faber_bin, ["emit", "--target", "lir", "--no-ir-cache", str(lir_ref_dir / "main.fab")], lir_ref_dir, home_dir, {IR_CACHE_ENV: "1"}, phase_ref)
        m = _phase_metrics(c["phases"])
        ref_clean = _ref_cache_clean(lir_ref_dir, r["phases"])
        parity = c["exit_code"] == r["exit_code"] and c["stdout"] == r["stdout"] and c["stderr"] == r["stderr"]
        allowed_codes = (0,) if require_lir else (0, 69)
        hit_ok = True if c["exit_code"] == 69 else (m["exact_hits"] > 0) == expect_hit
        fh = m["exact_hits"] > 0 and not parity
        if fh:
            false_hits += 1
        ok = parity and c["exit_code"] in allowed_codes and hit_ok and ref_clean and not fh
        results.append({
            "name": label,
            "route": "emit-lir",
            "ok": ok,
            "false_hit": fh,
            "cand_exit": c["exit_code"],
            "ref_exit": r["exit_code"],
            "ref_cache_clean": ref_clean,
            "stdout_match": c["stdout"] == r["stdout"],
            "feature_disabled": c["exit_code"] == 69,
            "elapsed_s": c["elapsed_s"],
            "ref_elapsed_s": r["elapsed_s"],
            "rss_mib": c["rss_mib"],
            "metrics": m,
        })

    # Eligible KIR fixture (`repeat_hit_demo`) proving cold publish + warm hit
    kir_elig = _make_eligible_kir_pkg(tmp)
    kir_elig_ref = tmp / "kir_eligible_ref"
    for label, expect_hit in [("emit_kir_eligible_cold", False), ("emit_kir_eligible_warm", True)]:
        if kir_elig_ref.exists():
            shutil.rmtree(kir_elig_ref)
        _copy_tree(kir_elig, kir_elig_ref)
        if (kir_elig_ref / CACHE_REL_ROOT).exists():
            shutil.rmtree(kir_elig_ref / CACHE_REL_ROOT)
        c = _measure_cmd(
            faber_bin,
            ["emit", "--target", "kir", "--kir-target", "cranelift", str(kir_elig)],
            kir_elig,
            home_dir,
            {IR_CACHE_ENV: "1"},
            phase_cand,
        )
        r = _measure_cmd(
            faber_bin,
            ["emit", "--target", "kir", "--kir-target", "cranelift", "--no-ir-cache", str(kir_elig_ref)],
            kir_elig_ref,
            home_dir,
            {IR_CACHE_ENV: "1"},
            phase_ref,
        )
        m = _phase_metrics(c["phases"])
        ref_clean = _ref_cache_clean(kir_elig_ref, r["phases"])
        parity = c["exit_code"] == r["exit_code"] == 0 and c["stdout"] == r["stdout"] and c["stderr"] == r["stderr"]
        fh = m["exact_hits"] > 0 and not parity
        if fh:
            false_hits += 1
        ok = (
            parity
            and ref_clean
            and (m["exact_hits"] > 0) == expect_hit
            and (kir_elig / CACHE_REL_ROOT).exists()
            and not fh
        )
        results.append({
            "name": label,
            "route": "emit-kir-eligible",
            "ok": ok,
            "false_hit": fh,
            "cand_exit": c["exit_code"],
            "ref_exit": r["exit_code"],
            "ref_cache_clean": ref_clean,
            "stdout_match": c["stdout"] == r["stdout"],
            "store_exists": (kir_elig / CACHE_REL_ROOT).exists(),
            "elapsed_s": c["elapsed_s"],
            "ref_elapsed_s": r["elapsed_s"],
            "rss_mib": c["rss_mib"],
            "metrics": m,
        })

    # Optional fallback KIR fixture (e.g., corpus/product/kernel-scale-add)
    if kir_fixture is not None and kir_fixture.exists():
        kir_copy = tmp / "kir_pkg"
        kir_ref = tmp / "kir_pkg_ref"
        _copy_tree(kir_fixture, kir_copy)
        for label in ("emit_kir_fallback_cold", "emit_kir_fallback_warm"):
            if kir_ref.exists():
                shutil.rmtree(kir_ref)
            _copy_tree(kir_fixture, kir_ref)
            if (kir_ref / CACHE_REL_ROOT).exists():
                shutil.rmtree(kir_ref / CACHE_REL_ROOT)
            c = _measure_cmd(
                faber_bin,
                ["emit", "--target", "kir", "--kir-target", "cranelift", str(kir_copy)],
                kir_copy,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_cand,
            )
            r = _measure_cmd(
                faber_bin,
                ["emit", "--target", "kir", "--kir-target", "cranelift", "--no-ir-cache", str(kir_ref)],
                kir_ref,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_ref,
            )
            m = _phase_metrics(c["phases"])
            ref_clean = _ref_cache_clean(kir_ref, r["phases"])
            parity = c["exit_code"] == r["exit_code"] == 0 and c["stdout"] == r["stdout"] and c["stderr"] == r["stderr"]
            fh = m["exact_hits"] > 0 and not parity
            if fh:
                false_hits += 1
            results.append({
                "name": label,
                "route": "emit-kir-fallback",
                "ok": parity and ref_clean and not fh,
                "false_hit": fh,
                "cand_exit": c["exit_code"],
                "ref_exit": r["exit_code"],
                "ref_cache_clean": ref_clean,
                "stdout_match": c["stdout"] == r["stdout"],
                "store_exists": (kir_copy / CACHE_REL_ROOT).exists(),
                "elapsed_s": c["elapsed_s"],
                "ref_elapsed_s": r["elapsed_s"],
                "rss_mib": c["rss_mib"],
                "metrics": m,
            })

    return results, false_hits


def _run_section_signed_inputs(
    faber_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], int]:
    results: list[dict[str, Any]] = []
    false_hits = 0
    phase_c = tmp / "signed-phase-c.json"
    phase_r = tmp / "signed-phase-r.json"

    def make_pkg(name: str, helper_body: str, digest_override: str | None = None, raw_suffix: str | None = None) -> pathlib.Path:
        pkg = tmp / name
        _write_text(
            pkg / "faber.toml",
            f'[package]\nname = "{name}"\n[paths]\nsource = "src"\nentry = "main.fab"\n',
        )
        helper_unsigned = f'+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn value() → int {{ return {helper_body} }}\n'
        helper_text = helper_unsigned + raw_suffix if raw_suffix is not None else _make_signed_doc(helper_unsigned, digest_override)
        _write_text(pkg / "src/helper.fab", helper_text)
        main_unsigned = (
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            'import from "./helper" let helper\n'
            'import from "norma:console" let console\n'
            'main {\n  console.print("§"(helper.value()))\n}\n'
        )
        _write_text(pkg / "src/main.fab", _make_signed_doc(main_unsigned))
        return pkg

    cases = [
        ("signed_valid_cold_warm", "42", None, None),
        ("signed_tampered_digest", "99", "00" * 32, None),
        ("signed_malformed_trailer", "42", None, "\n+++ signature bad-header\nnot-toml\n"),
    ]
    for case_name, val, d_ovr, raw_suf in cases:
        cand_pkg = make_pkg(f"{case_name}_c", val, d_ovr, raw_suf)
        ref_pkg = make_pkg(f"{case_name}_r", val, d_ovr, raw_suf)
        before_shas = _snapshot_fab_sources(cand_pkg)
        for sub in ("cold", "warm"):
            out_c = tmp / f"{case_name}_{sub}_oc"
            out_r = tmp / f"{case_name}_{sub}_or"
            out_c.mkdir(parents=True, exist_ok=True)
            out_r.mkdir(parents=True, exist_ok=True)
            c = _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "-o", str(out_c), str(cand_pkg)],
                cand_pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_c,
            )
            r = _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "-o", str(out_r), str(ref_pkg), "--no-ir-cache"],
                ref_pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_r,
            )
            cw = _sha256_file(_find_first_wasm(out_c))
            rw = _sha256_file(_find_first_wasm(out_r))
            after_shas = _snapshot_fab_sources(cand_pkg)
            bytes_preserved = before_shas == after_shas
            exit_match = c["exit_code"] == r["exit_code"]
            wasm_match = cw == rw
            ref_clean = _ref_cache_clean(ref_pkg, r["phases"])
            nc = _norm_text(c["stderr"], [(cand_pkg, "<ROOT>"), (out_c, "<OUT>")])
            nr = _norm_text(r["stderr"], [(ref_pkg, "<ROOT>"), (out_r, "<OUT>")])
            diag_match = nc == nr
            m = _phase_metrics(c["phases"])
            fh = m["exact_hits"] > 0 and (not exit_match or not wasm_match or not diag_match)
            if fh:
                false_hits += 1
            results.append({
                "name": f"{case_name}_{sub}",
                "ok": exit_match and wasm_match and diag_match and bytes_preserved and ref_clean and not fh,
                "false_hit": fh,
                "cand_exit": c["exit_code"],
                "ref_exit": r["exit_code"],
                "ref_cache_clean": ref_clean,
                "wasm_match": wasm_match,
                "diag_match": diag_match,
                "bytes_preserved": bytes_preserved,
                "store_exists": (cand_pkg / CACHE_REL_ROOT).exists(),
                "metrics": m,
            })

    return results, false_hits


def _run_section_concurrency(
    faber_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
) -> dict[str, Any]:
    conc_root = tmp / "conc_pkg"
    vendor, pkg, _ = base.build_diamond_fixture(
        root=conc_root,
        profile=base._parse_profiles("2:2:16")[0],
    )
    # Clean reference wasm SHA
    ref_out = tmp / "conc_ref_out"
    ref_out.mkdir(parents=True)
    ref_res = _measure_cmd(
        faber_bin,
        ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(ref_out), str(pkg), "--no-ir-cache"],
        pkg,
        home_dir,
        {IR_CACHE_ENV: "1"},
        tmp / "conc_ref_phase.json",
    )
    ref_sha = _sha256_file(_find_first_wasm(ref_out))
    assert ref_res["exit_code"] == 0 and ref_sha is not None and _ref_cache_clean(pkg, ref_res["phases"])

    def worker(kind: str, idx: int, phase_tag: str) -> dict[str, Any]:
        out_d = tmp / f"conc_{phase_tag}_{kind}_{idx}_out"
        out_d.mkdir(parents=True, exist_ok=True)
        phase_f = tmp / f"conc_{phase_tag}_{kind}_{idx}_phase.json"
        if kind == "build":
            args = ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_d), str(pkg)]
        else:
            args = ["check", "--library-home", str(vendor), str(pkg)]
        res = _measure_cmd(faber_bin, args, pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_f)
        sha = _sha256_file(_find_first_wasm(out_d)) if kind == "build" else None
        return {
            "kind": kind,
            "idx": idx,
            "exit_code": res["exit_code"],
            "wasm_match": kind != "build" or sha == ref_sha,
            "elapsed_s": res["elapsed_s"],
            "metrics": _phase_metrics(res["phases"]),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        cold_builds = list(ex.map(lambda i: worker("build", i, "cold"), range(6)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        warm_builds = list(ex.map(lambda i: worker("build", i, "warm"), range(6)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        checks = list(ex.map(lambda i: worker("check", i, "check"), range(4)))

    store = pkg / CACHE_REL_ROOT
    lingering_pins = _count_files(store / "pins", ".json")
    # Verify head & every generation manifest parse cleanly
    bad_manifests = 0
    for manifest in list((store / "generations").glob("*.json")):
        try:
            json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            bad_manifests += 1
    head_ok = True
    for hp in (store / "heads" / "wasm-build.json", store / "heads" / "check.json"):
        if hp.is_file():
            try:
                json.loads(hp.read_text(encoding="utf-8"))
            except Exception:
                head_ok = False

    all_ok = (
        all(w["exit_code"] == 0 and w["wasm_match"] for w in cold_builds + warm_builds)
        and all(w["exit_code"] == 0 for w in checks)
        and lingering_pins == 0
        and bad_manifests == 0
        and head_ok
    )
    return {
        "ok": all_ok,
        "ref_wasm_sha12": ref_sha[:12],
        "cold_builds": cold_builds,
        "warm_builds": warm_builds,
        "checks": checks,
        "lingering_pins": lingering_pins,
        "bad_manifests": bad_manifests,
        "head_ok": head_ok,
        "warm_hits": sum(1 for w in warm_builds if w["metrics"]["exact_hits"] > 0),
        "warm_plugin_zero": sum(1 for w in warm_builds if w["metrics"]["plugin_launches"] == 0),
    }


def _run_section_sustained_edits_and_clean(
    faber_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
    iterations: int,
    max_bytes_override: int = 1_500_000,
) -> dict[str, Any]:
    root = tmp / "gc_pkg"
    vendor, pkg, _ = base.build_diamond_fixture(
        root=root,
        profile=base._parse_profiles("2:2:16")[0],
    )
    leaf_path = next(p for p in sorted(pkg.rglob("*.fab")) if "target" not in p.parts and p.name == "leaf.fab")
    leaf_orig = leaf_path.read_text(encoding="utf-8")
    sources_before = _snapshot_fab_sources(pkg)
    store = pkg / CACHE_REL_ROOT
    phase_f = tmp / "gc_phase.json"
    out_d = tmp / "gc_out"
    snapshots: list[dict[str, Any]] = []
    prev_gens: set[str] = set()
    evicted_gens = 0
    peak_bytes = 0

    for i in range(1, iterations + 1):
        if out_d.exists():
            shutil.rmtree(out_d)
        out_d.mkdir(parents=True)
        _write_text(leaf_path, f"{leaf_orig}\n@ public\nfn n4_iter_{i}() → int {{ return {i} }}\n")
        res = _measure_cmd(
            faber_bin,
            ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_d), str(pkg)],
            pkg,
            home_dir,
            {IR_CACHE_ENV: "1", INTERNAL_MAX_BYTES_ENV: str(max_bytes_override)},
            phase_f,
        )
        if res["exit_code"] != 0:
            return {"ok": False, "error": f"iter {i} failed: {res['stderr']}"}
        bd = _store_breakdown(store)
        bd["iter"] = i
        bd["elapsed_s"] = res["elapsed_s"]
        gen_dir = store / "generations"
        current_gens = {p.name for p in gen_dir.glob("*.json")} if gen_dir.is_dir() else set()
        evicted_now = prev_gens - current_gens
        evicted_gens += len(evicted_now)
        prev_gens = current_gens
        bd["generation_count"] = len(current_gens)
        bd["evicted_this_iter"] = len(evicted_now)
        peak_bytes = max(peak_bytes, bd["total"])
        snapshots.append(bd)

    settled_bytes = snapshots[-1]["total"] if snapshots else 0

    # Also populate check and test route heads before auditing with `faber cache`.
    _measure_cmd(faber_bin, ["check", "--library-home", str(vendor), str(pkg)], pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_f)
    _measure_cmd(faber_bin, ["test", "--library-home", str(vendor), str(pkg)], pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_f)

    status_before_res = _measure_cmd(faber_bin, ["cache", "status", "--json", str(pkg)], pkg, home_dir, {}, phase_f)
    doctor_before_res = _measure_cmd(faber_bin, ["cache", "doctor", "--json", str(pkg)], pkg, home_dir, {}, phase_f)
    gc_res = _measure_cmd(
        faber_bin,
        ["cache", "gc", "--json", str(pkg)],
        pkg,
        home_dir,
        {INTERNAL_MAX_BYTES_ENV: str(max_bytes_override)},
        phase_f,
    )
    status_before = json.loads(status_before_res["stdout"]) if status_before_res["exit_code"] == 0 else {}
    doctor_before = json.loads(doctor_before_res["stdout"]) if doctor_before_res["exit_code"] == 0 else {}
    gc_payload = json.loads(gc_res["stdout"]) if gc_res["exit_code"] == 0 else {}

    # Plant unexpected disposable regular files and symlinks inside cache subtrees to verify clean safety.
    outside_sentinel = tmp / "gc_outside_sentinel.txt"
    outside_sentinel.write_text("must-survive-clean", encoding="utf-8")
    frag_root = store / "wasm-fragments"
    frag_sub = next((p for p in frag_root.iterdir() if p.is_dir()), None) if frag_root.is_dir() else None
    unexpected_paths: list[pathlib.Path] = []
    symlink_paths: list[pathlib.Path] = []
    if frag_sub is not None:
        keep_frag = frag_sub / "unexpected-keep.txt"
        keep_frag.write_text("unexpected-frag", encoding="utf-8")
        sym_frag = frag_sub / "external-link.fwlf"
        sym_frag.symlink_to(outside_sentinel)
        unexpected_paths.append(keep_frag)
        symlink_paths.append(sym_frag)
    out_idx = store / "outputs" / "index"
    if out_idx.is_dir():
        keep_out = out_idx / "unexpected-keep.txt"
        keep_out.write_text("unexpected-out", encoding="utf-8")
        sym_out = out_idx / "external-link.json"
        sym_out.symlink_to(outside_sentinel)
        unexpected_paths.append(keep_out)
        symlink_paths.append(sym_out)

    # Restore original leaf so we check source preservation across clean
    _write_text(leaf_path, leaf_orig)
    before_clean = _store_breakdown(store)
    before_clean_sources = _snapshot_fab_sources(pkg)

    clean_res = _measure_cmd(faber_bin, ["cache", "clean", "--json", str(pkg)], pkg, home_dir, {}, phase_f)
    clean_payload = json.loads(clean_res["stdout"]) if clean_res["exit_code"] == 0 else {}
    after_clean = _store_breakdown(store)
    after_clean_sources = _snapshot_fab_sources(pkg)

    # Quiescent `faber cache clean` sweeps all disposable entries (including unexpected regular
    # files), leaving zero payload bytes while preserving symlinks and external targets.
    unexpected_swept = all(not p.exists() for p in unexpected_paths)
    symlinks_preserved = all(p.is_symlink() for p in symlink_paths)
    sentinel_intact = outside_sentinel.read_text(encoding="utf-8") == "must-survive-clean"
    leftover_subtrees: dict[str, int] = {}
    for k in ("blobs", "generations", "outputs", "wasm_fragments", "check", "test", "head_json", "tmp"):
        rem = after_clean[k]
        if rem > 0:
            leftover_subtrees[k] = rem

    # Bounded GC & clean assertions:
    # - multiple real eviction cycles occurred (when iterations >= 6)
    # - peak bytes stayed bounded (<= 1.5x budget to allow transient in-flight fragment/output write)
    # - settled bytes stayed <= max_bytes_override
    # - clean left zero payload bytes across all subtrees
    min_evictions = 3 if iterations >= 6 else 0
    gc_bounded = peak_bytes <= int(max_bytes_override * 1.5) and settled_bytes <= max_bytes_override
    ok = (
        status_before_res["exit_code"] == 0
        and doctor_before_res["exit_code"] == 0
        and bool(doctor_before.get("healthy", False))
        and gc_res["exit_code"] == 0
        and clean_res["exit_code"] == 0
        and clean_payload.get("bytes_after") == 0
        and before_clean_sources == after_clean_sources == sources_before
        and evicted_gens >= min_evictions
        and gc_bounded
        and after_clean["total"] == 0
        and len(leftover_subtrees) == 0
        and unexpected_swept
        and symlinks_preserved
        and sentinel_intact
    )
    return {
        "ok": ok,
        "iterations": iterations,
        "budget_max_bytes": max_bytes_override,
        "peak_bytes": peak_bytes,
        "settled_bytes": settled_bytes,
        "evicted_generations": evicted_gens,
        "gc_bounded": gc_bounded,
        "status_before": status_before,
        "doctor_before": {"healthy": doctor_before.get("healthy"), "error_count": doctor_before.get("error_count")},
        "gc_result": gc_payload,
        "snapshots": snapshots,
        "before_clean": before_clean,
        "after_clean": after_clean,
        "clean_exit": clean_res["exit_code"],
        "clean_result": clean_payload,
        "sources_untouched": before_clean_sources == after_clean_sources == sources_before,
        "unexpected_swept": unexpected_swept,
        "symlinks_preserved": symlinks_preserved,
        "sentinel_intact": sentinel_intact,
        "leftover_subtrees": leftover_subtrees,
    }


def _run_section_fault_injection(
    faber_bin: pathlib.Path,
    plugin_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], int]:
    results: list[dict[str, Any]] = []
    false_hits = 0
    phase_f = tmp / "fault_phase.json"

    def make_seeded_pkg(name: str) -> tuple[pathlib.Path, pathlib.Path, str]:
        root = tmp / f"fault_{name}"
        vendor, pkg, _ = base.build_diamond_fixture(
            root=root,
            profile=base._parse_profiles("2:2:16")[0],
        )
        out_d = tmp / f"fault_{name}_seed_out"
        out_d.mkdir(parents=True)
        res = _measure_cmd(
            faber_bin,
            ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_d), str(pkg)],
            pkg,
            home_dir,
            {IR_CACHE_ENV: "1"},
            phase_f,
        )
        assert res["exit_code"] == 0, f"seed {name} failed: {res['stderr']}"
        sha = _sha256_file(_find_first_wasm(out_d))
        assert sha is not None
        return vendor, pkg, sha

    faults = [
        "corrupt_head_json",
        "corrupt_generation_manifest",
        "corrupt_hir_blob",
        "corrupt_hir_blob_no_outputs",
        "corrupt_output_blob",
        "corrupt_output_index",
        "corrupt_wasm_fragment",
        "readonly_store",
    ]
    for fault in faults:
        vendor, pkg, expected_sha = make_seeded_pkg(fault)
        store = pkg / CACHE_REL_ROOT
        before_sources = _snapshot_fab_sources(pkg)
        chmod_target: tuple[pathlib.Path, int] | None = None
        if fault == "corrupt_head_json":
            (store / "heads" / "wasm-build.json").write_text("{not-valid-json", encoding="utf-8")
        elif fault == "corrupt_generation_manifest":
            gen = next((store / "generations").glob("*.json"))
            gen.write_text("{corrupt-manifest", encoding="utf-8")
        elif fault == "corrupt_hir_blob":
            blob = sorted((store / "blobs").rglob("*.blob"))[0]
            blob.write_bytes(b"corrupt-hir-blob-bytes")
        elif fault == "corrupt_hir_blob_no_outputs":
            if (store / "outputs").exists():
                shutil.rmtree(store / "outputs")
            blob = sorted((store / "blobs").rglob("*.blob"))[0]
            blob.write_bytes(b"corrupt-hir-blob-bytes")
        elif fault == "corrupt_output_blob":
            blob = sorted((store / "outputs" / "blobs").rglob("*.blob"))[0]
            blob.write_bytes(b"corrupt-output-wasm-bytes")
        elif fault == "corrupt_output_index":
            idx = sorted((store / "outputs" / "index").glob("*.json"))[0]
            idx.write_text("{corrupt-index", encoding="utf-8")
        elif fault == "corrupt_wasm_fragment":
            # Seed through a tiny wrapper capturing package.json so we target the exact `.fwlf`
            # digest for an unchanged module (`src/core/util.fab`).
            capture_json = tmp / f"fault_{fault}_pkg_manifest.json"
            wrap_dir = tmp / f"fault_{fault}_wrap_bin"
            wrap_dir.mkdir(parents=True, exist_ok=True)
            wrap_bin = wrap_dir / "faber-emit-wasm"
            wrap_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import os, shutil, subprocess, sys\n"
                f"REAL = {json.dumps(str(plugin_bin))}\n"
                f"OUT = {json.dumps(str(capture_json))}\n"
                "if len(sys.argv) >= 3 and sys.argv[1] in ('emit', 'build', 'build-files') and os.path.isdir(sys.argv[2]):\n"
                "    manifest = os.path.join(sys.argv[2], 'package.json')\n"
                "    if os.path.isfile(manifest):\n"
                "        shutil.copyfile(manifest, OUT)\n"
                "sys.exit(subprocess.call([REAL, *sys.argv[1:]]))\n",
                encoding="utf-8",
            )
            wrap_bin.chmod(0o755)
            wrap_home = tmp / f"fault_{fault}_wrap_home"
            d5._setup_plugin_home(wrap_home, wrap_bin)
            # Rebuild a fresh store via the wrapper so the emitter SHA matches wrap_bin vs plugin_bin.
            # Instead, read module_digest from the wrapper's package.json capture against the real store.
            probe_root = tmp / f"fault_{fault}_probe"
            shutil.copytree(pkg.parent, probe_root, ignore=shutil.ignore_patterns("target"))
            probe_vendor = probe_root / vendor.relative_to(pkg.parent)
            probe_pkg = probe_root / pkg.relative_to(pkg.parent)
            probe_out = tmp / f"fault_{fault}_probe_out"
            probe_out.mkdir(parents=True)
            _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(probe_vendor), "-o", str(probe_out), str(probe_pkg)],
                probe_pkg,
                wrap_home,
                {IR_CACHE_ENV: "1"},
                phase_f,
            )
            target_digest = None
            if capture_json.is_file():
                pkg_doc = json.loads(capture_json.read_text(encoding="utf-8"))
                for mod_entry in pkg_doc.get("modules", []):
                    src_path = str(mod_entry.get("source", ""))
                    if src_path.endswith("src/core/util.fab"):
                        target_digest = mod_entry.get("module_digest")
                        break
            frags = sorted((store / "wasm-fragments").rglob("*.fwlf"))
            target_frag = next((p for p in frags if target_digest and p.stem == target_digest), None)
            if target_frag is None:
                results.append({"name": fault, "ok": False, "error": f"could not locate .fwlf for unchanged src/core/util.fab (digest={target_digest}, count={len(frags)})"})
                continue
            target_frag.write_bytes(b"CORRUPT-FWLF-DATA")
            # Edit leaf.fab semantically so L1 misses and L3 loads unchanged modules including src/core/util.fab.
            leaf = next(p for p in sorted(pkg.rglob("*.fab")) if "target" not in p.parts and p.name == "leaf.fab")
            orig = leaf.read_text(encoding="utf-8")
            _write_text(leaf, orig.replace("return 13", "return 14", 1))
            clean_out = tmp / f"fault_{fault}_clean_out"
            clean_out.mkdir(parents=True)
            ref_root = tmp / f"fault_{fault}_ref"
            if ref_root.exists():
                shutil.rmtree(ref_root)
            shutil.copytree(pkg.parent, ref_root, ignore=shutil.ignore_patterns("target"))
            ref_vendor = ref_root / vendor.relative_to(pkg.parent)
            ref_pkg = ref_root / pkg.relative_to(pkg.parent)
            _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(ref_vendor), "-o", str(clean_out), str(ref_pkg), "--no-ir-cache"],
                ref_pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_f,
            )
            expected_sha = _sha256_file(_find_first_wasm(clean_out)) or ""
            before_sources = _snapshot_fab_sources(pkg)
        elif fault == "readonly_store":
            orig_mode = store.stat().st_mode
            chmod_target = (store, orig_mode)
            for p in [store, *store.rglob("*")]:
                if p.is_dir():
                    os.chmod(p, 0o555)
            # Edit leaf so build attempts write to read-only store
            leaf = next(p for p in sorted(pkg.rglob("*.fab")) if "target" not in p.parts and p.name == "leaf.fab")
            _write_text(leaf, leaf.read_text(encoding="utf-8").replace("return 13", "return 14", 1))
            clean_out = tmp / f"fault_{fault}_clean_out"
            clean_out.mkdir(parents=True)
            ref_root = tmp / f"fault_{fault}_ref"
            if ref_root.exists():
                shutil.rmtree(ref_root)
            shutil.copytree(pkg.parent, ref_root, ignore=shutil.ignore_patterns("target"))
            ref_vendor = ref_root / vendor.relative_to(pkg.parent)
            ref_pkg = ref_root / pkg.relative_to(pkg.parent)
            _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(ref_vendor), "-o", str(clean_out), str(ref_pkg), "--no-ir-cache"],
                ref_pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_f,
            )
            expected_sha = _sha256_file(_find_first_wasm(clean_out)) or ""
            before_sources = _snapshot_fab_sources(pkg)

        try:
            out_d = tmp / f"fault_{fault}_out"
            out_d.mkdir(parents=True)
            extra_env = {IR_CACHE_ENV: "1"}
            frag_stats_path: pathlib.Path | None = None
            if fault == "corrupt_wasm_fragment":
                frag_stats_path = tmp / f"fault_{fault}_frag_stats.json"
                if frag_stats_path.exists():
                    frag_stats_path.unlink()
                extra_env[FRAGMENT_STATS_ENV] = str(frag_stats_path)
            res = _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_d), str(pkg)],
                pkg,
                home_dir,
                extra_env,
                phase_f,
            )
            got_sha = _sha256_file(_find_first_wasm(out_d))
            after_sources = _snapshot_fab_sources(pkg)
            m = _phase_metrics(res["phases"])
            wasm_match = got_sha == expected_sha
            fh = m["exact_hits"] > 0 and (res["exit_code"] != 0 or not wasm_match)
            if fh:
                false_hits += 1
            frag_stats: dict[str, Any] = {}
            frag_ok = True
            if frag_stats_path is not None:
                if frag_stats_path.is_file():
                    frag_stats = json.loads(frag_stats_path.read_text(encoding="utf-8"))
                frag_ok = (
                    int(frag_stats.get("corrupt_fallbacks", 0)) >= 1
                    and int(frag_stats.get("hits", 0)) >= 1
                    and int(frag_stats.get("stored_modules", 0)) >= 1
                )
            entry = {
                "name": fault,
                "ok": res["exit_code"] == 0 and wasm_match and before_sources == after_sources and frag_ok and not fh,
                "false_hit": fh,
                "exit_code": res["exit_code"],
                "wasm_match": wasm_match,
                "sources_untouched": before_sources == after_sources,
                "elapsed_s": res["elapsed_s"],
                "rss_mib": res["rss_mib"],
                "metrics": m,
            }
            if frag_stats_path is not None:
                entry["fragment_stats"] = frag_stats
                entry["fragment_corrupt_verified"] = frag_ok
            results.append(entry)
        finally:
            if chmod_target is not None:
                base_dir, mode = chmod_target
                os.chmod(base_dir, mode)
                for p in base_dir.rglob("*"):
                    if p.is_dir():
                        os.chmod(p, 0o755)

    return results, false_hits


def _snapshot_tree_stats(root: pathlib.Path) -> dict[str, tuple[int, int, int]]:
    stats: dict[str, tuple[int, int, int]] = {}
    if not root.exists():
        return stats
    for cur, _dirs, files in os.walk(root):
        for name in files:
            fp = pathlib.Path(cur) / name
            st = fp.lstat()
            stats[fp.relative_to(root).as_posix()] = (st.st_size, st.st_ino, st.st_mtime_ns)
    return stats


def _set_tree_readonly(root: pathlib.Path) -> list[tuple[pathlib.Path, int]]:
    saved: list[tuple[pathlib.Path, int]] = []
    dirs: list[tuple[pathlib.Path, int]] = []
    files: list[tuple[pathlib.Path, int]] = []
    for cur, dirnames, filenames in os.walk(root):
        cur_p = pathlib.Path(cur)
        dirs.append((cur_p, stat.S_IMODE(cur_p.lstat().st_mode)))
        for name in filenames:
            fp = cur_p / name
            st = fp.lstat()
            if stat.S_ISREG(st.st_mode):
                files.append((fp, stat.S_IMODE(st.st_mode)))
        _ = dirnames
    for fp, mode in files:
        saved.append((fp, mode))
        os.chmod(fp, 0o444)
    dirs.sort(key=lambda item: len(item[0].parts), reverse=True)
    for dp, mode in dirs:
        saved.append((dp, mode))
        os.chmod(dp, 0o555)
    return saved


def _restore_tree_modes(saved: list[tuple[pathlib.Path, int]]) -> None:
    dirs = [item for item in saved if item[0].is_dir()]
    dirs.sort(key=lambda item: len(item[0].parts))
    for dp, mode in dirs:
        try:
            os.chmod(dp, mode)
        except OSError:
            pass
    for fp, mode in saved:
        try:
            os.chmod(fp, mode)
        except OSError:
            pass


def _run_section_warm_hit_write_trace(
    faber_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
) -> dict[str, Any]:
    work = tmp / "warm_trace"
    vendor, pkg, _ = base.build_diamond_fixture(
        root=work,
        profile=base._parse_profiles("2:2:16")[0],
    )
    store = pkg / CACHE_REL_ROOT
    phase_f = tmp / "warm_trace_phase.json"
    out_cold = work / "out_cold"
    out_ro = work / "out_ro"
    out_cold.mkdir(parents=True, exist_ok=True)
    out_ro.mkdir(parents=True, exist_ok=True)

    cold = _measure_cmd(
        faber_bin,
        ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_cold), str(pkg)],
        pkg,
        home_dir,
        {IR_CACHE_ENV: "1"},
        phase_f,
    )
    if cold["exit_code"] != 0:
        return {"ok": False, "error": f"cold seed failed: {cold['stderr']}"}

    before_stats = _snapshot_tree_stats(store)
    saved_modes = _set_tree_readonly(store)
    strace_bin = shutil.which("strace")
    strace_mutations: int | None = None
    strace_lines: list[str] = []
    try:
        warm_cmd = [
            str(faber_bin),
            "build",
            "-t",
            "wasm",
            "--package",
            "--library-home",
            str(vendor),
            "-o",
            str(out_ro),
            str(pkg),
        ]
        if strace_bin is not None:
            trace_log = work / "warm.strace"
            env = os.environ.copy()
            env["HOME"] = str(home_dir)
            env[PHASE_COUNTS_ENV] = str(phase_f)
            env[IR_CACHE_ENV] = "1"
            env.pop(IR_CACHE_BYPASS_ENV, None)
            if phase_f.exists():
                phase_f.unlink()
            proc = subprocess.run(
                [
                    strace_bin,
                    "-f",
                    "-e",
                    "trace=openat,open,creat,rename,renameat,renameat2,unlink,unlinkat,mkdir,mkdirat,fsync,fdatasync",
                    "-o",
                    str(trace_log),
                    *warm_cmd,
                ],
                cwd=str(pkg),
                env=env,
                capture_output=True,
                text=True,
                timeout=180.0,
            )
            phases = json.loads(phase_f.read_text(encoding="utf-8")) if phase_f.is_file() else {}
            warm = {
                "exit_code": proc.returncode,
                "stderr": proc.stderr,
                "phases": phases,
            }
            store_str = str(store)
            write_flags = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
            mutating_ops = ("creat(", "rename", "unlink", "mkdir")
            for line in trace_log.read_text(encoding="utf-8", errors="replace").splitlines():
                if store_str not in line:
                    continue
                if any(op in line for op in mutating_ops) or any(flag in line for flag in write_flags):
                    strace_lines.append(line)
            strace_mutations = len(strace_lines)
        else:
            warm = _measure_cmd(
                faber_bin,
                warm_cmd[1:],
                pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_f,
            )
    finally:
        _restore_tree_modes(saved_modes)

    after_stats = _snapshot_tree_stats(store)
    metrics = _phase_metrics(warm["phases"])
    output_bytes = _dir_bytes(out_ro)
    output_files = _count_files(out_ro)
    phase_bytes = phase_f.stat().st_size if phase_f.is_file() else 0
    cache_store_mutations = 0 if before_stats == after_stats else -1
    if strace_mutations is not None and strace_mutations != 0:
        cache_store_mutations = strace_mutations

    ok = (
        warm["exit_code"] == 0
        and metrics["exact_hits"] == 1
        and metrics["plugin_launches"] == 0
        and before_stats == after_stats
        and (strace_mutations is None or strace_mutations == 0)
    )
    return {
        "ok": ok,
        "method": "readonly_store+strace" if strace_bin is not None else "readonly_store+stat_snapshot",
        "warm_exit": warm["exit_code"],
        "cache_store_mutations": cache_store_mutations,
        "strace_mutations": strace_mutations,
        "strace_sample": strace_lines[:10],
        "output_materialization": {"files": output_files, "bytes": output_bytes},
        "l2_transport_staging": {"document_writes": metrics["doc_writes"]},
        "instrumentation": {"phase_counts_bytes": phase_bytes},
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=pathlib.Path, required=True)
    parser.add_argument("--plugin", type=pathlib.Path, required=True)
    parser.add_argument("--kir-fixture", type=pathlib.Path, default=None)
    parser.add_argument("--gc-iterations", type=int, default=20)
    parser.add_argument("--require-lir", action="store_true")
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    faber_bin = args.faber.resolve()
    plugin_bin = args.plugin.resolve()
    kir_fixture = args.kir_fixture.resolve() if args.kir_fixture is not None else None

    with tempfile.TemporaryDirectory(prefix="faber-n4-gate-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        home_dir = tmp / "home"
        d5._setup_plugin_home(home_dir, plugin_bin)

        routes, fh_routes = _run_section_opt_in_and_routes(
            faber_bin, plugin_bin, tmp, home_dir, kir_fixture, args.require_lir
        )
        signed, fh_signed = _run_section_signed_inputs(faber_bin, tmp, home_dir)
        concurrency = _run_section_concurrency(faber_bin, tmp, home_dir)
        sustained = _run_section_sustained_edits_and_clean(faber_bin, tmp, home_dir, args.gc_iterations)
        faults, fh_faults = _run_section_fault_injection(faber_bin, plugin_bin, tmp, home_dir)
        warm_trace = _run_section_warm_hit_write_trace(faber_bin, tmp, home_dir)

    total_false_hits = fh_routes + fh_signed + fh_faults
    report = {
        "routes": routes,
        "signed_inputs": signed,
        "concurrency": concurrency,
        "sustained_gc_and_clean": sustained,
        "fault_injection": faults,
        "warm_hit_write_trace": warm_trace,
        "summary": {
            "routes_passed": sum(1 for r in routes if r["ok"]),
            "routes_total": len(routes),
            "signed_passed": sum(1 for r in signed if r["ok"]),
            "signed_total": len(signed),
            "concurrency_ok": concurrency["ok"],
            "sustained_gc_and_clean_ok": sustained["ok"],
            "faults_passed": sum(1 for r in faults if r["ok"]),
            "faults_total": len(faults),
            "warm_hit_write_trace_ok": warm_trace["ok"],
            "false_hits": total_false_hits,
        },
    }
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)

    all_ok = (
        total_false_hits == 0
        and report["summary"]["routes_passed"] == report["summary"]["routes_total"]
        and report["summary"]["signed_passed"] == report["summary"]["signed_total"]
        and concurrency["ok"]
        and sustained["ok"]
        and report["summary"]["faults_passed"] == report["summary"]["faults_total"]
        and warm_trace["ok"]
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
