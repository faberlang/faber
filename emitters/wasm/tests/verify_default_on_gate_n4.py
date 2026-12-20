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
  6. Sustained edit loop disk growth tracking + `faber clean --ir-cache` audit
  7. Fault injection (`head.json`, generation manifest, HIR blob, L1 output
     blob/index, L3 wasm fragment, and read-only store)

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
    head = store / "head.json"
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


def _make_signed_doc(unsigned: str, digest_override: str | None = None) -> str:
    digest = digest_override if digest_override is not None else _sha256_bytes(unsigned.encode("utf-8"))
    return f"{unsigned}\n+++ signature ed25519 sha256:{digest}\n{SAMPLE_SIG_PAYLOAD}"


def _run_section_opt_in_and_routes(
    faber_bin: pathlib.Path,
    plugin_bin: pathlib.Path,
    tmp: pathlib.Path,
    home_dir: pathlib.Path,
    kir_fixture: pathlib.Path | None,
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

        cand = _measure_cmd(
            faber_bin, args_fn(cand_vendor, cand_pkg, cand_out), cand_pkg, home_dir, env_extra, phase_cand
        )
        ref = _measure_cmd(
            faber_bin, args_fn(ref_vendor, ref_pkg, ref_out), ref_pkg, home_dir, {}, phase_ref
        )
        m = _phase_metrics(cand["phases"])
        cand_wasm = _find_first_wasm(cand_out) if expect_wasm else None
        ref_wasm = _find_first_wasm(ref_out) if expect_wasm else None
        cand_sha = _sha256_file(cand_wasm) if cand_wasm else None
        ref_sha = _sha256_file(ref_wasm) if ref_wasm else None
        nc = _norm_text(cand["stderr"], [(cand_root, "<ROOT>"), (cand_out, "<OUT>")])
        nr = _norm_text(ref["stderr"], [(ref_root, "<ROOT>"), (ref_out, "<OUT>")])
        exit_match = cand["exit_code"] == ref["exit_code"]
        wasm_match = (not expect_wasm) or (cand_sha is not None and cand_sha == ref_sha)
        diag_match = nc == nr
        hit_ok = expect_exact_hit is None or (m["exact_hits"] > 0) == expect_exact_hit
        plugin_ok = expect_plugin_launches is None or m["plugin_launches"] == expect_plugin_launches
        exit_ok = expect_exit is None or cand["exit_code"] == expect_exit
        fh = (m["exact_hits"] > 0 or m["skipped"] > 0 or m["reloaded"] > 0) and (
            not exit_match or not wasm_match or not diag_match
        )
        if fh:
            false_hits += 1
        ok = exit_match and wasm_match and diag_match and hit_ok and plugin_ok and exit_ok and not fh
        entry: dict[str, Any] = {
            "name": name,
            "route": route,
            "ok": ok,
            "false_hit": fh,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "wasm_match": wasm_match,
            "wasm_sha12": cand_sha[:12] if cand_sha else None,
            "diag_match": diag_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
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
    run_wasm_step("wasm_build_cold", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_plugin_launches=1, expect_exit=0)
    run_wasm_step("wasm_build_warm_noop", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=True, expect_plugin_launches=0, expect_exit=0)

    leaf_orig = orig_sources[leaf_rel]
    leaf_edit = leaf_orig.replace("return 13", "return 14", 1) if "return 13" in leaf_orig else leaf_orig + "\n# leaf edit\n"
    _write_text(cand_pkg / leaf_rel, leaf_edit)
    run_wasm_step("wasm_build_leaf_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)

    helper_orig = orig_sources[helper_rel]
    _write_text(cand_pkg / helper_rel, helper_orig + "\n# mid edit\n")
    run_wasm_step("wasm_build_mid_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)

    main_orig = orig_sources[main_rel]
    _write_text(cand_pkg / main_rel, main_orig + "\n# root edit\n")
    run_wasm_step("wasm_build_root_edit", "build-wasm", build_wasm, {IR_CACHE_ENV: "1"}, expect_exact_hit=False, expect_exit=0)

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

    def run_clif_step(name: str, env_extra: dict[str, str], expected_stdout: str) -> None:
        nonlocal false_hits
        out_c = tmp / "clif_c_out"
        out_r = tmp / "clif_r_out"
        for d in (out_c, out_r):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        ref_pkg = sync_mc_ref()
        cand = _measure_cmd(faber_bin, ["build", "-t", "clif", "-o", str(out_c), str(mc_pkg)], mc_pkg, home_dir, env_extra, phase_cand)
        ref = _measure_cmd(faber_bin, ["build", "-t", "clif", "-o", str(out_r), str(ref_pkg)], ref_pkg, home_dir, {}, phase_ref)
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
        m = _phase_metrics(cand["phases"])
        exit_match = cand["exit_code"] == ref["exit_code"] == 0
        ok = exit_match and out_match
        if not ok and m["exact_hits"] > 0:
            false_hits += 1
        results.append({
            "name": name,
            "route": "build-clif",
            "ok": ok,
            "false_hit": False,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "stdout_match": out_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
        })

    # Opt-in unset check on clif
    run_clif_step("clif_opt_in_unset", {}, "37\n")
    clif_unset_created = (mc_pkg / CACHE_REL_ROOT).exists()
    if clif_unset_created:
        results[-1]["ok"] = False
        results[-1]["store_created"] = True

    run_clif_step("clif_cold", {IR_CACHE_ENV: "1"}, "37\n")
    run_clif_step("clif_warm_noop", {IR_CACHE_ENV: "1"}, "37\n")
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    run_clif_step("clif_leaf_edit", {IR_CACHE_ENV: "1"}, "38\n")
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    run_clif_step("clif_revert", {IR_CACHE_ENV: "1"}, "37\n")

    def run_cmd_step(name: str, route: str, args_fn: Any, env_extra: dict[str, str], normalize_json: bool = False) -> dict[str, Any]:
        nonlocal false_hits
        ref_pkg = sync_mc_ref()
        cand = _measure_cmd(faber_bin, args_fn(mc_pkg), mc_pkg, home_dir, env_extra, phase_cand)
        ref = _measure_cmd(faber_bin, args_fn(ref_pkg), ref_pkg, home_dir, {}, phase_ref)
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
        exit_match = cand["exit_code"] == ref["exit_code"]
        out_match = c_out == r_out
        err_match = c_err == r_err
        fh = m["exact_hits"] > 0 and (not exit_match or not out_match or not err_match)
        if fh:
            false_hits += 1
        ok = exit_match and out_match and err_match and not fh
        entry: dict[str, Any] = {
            "name": name,
            "route": route,
            "ok": ok,
            "false_hit": fh,
            "cand_exit": cand["exit_code"],
            "ref_exit": ref["exit_code"],
            "stdout_match": out_match,
            "stderr_match": err_match,
            "elapsed_s": cand["elapsed_s"],
            "ref_elapsed_s": ref["elapsed_s"],
            "rss_mib": cand["rss_mib"],
            "ref_rss_mib": ref["rss_mib"],
            "metrics": m,
        }
        if not ok:
            entry["cand_stdout"] = c_out
            entry["ref_stdout"] = r_out
            entry["cand_stderr"] = c_err
            entry["ref_stderr"] = r_err
        results.append(entry)
        return entry

    # Test matrix (isolated ir/v1/test)
    run_cmd_step("test_cold", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True)
    run_cmd_step("test_warm_noop", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True)
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    _write_text(mc_pkg / "src/math.proba", mc_proba_edit)
    run_cmd_step("test_source_and_proba_edit", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True)
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    _write_text(mc_pkg / "src/math.proba", mc_proba_orig)
    run_cmd_step("test_revert", "test", lambda p: ["test", "--json", str(p)], {IR_CACHE_ENV: "1"}, normalize_json=True)

    # Run matrix
    run_cmd_step("run_cold", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"})
    run_cmd_step("run_warm_noop", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"})
    _write_text(mc_pkg / "src/math.fab", mc_math_edit)
    run_cmd_step("run_leaf_edit", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"})
    _write_text(mc_pkg / "src/math.fab", mc_math_orig)
    run_cmd_step("run_revert", "run", lambda p: ["run", str(p)], {IR_CACHE_ENV: "1"})

    # 3. Emit AIR (standalone), LIR (standalone), KIR (package)
    air_dir = tmp / "air_route"
    air_file = air_dir / "model.fab"
    _write_text(
        air_file,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n"
        "@ faber { lane = \"air\" }\n"
        "fn scale_sum(tf32[2] x) → f32 {\n    return (x + x).sum()\n}\n",
    )
    for label, env_e in [("emit_air_cold", {IR_CACHE_ENV: "1"}), ("emit_air_warm", {IR_CACHE_ENV: "1"})]:
        c = _measure_cmd(faber_bin, ["emit", "--target", "air", str(air_file)], air_dir, home_dir, env_e, phase_cand)
        r = _measure_cmd(faber_bin, ["emit", "--target", "air", str(air_file)], air_dir, home_dir, {}, phase_ref)
        ok = c["exit_code"] == r["exit_code"] == 0 and c["stdout"] == r["stdout"]
        results.append({
            "name": label,
            "route": "emit-air",
            "ok": ok,
            "false_hit": False,
            "cand_exit": c["exit_code"],
            "ref_exit": r["exit_code"],
            "stdout_match": c["stdout"] == r["stdout"],
            "elapsed_s": c["elapsed_s"],
            "ref_elapsed_s": r["elapsed_s"],
            "rss_mib": c["rss_mib"],
            "metrics": _phase_metrics(c["phases"]),
        })

    lir_dir = tmp / "lir_route"
    lir_file = lir_dir / "main.fab"
    _write_text(lir_file, "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}\n")
    for label, env_e in [("emit_lir_cold", {IR_CACHE_ENV: "1"}), ("emit_lir_warm", {IR_CACHE_ENV: "1"})]:
        c = _measure_cmd(faber_bin, ["emit", "--target", "lir", str(lir_file)], lir_dir, home_dir, env_e, phase_cand)
        r = _measure_cmd(faber_bin, ["emit", "--target", "lir", str(lir_file)], lir_dir, home_dir, {}, phase_ref)
        # Allow exit 69 (EX_UNAVAILABLE) when `faber` is compiled without optional `--features lir`,
        # requiring exact parity with the uncached reference invocation.
        parity = c["exit_code"] == r["exit_code"] and c["stdout"] == r["stdout"] and c["stderr"] == r["stderr"]
        ok = parity and c["exit_code"] in (0, 69)
        results.append({
            "name": label,
            "route": "emit-lir",
            "ok": ok,
            "false_hit": False,
            "cand_exit": c["exit_code"],
            "ref_exit": r["exit_code"],
            "stdout_match": c["stdout"] == r["stdout"],
            "feature_disabled": c["exit_code"] == 69,
            "elapsed_s": c["elapsed_s"],
            "ref_elapsed_s": r["elapsed_s"],
            "rss_mib": c["rss_mib"],
            "metrics": _phase_metrics(c["phases"]),
        })

    if kir_fixture is not None and kir_fixture.exists():
        kir_copy = tmp / "kir_pkg"
        _copy_tree(kir_fixture, kir_copy)
        for label, env_e in [("emit_kir_cold", {IR_CACHE_ENV: "1"}), ("emit_kir_warm", {IR_CACHE_ENV: "1"})]:
            c = _measure_cmd(
                faber_bin,
                ["emit", "--target", "kir", "--kir-target", "cranelift", str(kir_copy)],
                kir_copy,
                home_dir,
                env_e,
                phase_cand,
            )
            r = _measure_cmd(
                faber_bin,
                ["emit", "--target", "kir", "--kir-target", "cranelift", str(kir_fixture)],
                kir_fixture,
                home_dir,
                {},
                phase_ref,
            )
            ok = c["exit_code"] == r["exit_code"] == 0 and c["stdout"] == r["stdout"]
            results.append({
                "name": label,
                "route": "emit-kir",
                "ok": ok,
                "false_hit": False,
                "cand_exit": c["exit_code"],
                "ref_exit": r["exit_code"],
                "stdout_match": c["stdout"] == r["stdout"],
                "store_exists": (kir_copy / CACHE_REL_ROOT).exists(),
                "elapsed_s": c["elapsed_s"],
                "ref_elapsed_s": r["elapsed_s"],
                "rss_mib": c["rss_mib"],
                "metrics": _phase_metrics(c["phases"]),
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
                ["build", "-t", "wasm", "--package", "-o", str(out_r), str(ref_pkg)],
                ref_pkg,
                home_dir,
                {},
                phase_r,
            )
            cw = _sha256_file(_find_first_wasm(out_c))
            rw = _sha256_file(_find_first_wasm(out_r))
            after_shas = _snapshot_fab_sources(cand_pkg)
            bytes_preserved = before_shas == after_shas
            exit_match = c["exit_code"] == r["exit_code"]
            wasm_match = cw == rw
            nc = _norm_text(c["stderr"], [(cand_pkg, "<ROOT>"), (out_c, "<OUT>")])
            nr = _norm_text(r["stderr"], [(ref_pkg, "<ROOT>"), (out_r, "<OUT>")])
            diag_match = nc == nr
            m = _phase_metrics(c["phases"])
            fh = m["exact_hits"] > 0 and (not exit_match or not wasm_match or not diag_match)
            if fh:
                false_hits += 1
            results.append({
                "name": f"{case_name}_{sub}",
                "ok": exit_match and wasm_match and diag_match and bytes_preserved and not fh,
                "false_hit": fh,
                "cand_exit": c["exit_code"],
                "ref_exit": r["exit_code"],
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
        ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(ref_out), str(pkg)],
        pkg,
        home_dir,
        {},
        tmp / "conc_ref_phase.json",
    )
    ref_sha = _sha256_file(_find_first_wasm(ref_out))
    assert ref_res["exit_code"] == 0 and ref_sha is not None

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
    lingering_pins = _count_files(store / "pins", ".json") + _count_files(store / "check" / "pins", ".json")
    # Verify head & every generation manifest parse cleanly
    bad_manifests = 0
    for manifest in list((store / "generations").glob("*.json")) + list((store / "check" / "generations").glob("*.json")):
        try:
            json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            bad_manifests += 1
    head_ok = True
    for hp in (store / "head.json", store / "check" / "head.json"):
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
            {IR_CACHE_ENV: "1"},
            phase_f,
        )
        if res["exit_code"] != 0:
            return {"ok": False, "error": f"iter {i} failed: {res['stderr']}"}
        bd = _store_breakdown(store)
        bd["iter"] = i
        bd["elapsed_s"] = res["elapsed_s"]
        snapshots.append(bd)

    # Also populate check/ and test/ subtrees before calling clean --ir-cache
    _measure_cmd(faber_bin, ["check", "--library-home", str(vendor), str(pkg)], pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_f)
    _measure_cmd(faber_bin, ["test", "--library-home", str(vendor), str(pkg)], pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_f)

    # Restore original leaf so we check source preservation across clean
    _write_text(leaf_path, leaf_orig)
    before_clean = _store_breakdown(store)
    before_clean_sources = _snapshot_fab_sources(pkg)

    clean_res = _measure_cmd(faber_bin, ["clean", "--ir-cache", str(pkg)], pkg, home_dir, {}, phase_f)
    after_clean = _store_breakdown(store)
    after_clean_sources = _snapshot_fab_sources(pkg)

    return {
        "ok": clean_res["exit_code"] == 0 and before_clean_sources == after_clean_sources and sources_before == after_clean_sources,
        "iterations": iterations,
        "snapshots": snapshots,
        "before_clean": before_clean,
        "after_clean": after_clean,
        "clean_exit": clean_res["exit_code"],
        "clean_stdout": clean_res["stdout"].strip(),
        "sources_untouched": before_clean_sources == after_clean_sources == sources_before,
        "leftover_subtrees": {
            k: after_clean[k]
            for k in ("blobs", "generations", "outputs", "wasm_fragments", "check", "test", "head_json")
            if after_clean[k] > 0
        },
    }


def _run_section_fault_injection(
    faber_bin: pathlib.Path,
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
            (store / "head.json").write_text("{not-valid-json", encoding="utf-8")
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
            frags = sorted((store / "wasm-fragments").rglob("*.fwlf"))
            if not frags:
                results.append({"name": fault, "ok": False, "error": "no .fwlf files found"})
                continue
            frags[0].write_bytes(b"CORRUPT-FWLF-DATA")
            # Force plugin re-execution (bypass L1 outputs) by corrupting outputs index too
            # OR editing leaf.fab so L3 fragment for an unchanged module is actually loaded.
            leaf = next(p for p in sorted(pkg.rglob("*.fab")) if "target" not in p.parts and p.name == "leaf.fab")
            orig = leaf.read_text(encoding="utf-8")
            _write_text(leaf, orig + "\n# trigger L3\n")
            # Recompute expected clean sha for the edited state
            clean_out = tmp / f"fault_{fault}_clean_out"
            clean_out.mkdir(parents=True)
            _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(clean_out), str(pkg)],
                pkg,
                home_dir,
                {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"},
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
            _write_text(leaf, leaf.read_text(encoding="utf-8") + "\n# ro edit\n")
            clean_out = tmp / f"fault_{fault}_clean_out"
            clean_out.mkdir(parents=True)
            _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(clean_out), str(pkg)],
                pkg,
                home_dir,
                {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"},
                phase_f,
            )
            expected_sha = _sha256_file(_find_first_wasm(clean_out)) or ""
            before_sources = _snapshot_fab_sources(pkg)

        try:
            out_d = tmp / f"fault_{fault}_out"
            out_d.mkdir(parents=True)
            res = _measure_cmd(
                faber_bin,
                ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out_d), str(pkg)],
                pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_f,
            )
            got_sha = _sha256_file(_find_first_wasm(out_d))
            after_sources = _snapshot_fab_sources(pkg)
            m = _phase_metrics(res["phases"])
            wasm_match = got_sha == expected_sha
            fh = m["exact_hits"] > 0 and (res["exit_code"] != 0 or not wasm_match)
            if fh:
                false_hits += 1
            results.append({
                "name": fault,
                "ok": res["exit_code"] == 0 and wasm_match and before_sources == after_sources and not fh,
                "false_hit": fh,
                "exit_code": res["exit_code"],
                "wasm_match": wasm_match,
                "sources_untouched": before_sources == after_sources,
                "elapsed_s": res["elapsed_s"],
                "rss_mib": res["rss_mib"],
                "metrics": m,
            })
        finally:
            if chmod_target is not None:
                base_dir, mode = chmod_target
                os.chmod(base_dir, mode)
                for p in base_dir.rglob("*"):
                    if p.is_dir():
                        os.chmod(p, 0o755)

    return results, false_hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=pathlib.Path, required=True)
    parser.add_argument("--plugin", type=pathlib.Path, required=True)
    parser.add_argument("--kir-fixture", type=pathlib.Path, default=None)
    parser.add_argument("--gc-iterations", type=int, default=20)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    faber_bin = args.faber.resolve()
    plugin_bin = args.plugin.resolve()
    kir_fixture = args.kir_fixture.resolve() if args.kir_fixture is not None else None

    with tempfile.TemporaryDirectory(prefix="faber-n4-gate-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        home_dir = tmp / "home"
        d5._setup_plugin_home(home_dir, plugin_bin)

        routes, fh_routes = _run_section_opt_in_and_routes(faber_bin, plugin_bin, tmp, home_dir, kir_fixture)
        signed, fh_signed = _run_section_signed_inputs(faber_bin, tmp, home_dir)
        concurrency = _run_section_concurrency(faber_bin, tmp, home_dir)
        sustained = _run_section_sustained_edits_and_clean(faber_bin, tmp, home_dir, args.gc_iterations)
        faults, fh_faults = _run_section_fault_injection(faber_bin, tmp, home_dir)

    total_false_hits = fh_routes + fh_signed + fh_faults
    report = {
        "routes": routes,
        "signed_inputs": signed,
        "concurrency": concurrency,
        "sustained_gc_and_clean": sustained,
        "fault_injection": faults,
        "summary": {
            "routes_passed": sum(1 for r in routes if r["ok"]),
            "routes_total": len(routes),
            "signed_passed": sum(1 for r in signed if r["ok"]),
            "signed_total": len(signed),
            "concurrency_ok": concurrency["ok"],
            "sustained_gc_and_clean_ok": sustained["ok"],
            "faults_passed": sum(1 for r in faults if r["ok"]),
            "faults_total": len(faults),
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
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
