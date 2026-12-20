#!/usr/bin/env python3
"""Combined differential invalidation & allowlist verifier (G5, #349 / #297).

Composes a multi-step mutation sequence inside a **single preserved package directory**
(preserving `target/faber/ir/v1` across every step) plus a dedicated G3 device-demand
package, and compares **every step** against an independent forced-clean reference copy
with zero cache state:

  - Core exact hit, F2 leaf body edit, F6 mid-helper edit, F6 root edit
  - Edit + revert back to baseline
  - G1-class construct probe (`comptime` read) + live warm exact hit
  - G2-class construct probe (generic fn) + live warm exact hit
  - G4-class construct probe (warning-bearing revision) + live warm exact hit with replayed warning
  - G3-class device-demand package (cold populate + warm exact hit + caller edit + corrupt-blob fail-closed)
  - Changed command modes: `emit`, `check` (isolated `ir/v1/check` subtree), `--deny-warnings`,
    `FABER_IR_CACHE_BYPASS=1`, `build -t clif`
  - Invalid intermediate revisions (syntax error, type error) followed by repair
  - Provider deletion (`leaf.fab` removed) followed by repair and warm recovery

All executions use isolated temporary `HOME` directories so `~/.faber/` is never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import stat
import struct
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
import oracle_clean_vs_reuse as oracle  # noqa: E402
import verify_noop_milestone_d5 as d5  # noqa: E402

CACHE_REL_ROOT = d5.CACHE_REL_ROOT
PHASE_COUNTS_ENV = d5.PHASE_COUNTS_ENV
IR_CACHE_ENV = d5.IR_CACHE_ENV
IR_CACHE_BYPASS_ENV = d5.IR_CACHE_BYPASS_ENV


def _sha256_file(path: pathlib.Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_v2_blob_bytes(path: pathlib.Path) -> bytes:
    """Decode a v2 `FBRB` v1 blob envelope (raw or single-frame Zstd) into canonical bytes."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:4] != b"FBRB":
        raise RuntimeError(f"invalid v2 blob envelope header in {path}")
    version, codec, flags, uncomp_len, stored_len = struct.unpack_from("<HBBQQ", raw, 4)
    if version != 1 or flags != 0:
        raise RuntimeError(f"unsupported v2 blob envelope version={version} flags={flags} in {path}")
    if len(raw) != 24 + stored_len:
        raise RuntimeError(f"v2 blob envelope length mismatch in {path}: {len(raw)} != {24 + stored_len}")
    payload = raw[24:]
    if codec == 0:
        if len(payload) != uncomp_len:
            raise RuntimeError(f"raw v2 blob length mismatch in {path}: {len(payload)} != {uncomp_len}")
        return payload
    if codec == 1:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is not None:
            proc = subprocess.run([zstd_bin, "-d", "-c"], input=payload, capture_output=True, check=True)
            decoded = proc.stdout
        else:
            try:
                from compression import zstd as std_zstd  # type: ignore[import-not-found]
                decoded = std_zstd.decompress(payload)
            except ImportError:
                import zstandard  # type: ignore[import-not-found]
                decoded = zstandard.ZstdDecompressor().decompress(payload, max_output_size=uncomp_len)
        if len(decoded) != uncomp_len:
            raise RuntimeError(f"zstd v2 blob length mismatch in {path}: {len(decoded)} != {uncomp_len}")
        return decoded
    raise RuntimeError(f"unknown v2 blob codec={codec} in {path}")


def _write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _copy_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _run_faber(
    faber_bin: pathlib.Path,
    args: list[str],
    cwd: pathlib.Path,
    home: pathlib.Path,
    env_extra: dict[str, str],
    phase_out: pathlib.Path,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["HOME"] = str(home)
    env[PHASE_COUNTS_ENV] = str(phase_out)
    env.pop(IR_CACHE_ENV, None)
    env.pop(IR_CACHE_BYPASS_ENV, None)
    env.update(env_extra)
    if phase_out.exists():
        phase_out.unlink()

    t0 = time.monotonic()
    proc = subprocess.run(
        [str(faber_bin), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_s = time.monotonic() - t0
    phases: dict[str, Any] = {}
    if phase_out.is_file():
        try:
            phases = json.loads(phase_out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            phases = {}
    return {
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "elapsed_s": round(elapsed_s, 4),
        "phases": phases,
    }


def _phase_metrics(phases: dict[str, Any]) -> dict[str, Any]:
    preflight = phases.get("preflight", {})
    prepare = phases.get("prepare", {})
    ir_cache = phases.get("ir_cache", {})
    decodes = phases.get("decodes", {})
    transport = phases.get("transport", {})
    return {
        "analyzed": int(preflight.get("modules_analyzed", 0))
        + int(prepare.get("modules_analyzed", 0)),
        "skipped": int(preflight.get("modules_skipped_frontend", 0)),
        "reloaded": int(preflight.get("modules_reloaded_lazy", 0)),
        "reload_fallbacks": int(preflight.get("lazy_reload_fallbacks", 0)),
        "encoded": int(prepare.get("hir_snapshots_encoded", 0)),
        "decodes": int(decodes.get("hir_document_decodes", 0)),
        "reused": int(ir_cache.get("transport_modules_reused", 0)),
        "exact_hits": int(ir_cache.get("exact_hits", 0)),
        "generations_published": int(ir_cache.get("generations_published", 0)),
        "blobs_written": int(ir_cache.get("blobs_written", 0)),
        "blobs_deduped": int(ir_cache.get("blobs_deduped", 0)),
        "last_miss_reason": ir_cache.get("last_miss_reason"),
    }


def _snapshot_output_tree(out_dir: pathlib.Path) -> dict[str, tuple[str, int]]:
    """Capture relative path -> (sha256, POSIX permission mode) for all files under `out_dir`."""
    snapshot: dict[str, tuple[str, int]] = {}
    if not out_dir.exists():
        return snapshot
    for root, dirs, files in os.walk(out_dir):
        dirs.sort()
        for name in sorted(files):
            fp = pathlib.Path(root) / name
            rel = fp.relative_to(out_dir).as_posix()
            mode = stat.S_IMODE(os.lstat(fp).st_mode)
            if fp.is_symlink():
                snapshot[rel] = (f"symlink:{os.readlink(fp)}", mode)
            else:
                snapshot[rel] = (hashlib.sha256(fp.read_bytes()).hexdigest(), mode)
    return snapshot


def _ref_cache_clean(ref_pkg: pathlib.Path, ref_phases: dict[str, Any]) -> bool:
    """Assert the forced `--no-ir-cache` oracle performed zero cache operations and created no store."""
    if (ref_pkg / CACHE_REL_ROOT).exists():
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


def _norm_diag_signature(stderr: str, roots: list[tuple[pathlib.Path, str]]) -> str:
    text = stderr
    for root, label in roots:
        for form in {str(root), str(root.resolve())}:
            text = text.replace(form, label)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def _git_short_rev() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _make_g5_fixture(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a clean 8-module package (`m8-x2-b16`) matching J4/D5 conventions."""
    vendor_dir, pkg_dir, _stats = base.build_diamond_fixture(
        root=root,
        profile=base._parse_profiles("2:2:16")[0],
    )
    return vendor_dir, pkg_dir


def run_sequence(faber_bin: pathlib.Path, plugin_bin: pathlib.Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    false_hits = 0

    with tempfile.TemporaryDirectory(prefix="faber-g5-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        home_dir = tmp / "home"
        d5._setup_plugin_home(home_dir, plugin_bin)

        cand_root = tmp / "candidate"
        cand_vendor, cand_pkg = _make_g5_fixture(cand_root)
        # Preserve original file contents for exact edit+revert and repair steps.
        orig_sources: dict[str, str] = {}
        for fp in sorted(cand_pkg.rglob("*.fab")):
            if "target" in fp.parts:
                continue
            orig_sources[fp.relative_to(cand_pkg).as_posix()] = fp.read_text(encoding="utf-8")

        def pick_file(suffix: str) -> str:
            for rel in orig_sources:
                if rel.endswith(suffix):
                    return rel
            raise RuntimeError(f"missing fixture file ending in {suffix}")

        leaf_rel = pick_file("leaf.fab")
        helper_rel = pick_file("helper.fab")
        main_rel = pick_file("main.fab")

        cand_out = tmp / "cand-out"
        ref_out = tmp / "ref-out"
        phase_cand = tmp / "phase-cand.json"
        phase_ref = tmp / "phase-ref.json"

        def sync_clean_ref() -> tuple[pathlib.Path, pathlib.Path]:
            ref_root = tmp / "reference"
            if ref_root.exists():
                shutil.rmtree(ref_root)
            _copy_tree(cand_root, ref_root)
            ref_vendor = ref_root / cand_vendor.relative_to(cand_root)
            ref_pkg = ref_root / cand_pkg.relative_to(cand_root)
            cache_dir = ref_pkg / CACHE_REL_ROOT
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            return ref_vendor, ref_pkg

        def run_step(
            name: str,
            category: str,
            args_fn: Any,
            env_cand: dict[str, str],
            expect_wasm: bool = True,
            expect_exact_hit: bool | None = None,
            expect_no_publish: bool = False,
            expect_exit: int | None = None,
        ) -> dict[str, Any]:
            nonlocal false_hits
            if cand_out.exists():
                shutil.rmtree(cand_out)
            if ref_out.exists():
                shutil.rmtree(ref_out)
            cand_out.mkdir(parents=True)
            ref_out.mkdir(parents=True)

            ref_vendor, ref_pkg = sync_clean_ref()
            cand_args = args_fn(cand_vendor, cand_pkg, cand_out)
            ref_args = [*args_fn(ref_vendor, ref_pkg, ref_out), "--no-ir-cache"]

            cand_res = _run_faber(
                faber_bin, cand_args, cand_pkg, home_dir, env_cand, phase_cand
            )
            ref_res = _run_faber(
                faber_bin, ref_args, ref_pkg, home_dir, {IR_CACHE_ENV: "1"}, phase_ref
            )

            cand_wasm = _find_first_wasm(cand_out) if expect_wasm else None
            ref_wasm = _find_first_wasm(ref_out) if expect_wasm else None
            cand_sha = _sha256_file(cand_wasm) if cand_wasm else None
            ref_sha = _sha256_file(ref_wasm) if ref_wasm else None
            cand_tree = _snapshot_output_tree(cand_out)
            ref_tree = _snapshot_output_tree(ref_out)

            norm_cand = _norm_diag_signature(
                cand_res["stderr"],
                [(cand_root, "<ROOT>"), (cand_out, "<OUT>")],
            )
            norm_ref = _norm_diag_signature(
                ref_res["stderr"],
                [(tmp / "reference", "<ROOT>"), (ref_out, "<OUT>")],
            )
            norm_cand_out = _norm_diag_signature(
                cand_res["stdout"],
                [(cand_root, "<ROOT>"), (cand_out, "<OUT>")],
            )
            norm_ref_out = _norm_diag_signature(
                ref_res["stdout"],
                [(tmp / "reference", "<ROOT>"), (ref_out, "<OUT>")],
            )

            metrics = _phase_metrics(cand_res["phases"])
            ref_metrics = _phase_metrics(ref_res["phases"])
            ref_clean = _ref_cache_clean(ref_pkg, ref_res["phases"])
            exit_match = cand_res["exit_code"] == ref_res["exit_code"]
            wasm_match = (not expect_wasm) or (cand_sha is not None and cand_sha == ref_sha)
            tree_match = (not expect_wasm) or (cand_tree == ref_tree)
            stdout_match = norm_cand_out == norm_ref_out
            diag_match = norm_cand == norm_ref
            exit_ok = expect_exit is None or cand_res["exit_code"] == expect_exit
            hit_ok = (
                expect_exact_hit is None
                or (metrics["exact_hits"] > 0) == expect_exact_hit
            )
            pub_ok = (not expect_no_publish) or (metrics["generations_published"] == 0)

            step_false_hit = (
                (metrics["exact_hits"] > 0 or metrics["skipped"] > 0 or metrics["reloaded"] > 0)
                and (not exit_match or not wasm_match or not tree_match or not stdout_match or not diag_match)
            )
            if step_false_hit:
                false_hits += 1

            ok = (
                exit_match
                and wasm_match
                and tree_match
                and stdout_match
                and diag_match
                and exit_ok
                and hit_ok
                and pub_ok
                and ref_clean
                and not step_false_hit
            )
            entry = {
                "step": name,
                "category": category,
                "ok": ok,
                "false_hit": step_false_hit,
                "cand_exit": cand_res["exit_code"],
                "ref_exit": ref_res["exit_code"],
                "ref_cache_clean": ref_clean,
                "wasm_match": wasm_match,
                "tree_match": tree_match,
                "stdout_match": stdout_match,
                "wasm_sha12": cand_sha[:12] if cand_sha else None,
                "ref_wasm_sha12": ref_sha[:12] if ref_sha else None,
                "diag_match": diag_match,
                "metrics": metrics,
                "ref_metrics": ref_metrics,
            }
            if not ok:
                entry["cand_stderr"] = norm_cand
                entry["ref_stderr"] = norm_ref
                if not stdout_match:
                    entry["cand_stdout"] = norm_cand_out
                    entry["ref_stdout"] = norm_ref_out
            results.append(entry)
            return entry

        build_wasm_args = lambda vendor, pkg, out: ["build", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out), str(pkg)]
        emit_wasm_args = lambda vendor, pkg, out: ["emit", "-t", "wasm", "--package", "--library-home", str(vendor), "-o", str(out / "out.wasm"), str(pkg)]
        check_args = lambda vendor, pkg, _out: ["check", "--library-home", str(vendor), str(pkg)]
        check_deny_warn_args = lambda vendor, pkg, _out: ["check", "--deny-warnings", "--library-home", str(vendor), str(pkg)]
        deny_warn_args = lambda vendor, pkg, out: ["build", "-t", "wasm", "--package", "--deny-warnings", "--library-home", str(vendor), "-o", str(out), str(pkg)]
        clif_args = lambda vendor, pkg, out: ["build", "-t", "clif", "--library-home", str(vendor), "-o", str(out), str(pkg)]

        # 1. Cold populate
        base_step = run_step(
            "01_cold_populate", "core", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        baseline_sha = base_step["wasm_sha12"]

        # 2. Warm exact hit
        run_step(
            "02_warm_noop", "core", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=True, expect_exit=0,
        )

        # 3. F2 leaf body edit (semantic edit changing observable wasm output)
        leaf_orig = orig_sources[leaf_rel]
        if "return 13" in leaf_orig:
            leaf_edit = leaf_orig.replace("return 13", "return 14", 1)
        elif "redde 13" in leaf_orig:
            leaf_edit = leaf_orig.replace("redde 13", "redde 14", 1)
        else:
            raise RuntimeError(f"cannot apply semantic leaf edit to {leaf_rel}")
        _write_text(cand_pkg / leaf_rel, leaf_edit)
        leaf_step = run_step(
            "03_leaf_body_edit", "f2", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        leaf_sha = leaf_step["wasm_sha12"]
        leaf_step["oracle_output_changed"] = leaf_step["ref_wasm_sha12"] != baseline_sha
        if not leaf_step["oracle_output_changed"]:
            leaf_step["ok"] = False

        # 4. F6 mid-tier helper edit (semantic edit changing observable wasm output)
        helper_orig = orig_sources[helper_rel]
        if "helper_leaf.leaf_base(0)" in helper_orig:
            helper_edit = helper_orig.replace(
                "helper_leaf.leaf_base(0)",
                "helper_leaf.leaf_base(0) + 1",
                1,
            )
        else:
            raise RuntimeError(f"cannot apply semantic mid edit to {helper_rel}")
        _write_text(cand_pkg / helper_rel, helper_edit)
        mid_step = run_step(
            "04_mid_helper_edit", "f6", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        mid_sha = mid_step["wasm_sha12"]
        mid_step["oracle_output_changed"] = mid_step["ref_wasm_sha12"] != leaf_sha
        if not mid_step["oracle_output_changed"]:
            mid_step["ok"] = False

        # 5. F6 root edit (semantic edit changing observable wasm output)
        main_orig = orig_sources[main_rel]
        if 'console.out ⇇ "§\\n"(total)' in main_orig:
            main_edit = main_orig.replace(
                'console.out ⇇ "§\\n"(total)',
                'console.out ⇇ "§\\n"(total + 5)',
                1,
            )
        else:
            raise RuntimeError(f"cannot apply semantic root edit to {main_rel}")
        _write_text(cand_pkg / main_rel, main_edit)
        root_step = run_step(
            "05_root_edit", "f6", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        root_step["oracle_output_changed"] = root_step["ref_wasm_sha12"] != mid_sha
        if not root_step["oracle_output_changed"]:
            root_step["ok"] = False

        # 6. Edit + revert back to exact baseline
        _write_text(cand_pkg / leaf_rel, leaf_orig)
        _write_text(cand_pkg / helper_rel, helper_orig)
        _write_text(cand_pkg / main_rel, main_orig)
        rev_step = run_step(
            "06_edit_and_revert", "revert", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exit=0,
        )
        rev_step["matches_baseline_sha"] = rev_step["wasm_sha12"] == baseline_sha
        if not rev_step["matches_baseline_sha"]:
            rev_step["ok"] = False

        # 7. G1 comptime construct probe — cold publish + live warm exact hit
        _write_text(
            cand_pkg / leaf_rel,
            leaf_orig + "\nconst int G5_FOLD = comptime { return 2 + 3 }\n",
        )
        run_step(
            "07_g1_comptime_probe", "g1_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        run_step(
            "07b_g1_comptime_warm_noop", "g1_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=True, expect_no_publish=True, expect_exit=0,
        )

        # 8. G2 generic probe — cold publish + live warm exact hit
        _write_text(
            cand_pkg / leaf_rel,
            leaf_orig + "\n@ public\nfn g5_tmpl<T>(T x) → T { return x }\n",
        )
        run_step(
            "08_g2_generic_default_probe", "g2_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        run_step(
            "08b_g2_generic_default_warm_noop", "g2_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=True, expect_no_publish=True, expect_exit=0,
        )

        # 9. G4 warning-bearing probe — publishes with diagnostic replay + live warm exact hit
        _write_text(
            cand_pkg / leaf_rel,
            leaf_orig + "\n@ public\nfn g5_warn() → int {\n    let int unused_local ← 42\n    return 7\n}\n",
        )
        run_step(
            "09_g4_warning_bearing_probe", "g4_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=False, expect_exit=0,
        )
        run_step(
            "09b_g4_warning_bearing_warm_noop", "g4_live", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=True, expect_no_publish=True, expect_exit=0,
        )

        # 9c–9f. G3 device-demand probe (dedicated dual-called helper package)
        g3_pkg = tmp / "g3_device_pkg"
        g3_src = g3_pkg / "src"
        _write_text(
            g3_pkg / "faber.toml",
            "[package]\nname = \"g3_verify\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"en\"\n",
        )
        _write_text(
            g3_src / "math.fab",
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn scale(f32 x) → f32 ∴ (x * x) / x\n",
        )
        g3_main_v1 = (
            "+++\nlocale = \"en\"\n+++\n\nimport from \"./math\" let math\n"
            "main {\n  let f32 x ← 2.0\n  let f32 ? ← math.scale(x)\n"
            "  do eligible {\n    let f32 ? ← math.scale(x)\n  }\n}\n"
        )
        g3_main_v2 = (
            "+++\nlocale = \"en\"\n+++\n\nimport from \"./math\" let math\n"
            "main {\n  let f32 x ← 4.0\n  let f32 ? ← math.scale(x)\n"
            "  do eligible {\n    let f32 ? ← math.scale(x)\n  }\n}\n"
        )
        _write_text(g3_src / "main.fab", g3_main_v1)

        def run_g3_step(
            name: str,
            expect_exact_hit: bool,
            expect_no_publish: bool = False,
        ) -> dict[str, Any]:
            nonlocal false_hits
            if cand_out.exists():
                shutil.rmtree(cand_out)
            if ref_out.exists():
                shutil.rmtree(ref_out)
            cand_out.mkdir(parents=True)
            ref_out.mkdir(parents=True)
            ref_g3_root = tmp / "g3_device_ref_root"
            if ref_g3_root.exists():
                shutil.rmtree(ref_g3_root)
            ref_g3 = ref_g3_root / g3_pkg.name
            _copy_tree(g3_pkg, ref_g3)
            ref_cache = ref_g3 / CACHE_REL_ROOT
            if ref_cache.exists():
                shutil.rmtree(ref_cache)
            cand_res = _run_faber(
                faber_bin,
                ["build", "-t", "wasm", "--package", "-o", str(cand_out), str(g3_pkg)],
                g3_pkg,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_cand,
            )
            ref_res = _run_faber(
                faber_bin,
                ["build", "-t", "wasm", "--package", "-o", str(ref_out), str(ref_g3), "--no-ir-cache"],
                ref_g3,
                home_dir,
                {IR_CACHE_ENV: "1"},
                phase_ref,
            )
            cand_wasm = _find_first_wasm(cand_out)
            ref_wasm = _find_first_wasm(ref_out)
            cand_sha = _sha256_file(cand_wasm) if cand_wasm else None
            ref_sha = _sha256_file(ref_wasm) if ref_wasm else None
            cand_tree = _snapshot_output_tree(cand_out)
            ref_tree = _snapshot_output_tree(ref_out)
            norm_cand = _norm_diag_signature(cand_res["stderr"], [(g3_pkg, "<ROOT>"), (cand_out, "<OUT>")])
            norm_ref = _norm_diag_signature(ref_res["stderr"], [(ref_g3, "<ROOT>"), (ref_out, "<OUT>")])
            norm_cand_out = _norm_diag_signature(cand_res["stdout"], [(g3_pkg, "<ROOT>"), (cand_out, "<OUT>")])
            norm_ref_out = _norm_diag_signature(ref_res["stdout"], [(ref_g3, "<ROOT>"), (ref_out, "<OUT>")])
            metrics = _phase_metrics(cand_res["phases"])
            ref_metrics = _phase_metrics(ref_res["phases"])
            ref_clean = _ref_cache_clean(ref_g3, ref_res["phases"])
            exit_match = cand_res["exit_code"] == ref_res["exit_code"]
            wasm_match = cand_sha is not None and cand_sha == ref_sha
            tree_match = cand_tree == ref_tree
            stdout_match = norm_cand_out == norm_ref_out
            diag_match = norm_cand == norm_ref
            hit_ok = (metrics["exact_hits"] > 0) == expect_exact_hit
            pub_ok = (not expect_no_publish) or (metrics["generations_published"] == 0)
            step_false_hit = (
                (metrics["exact_hits"] > 0 or metrics["skipped"] > 0 or metrics["reloaded"] > 0)
                and (not exit_match or not wasm_match or not tree_match or not stdout_match or not diag_match)
            )
            if step_false_hit:
                false_hits += 1
            ok = (
                exit_match
                and wasm_match
                and tree_match
                and stdout_match
                and diag_match
                and hit_ok
                and pub_ok
                and ref_clean
                and not step_false_hit
            )
            entry: dict[str, Any] = {
                "step": name,
                "category": "g3_live",
                "ok": ok,
                "false_hit": step_false_hit,
                "cand_exit": cand_res["exit_code"],
                "ref_exit": ref_res["exit_code"],
                "ref_cache_clean": ref_clean,
                "wasm_match": wasm_match,
                "tree_match": tree_match,
                "stdout_match": stdout_match,
                "wasm_sha12": cand_sha[:12] if cand_sha else None,
                "diag_match": diag_match,
                "metrics": metrics,
                "ref_metrics": ref_metrics,
            }
            if not ok:
                entry["cand_stderr"] = norm_cand
                entry["ref_stderr"] = norm_ref
            results.append(entry)
            return entry

        run_g3_step("09c_g3_device_demand_cold", expect_exact_hit=False)
        run_g3_step("09d_g3_device_demand_warm_noop", expect_exact_hit=True, expect_no_publish=True)

        # Verify device_demand_digest is persisted and fail-closed on blob corruption.
        g3_store = g3_pkg / CACHE_REL_ROOT
        g3_head = json.loads((g3_store / "heads" / "wasm-build.json").read_text(encoding="utf-8"))
        g3_gen = json.loads(
            (g3_store / "generations" / f"{g3_head['generation_id']}.json").read_text(encoding="utf-8")
        )
        adm_sha = next(
            art["payload_digest"]["sha256"]
            for art in g3_gen["artifacts"]
            if art.get("display_name") == "__faber_package_admission_record_v1__"
        )
        adm_blob = g3_store / "blobs" / adm_sha[:2] / f"{adm_sha}.blob"
        adm_doc = json.loads(_read_v2_blob_bytes(adm_blob).decode("utf-8"))
        dd_sha = adm_doc["device_demand_digest"]["sha256"]
        dd_blob = g3_store / "blobs" / dd_sha[:2] / f"{dd_sha}.blob"
        dd_blob.write_bytes(b"corrupt-device-demand")
        corrupt_step = run_g3_step("09e_g3_device_demand_corrupt_fail_closed", expect_exact_hit=False)
        if corrupt_step["metrics"]["reused"] != 0:
            corrupt_step["ok"] = False

        _write_text(g3_src / "main.fab", g3_main_v2)
        run_g3_step("09f_g3_device_demand_caller_edit", expect_exact_hit=False)
        run_g3_step("09g_g3_device_demand_post_edit_warm_noop", expect_exact_hit=True, expect_no_publish=True)

        # 10. Mode change: build --deny-warnings on warning-bearing revision
        run_step(
            "10a_mode_build_deny_warnings", "mode", deny_warn_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True,
        )

        # 10b. Mode change: check --deny-warnings on warning-bearing revision
        run_step(
            "10b_mode_check_deny_warnings", "mode", check_deny_warn_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True,
        )

        # Restore clean baseline for mode checks
        _write_text(cand_pkg / leaf_rel, leaf_orig)

        # 11. Mode change: emit --target wasm
        run_step(
            "11_mode_emit_wasm", "mode", emit_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exit=0,
        )

        # 12. Mode change: explicit bypass (FABER_IR_CACHE_BYPASS=1)
        run_step(
            "12_mode_bypass", "mode", build_wasm_args,
            {IR_CACHE_ENV: "1", IR_CACHE_BYPASS_ENV: "1"},
            expect_exact_hit=False, expect_no_publish=True, expect_exit=0,
        )

        # 13. Mode change: check (uses isolated target/faber/ir/v1/check subtree; never pollutes build/emit)
        run_step(
            "13_mode_check", "mode", check_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_exit=0,
        )

        # Restore head.json to a matching (wasm, build) generation so steps 14-17
        # exercise error/delete/repair handling rather than short-circuiting on route mismatch.
        restore_build_step = run_step(
            "13b_restore_build_head", "mode", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exit=0,
        )
        restore_build_step["matches_baseline_sha"] = restore_build_step["wasm_sha12"] == baseline_sha
        if not restore_build_step["matches_baseline_sha"]:
            restore_build_step["ok"] = False

        # 14. Invalid intermediate revision: syntax error
        _write_text(cand_pkg / leaf_rel, "@ public\nfn broken( → int { return\n")
        syntax_step = run_step(
            "14_invalid_syntax_intermediate", "invalid", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True,
        )
        if "route mismatch" in str(syntax_step["metrics"].get("last_miss_reason") or ""):
            syntax_step["ok"] = False

        # 15. Invalid intermediate revision: type error
        _write_text(cand_pkg / leaf_rel, "@ public\nfn broken() → int { return \"oops\" }\n")
        type_step = run_step(
            "15_invalid_type_intermediate", "invalid", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True,
        )
        if "route mismatch" in str(type_step["metrics"].get("last_miss_reason") or ""):
            type_step["ok"] = False

        # 16. Provider deletion
        (cand_pkg / leaf_rel).unlink()
        del_step = run_step(
            "16_provider_deleted", "delete", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True,
        )
        if "route mismatch" in str(del_step["metrics"].get("last_miss_reason") or ""):
            del_step["ok"] = False

        # 17. Repair after errors & deletion
        _write_text(cand_pkg / leaf_rel, leaf_orig)
        rep_step = run_step(
            "17_repair_after_errors", "repair", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exit=0,
        )
        rep_step["matches_baseline_sha"] = rep_step["wasm_sha12"] == baseline_sha
        if (
            not rep_step["matches_baseline_sha"]
            or "route mismatch" in str(rep_step["metrics"].get("last_miss_reason") or "")
        ):
            rep_step["ok"] = False

        # 18. Post-repair warm no-op
        run_step(
            "18_post_repair_warm_noop", "recovery", build_wasm_args, {IR_CACHE_ENV: "1"},
            expect_exact_hit=True, expect_exit=0,
        )

        # 19. Non-Wasm target (clif) ignores IR cache
        run_step(
            "19_mode_clif", "mode", clif_args, {IR_CACHE_ENV: "1"},
            expect_wasm=False, expect_exact_hit=False, expect_no_publish=True, expect_exit=0,
        )

    passed = sum(1 for r in results if r["ok"])
    return {
        "revision": _git_short_rev(),
        "total_steps": len(results),
        "passed_steps": passed,
        "false_hits": false_hits,
        "steps": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=pathlib.Path, required=True)
    parser.add_argument("--plugin", type=pathlib.Path, required=True)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    report = run_sequence(args.faber.resolve(), args.plugin.resolve())
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)

    if report["false_hits"] != 0 or report["passed_steps"] != report["total_steps"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
