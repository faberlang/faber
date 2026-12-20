#!/usr/bin/env python3
"""End-to-end verification for IR cache L3 per-module Wasm fragment caching (#608).

Verifies:
1. Default builds without FABER_IR_CACHE=1 perform zero fragment cache I/O.
2. Cold L3 build populates `<package>/target/faber/ir/v1/wasm-fragments/<emitter_sha256>/<digest>.fwlf`
   and emits `.wasm` byte-identical to clean build.
3. Leaf body edit (changing computation AND string literal length) skips HIR-to-Wasm body
   lowering for all unchanged modules and produces byte-identical `.wasm` + exact Node output.
4. Mid body edit (changing computation AND string literal length in a middle module) skips
   body lowering for all unchanged modules before AND after it via string-offset relocation,
   producing byte-identical `.wasm` + exact Node output.
5. Root body edit (`main.fab`) skips body lowering for all unchanged dependency modules and
   produces byte-identical `.wasm` + exact Node output.
6. Revert edit hits L3 for all modules (`lowered_funcs == 0`, `skipped_funcs == total_funcs`)
   and matches baseline `.wasm` byte-for-byte.
7. Fail-closed corruption checks: flipped payload byte, flipped trailer byte, truncated file,
   trailing garbage byte, bad format version, bad HIR schema version all trigger
   `corrupt_fallbacks >= 1` and fall back cleanly to byte-identical `.wasm`.
8. Cross-module constant value change and added helper function (shifting `wasm_fn_idx`) both
   invalidate `sym_ctx_digest` cleanly with zero false hits.
9. Missing/empty `module_digest` in `package.json` fails closed (never reads/writes fragments).
10. `FABER_IR_CACHE_BYPASS=1` bypasses L3 fragment caching completely.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
RUNTIME_DIR = WASM_DIR / "runtime"
LANE_ROOT = WASM_DIR.parent.parent

FABER = os.environ.get("FABER", str(LANE_ROOT / "target" / "debug" / "faber"))
PLUGIN = os.environ.get("FABER_EMIT_WASM_BIN", "faber-emit-wasm")
NODE = os.environ.get("NODE", "node")

FRAG_MAGIC = b"FWLF"
FRAG_TRAILER_BYTES = 16


def run_node_wasm(wasm_path: pathlib.Path) -> str:
    host_mjs = RUNTIME_DIR / "host.mjs"
    script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_mjs.as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const {{ exports }} = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
(exports.incipit ?? exports.main)();
process.stdout.write(lines.join("\\n") + (lines.length ? "\\n" : ""));
"""
    r = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if r.returncode != 0:
        raise RuntimeError(f"node failed on {wasm_path}:\n{r.stderr}\n{r.stdout}")
    return r.stdout


def fnv_trailer_16(payload: bytes) -> bytes:
    mask = 0xFFFFFFFF
    h0 = 2166136261
    h1 = 2654435761
    h2 = 3266489917
    h3 = 374761393
    for byte in payload:
        h0 = ((h0 ^ byte) * 16777619) & mask
        h1 = ((h1 + byte) * 2246822519) & mask
        h1 = (h1 ^ (h1 >> 13)) & mask
        h2 = ((h2 ^ (byte + 17)) * 668265263) & mask
        h2 = (h2 ^ (h2 >> 11)) & mask
        h3 = ((h3 + (byte ^ 0x5A)) * 1274126177) & mask
        h3 = (h3 ^ (h3 >> 15)) & mask

    def finish(x: int) -> int:
        x = ((x ^ (x >> 16)) * 2246822507) & mask
        x = ((x ^ (x >> 13)) * 3266489909) & mask
        return (x ^ (x >> 16)) & mask

    return struct.pack("<IIII", finish(h0), finish(h1), finish(h2), finish(h3))


def write_m8_package(
    pkg_dir: pathlib.Path,
    *,
    leaf_val: int = 7,
    leaf_tag: str = "leaf",
    mid_val: int = 3,
    mid_tag: str = "mid",
    root_val: int = 1,
    root_tag: str = "root",
    m5_const: int = 10,
    m5_extra_fn: bool = False,
) -> None:
    src = pkg_dir / "src"
    src.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "faber.toml").write_text(
        '[package]\nname = "m8l3"\nversion = "0.1.0"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n',
        encoding="utf-8",
    )
    (src / "m7.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        f"@ public\nfn compute_7(int x) → int {{\n    return x + {leaf_val}\n}}\n\n"
        f'@ public\nfn label_7() → string {{\n    return "{leaf_tag}"\n}}\n',
        encoding="utf-8",
    )
    (src / "m6.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m7" let m7\n\n'
        "@ public\nfn compute_6(int x) → int {\n    return m7.compute_7(x) + 6\n}\n\n"
        '@ public\nfn label_6() → string {\n    return "m6:" + m7.label_7()\n}\n',
        encoding="utf-8",
    )
    extra_fn = (
        "\n@ public\nfn bonus_5(int x) → int {\n    return x * 2\n}\n" if m5_extra_fn else ""
    )
    bonus_call = " + bonus_5(1)" if m5_extra_fn else ""
    (src / "m5.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m6" let m6\n\n'
        f"@ public\nconst int BASE_5 = {m5_const}\n"
        f"{extra_fn}\n"
        f"@ public\nfn compute_5(int x) → int {{\n    return m6.compute_6(x) + BASE_5{bonus_call}\n}}\n\n"
        '@ public\nfn label_5() → string {\n    return "m5:" + m6.label_6()\n}\n',
        encoding="utf-8",
    )
    (src / "m4.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m5" let m5\n\n'
        "@ public\nfn compute_4(int x) → int {\n    return m5.compute_5(x) + m5.BASE_5\n}\n\n"
        '@ public\nfn label_4() → string {\n    return "m4:" + m5.label_5()\n}\n',
        encoding="utf-8",
    )
    (src / "m3.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m4" let m4\n\n'
        f"@ public\nfn compute_3(int x) → int {{\n    return m4.compute_4(x) + {mid_val}\n}}\n\n"
        f'@ public\nfn label_3() → string {{\n    return "{mid_tag}:" + m4.label_4()\n}}\n',
        encoding="utf-8",
    )
    (src / "m2.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m3" let m3\n\n'
        "@ public\nfn compute_2(int x) → int {\n    return m3.compute_3(x) + 2\n}\n\n"
        '@ public\nfn label_2() → string {\n    return "m2:" + m3.label_3()\n}\n',
        encoding="utf-8",
    )
    (src / "m1.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "./m2" let m2\n\n'
        "@ public\nfn compute_1(int x) → int {\n    return m2.compute_2(x) + 1\n}\n\n"
        '@ public\nfn label_1() → string {\n    return "m1:" + m2.label_2()\n}\n',
        encoding="utf-8",
    )
    (src / "main.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        'import from "norma:console"\n'
        'import from "./m1" let m1\n\n'
        f"fn root_calc(int x) → int {{\n    return m1.compute_1(x) + {root_val}\n}}\n\n"
        f'fn root_tag() → string {{\n    return "{root_tag}:" + m1.label_1()\n}}\n\n'
        "main {\n"
        '    console.write_line("val=§ tag=§"(root_calc(10), root_tag()))\n'
        "}\n",
        encoding="utf-8",
    )


def make_isolated_home(home_dir: pathlib.Path, plugin_bin: pathlib.Path) -> pathlib.Path:
    emitters = home_dir / ".faber" / "emitters"
    emitters.mkdir(parents=True, exist_ok=True)
    link = emitters / "faber-emit-wasm"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(plugin_bin)
    return home_dir


def build_env(home_dir: pathlib.Path, *, ir_cache: bool, bypass: bool = False, stats_file: pathlib.Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["PATH"] = str(home_dir / ".faber" / "emitters") + os.pathsep + env.get("PATH", "")
    env.pop("FABER_IR_CACHE", None)
    env.pop("FABER_IR_CACHE_BYPASS", None)
    env.pop("FABER_WASM_FRAGMENT_CACHE_DIR", None)
    env.pop("FABER_WASM_FRAGMENT_STAGE_DIR", None)
    env.pop("FABER_WASM_FRAGMENT_MAX_STAGE_BYTES", None)
    env.pop("FABER_WASM_FRAGMENT_STATS_FILE", None)
    if ir_cache:
        env["FABER_IR_CACHE"] = "1"
    if bypass:
        env["FABER_IR_CACHE_BYPASS"] = "1"
    if stats_file is not None:
        env["FABER_WASM_FRAGMENT_STATS_FILE"] = str(stats_file)
    return env


def faber_build_wasm(pkg_dir: pathlib.Path, out_wasm: pathlib.Path, env: dict[str, str]) -> bytes:
    out_dir = out_wasm.parent / (out_wasm.stem + "_out")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [FABER, "build", "--target", "wasm", "--out-dir", str(out_dir), str(pkg_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"faber build --target wasm failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}")
    wasms = list(out_dir.glob("*.wasm"))
    assert len(wasms) == 1, f"expected 1 .wasm in {out_dir}, got {wasms}"
    data = wasms[0].read_bytes()
    out_wasm.write_bytes(data)
    return data


def faber_emit_wasm(pkg_dir: pathlib.Path, env: dict[str, str]) -> bytes:
    r = subprocess.run(
        [FABER, "emit", "--target", "wasm", "--package", str(pkg_dir)],
        capture_output=True,
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"faber emit --target wasm --package failed (rc={r.returncode}):\n{r.stderr.decode('utf-8', 'replace')}")
    return r.stdout


def read_stats(path: pathlib.Path) -> dict:
    assert path.exists(), f"expected stats file at {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def find_frag_dir(pkg_dir: pathlib.Path) -> pathlib.Path:
    root = pkg_dir / "target" / "faber" / "ir" / "v2" / "wasm-fragments"
    assert root.is_dir(), f"missing wasm-fragments root: {root}"
    subs = [p for p in root.iterdir() if p.is_dir()]
    assert len(subs) == 1, f"expected 1 emitter-scoped frag dir, got {subs}"
    return subs[0]


def stage_package_dir_with_digests(pkg_dir: pathlib.Path, stage_dir: pathlib.Path, plugin_bin: pathlib.Path) -> pathlib.Path:
    """Create a real package.json + module-*.fab directory with module_digest entries via a tiny wrapper."""
    wrapper_dir = stage_dir / "wrapper_bin"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    captured = stage_dir / "captured_pkg"
    wrapper = wrapper_dir / "faber-emit-wasm"
    wrapper.write_text(
        "#!/usr/bin/env python3\n"
        "import os, shutil, subprocess, sys\n"
        f"REAL = {json.dumps(str(plugin_bin))}\n"
        f"CAP = {json.dumps(str(captured))}\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == 'emit' and os.path.isdir(sys.argv[2]):\n"
        "    if os.path.exists(CAP): shutil.rmtree(CAP)\n"
        "    shutil.copytree(sys.argv[2], CAP)\n"
        "sys.exit(subprocess.call([REAL, *sys.argv[1:]]))\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    wrapper_home = make_isolated_home(stage_dir / "wrapper_home", wrapper)
    env = build_env(wrapper_home, ir_cache=True)
    faber_build_wasm(pkg_dir, stage_dir / "stage.wasm", env)
    assert (captured / "package.json").is_file(), f"wrapper did not capture package dir: {captured}"
    return captured


def assert_no_leaked_stage_dirs(pkg_dir: pathlib.Path) -> None:
    tmp_dir = pkg_dir / "target" / "faber" / "ir" / "v2" / "tmp"
    if not tmp_dir.is_dir():
        return
    leaked = [p for p in tmp_dir.iterdir() if p.name.startswith("wasm-frag-stage-")]
    assert not leaked, f"leaked wasm fragment staging dir(s): {leaked}"


def run_plugin_direct(
    plugin_bin: pathlib.Path,
    staged_pkg: pathlib.Path,
    frag_dir: pathlib.Path,
    stats_file: pathlib.Path,
    *,
    stage_dir: pathlib.Path | None = None,
) -> tuple[bytes, dict]:
    if stats_file.exists():
        stats_file.unlink()
    env = os.environ.copy()
    env["FABER_WASM_FRAGMENT_CACHE_DIR"] = str(frag_dir)
    env.pop("FABER_WASM_FRAGMENT_STAGE_DIR", None)
    env.pop("FABER_WASM_FRAGMENT_MAX_STAGE_BYTES", None)
    if stage_dir is not None:
        env["FABER_WASM_FRAGMENT_STAGE_DIR"] = str(stage_dir)
    env["FABER_WASM_FRAGMENT_STATS_FILE"] = str(stats_file)
    r = subprocess.run([str(plugin_bin), "emit", str(staged_pkg)], capture_output=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"direct plugin emit failed (rc={r.returncode}):\n{r.stderr.decode('utf-8', 'replace')}")
    return r.stdout, read_stats(stats_file)


def main() -> None:
    plugin_bin = pathlib.Path(shutil.which(PLUGIN) or PLUGIN).resolve()
    assert plugin_bin.is_file(), f"plugin binary not found: {PLUGIN}"
    assert pathlib.Path(FABER).is_file(), f"faber binary not found: {FABER}"

    with tempfile.TemporaryDirectory(prefix="faber-wasm-l3-verify-") as tmp:
        root = pathlib.Path(tmp)
        home_dir = make_isolated_home(root / "home", plugin_bin)
        pkg_dir = root / "app"
        clean_dir = root / "clean_app"
        write_m8_package(pkg_dir)
        write_m8_package(clean_dir)

        # 1. Default build WITHOUT FABER_IR_CACHE=1: zero fragment cache I/O
        base_clean_wasm = root / "base_clean.wasm"
        base_clean_bytes = faber_build_wasm(clean_dir, base_clean_wasm, build_env(home_dir, ir_cache=False))
        assert not (clean_dir / "target" / "faber" / "ir" / "v2" / "wasm-fragments").exists(), (
            "default build without FABER_IR_CACHE=1 must not create wasm-fragments/"
        )
        base_out = run_node_wasm(base_clean_wasm)
        assert base_out == "val=50 tag=root:m1:m2:mid:m4:m5:m6:leaf\n", base_out
        print(f"[PASS] 1. default build untouched (no wasm-fragments/, {len(base_clean_bytes)}B)")

        # 2. Cold L3 build WITH FABER_IR_CACHE=1
        stats = root / "stats.json"
        cold_wasm = root / "cold.wasm"
        cold_bytes = faber_build_wasm(pkg_dir, cold_wasm, build_env(home_dir, ir_cache=True, stats_file=stats))
        cold_stats = read_stats(stats)
        frag_dir = find_frag_dir(pkg_dir)
        frag_files = sorted(frag_dir.glob("*.fwlf"))
        assert len(frag_files) == 8, f"expected 8 .fwlf fragments, got {len(frag_files)}: {frag_files}"
        assert cold_stats["hits"] == 0, cold_stats
        assert cold_stats["misses"] == 8, cold_stats
        assert cold_stats["stored_modules"] == 8, cold_stats
        assert cold_stats["skipped_funcs"] == 0, cold_stats
        assert cold_stats["lowered_funcs"] == 16, cold_stats
        assert cold_bytes == base_clean_bytes, "cold L3 build must be byte-identical to clean build"
        assert_no_leaked_stage_dirs(pkg_dir)
        print(f"[PASS] 2. cold L3 build populated 8 .fwlf fragments (byte-identical, stats={cold_stats})")

        # 3. Leaf body edit (computation + longer string literal)
        write_m8_package(pkg_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer")
        write_m8_package(clean_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer")
        leaf_clean_wasm = root / "leaf_clean.wasm"
        leaf_clean_bytes = faber_build_wasm(clean_dir, leaf_clean_wasm, build_env(home_dir, ir_cache=False))
        stats.unlink()
        leaf_warm_wasm = root / "leaf_warm.wasm"
        leaf_warm_bytes = faber_build_wasm(pkg_dir, leaf_warm_wasm, build_env(home_dir, ir_cache=True, stats_file=stats))
        leaf_stats = read_stats(stats)
        assert leaf_stats["hits"] == 7, leaf_stats
        assert leaf_stats["misses"] == 1, leaf_stats
        assert leaf_stats["skipped_funcs"] == 14, leaf_stats
        assert leaf_stats["lowered_funcs"] == 2, leaf_stats
        assert leaf_stats["corrupt_fallbacks"] == 0, leaf_stats
        assert leaf_warm_bytes == leaf_clean_bytes, "leaf warm L3 build must be byte-identical to clean build"
        assert_no_leaked_stage_dirs(pkg_dir)
        assert run_node_wasm(leaf_warm_wasm) == run_node_wasm(leaf_clean_wasm) == "val=60 tag=root:m1:m2:mid:m4:m5:m6:leaf-edited-much-longer\n"
        print(f"[PASS] 3. leaf body edit: 7/8 modules hit (14/16 funcs skipped, byte-identical)")

        # 4. Mid body edit (m3 string literal length shifts m4..m7 offsets!)
        write_m8_package(pkg_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer", mid_val=13, mid_tag="mid-shifted-longer")
        write_m8_package(clean_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer", mid_val=13, mid_tag="mid-shifted-longer")
        mid_clean_wasm = root / "mid_clean.wasm"
        mid_clean_bytes = faber_build_wasm(clean_dir, mid_clean_wasm, build_env(home_dir, ir_cache=False))
        stats.unlink()
        mid_warm_wasm = root / "mid_warm.wasm"
        mid_warm_bytes = faber_build_wasm(pkg_dir, mid_warm_wasm, build_env(home_dir, ir_cache=True, stats_file=stats))
        mid_stats = read_stats(stats)
        assert mid_stats["hits"] == 7, mid_stats
        assert mid_stats["misses"] == 1, mid_stats
        assert mid_stats["skipped_funcs"] == 14, mid_stats
        assert mid_stats["lowered_funcs"] == 2, mid_stats
        assert mid_warm_bytes == mid_clean_bytes, "mid warm L3 build must be byte-identical to clean build"
        assert run_node_wasm(mid_warm_wasm) == run_node_wasm(mid_clean_wasm) == "val=70 tag=root:m1:m2:mid-shifted-longer:m4:m5:m6:leaf-edited-much-longer\n"
        print(f"[PASS] 4. mid body edit (str relocation): 7/8 modules hit (14/16 funcs skipped, byte-identical)")

        # 5. Root body edit (main.fab string literal length shifts ALL dependencies!)
        write_m8_package(pkg_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer", mid_val=13, mid_tag="mid-shifted-longer", root_val=11, root_tag="root-longer-header")
        write_m8_package(clean_dir, leaf_val=17, leaf_tag="leaf-edited-much-longer", mid_val=13, mid_tag="mid-shifted-longer", root_val=11, root_tag="root-longer-header")
        root_clean_wasm = root / "root_clean.wasm"
        root_clean_bytes = faber_build_wasm(clean_dir, root_clean_wasm, build_env(home_dir, ir_cache=False))
        stats.unlink()
        root_warm_wasm = root / "root_warm.wasm"
        root_warm_bytes = faber_build_wasm(pkg_dir, root_warm_wasm, build_env(home_dir, ir_cache=True, stats_file=stats))
        root_stats = read_stats(stats)
        assert root_stats["hits"] == 7, root_stats
        assert root_stats["misses"] == 1, root_stats
        assert root_stats["skipped_funcs"] == 14, root_stats
        assert root_stats["lowered_funcs"] == 2, root_stats
        assert root_warm_bytes == root_clean_bytes, "root warm L3 build must be byte-identical to clean build"
        assert run_node_wasm(root_warm_wasm) == run_node_wasm(root_clean_wasm) == "val=80 tag=root-longer-header:m1:m2:mid-shifted-longer:m4:m5:m6:leaf-edited-much-longer\n"
        print(f"[PASS] 5. root body edit: 7/8 modules hit (14/16 funcs skipped, byte-identical)")

        # 6. Revert edit -> direct L3 replay hits 8/8 modules (0 funcs lowered!)
        write_m8_package(pkg_dir)
        staged_base = stage_package_dir_with_digests(pkg_dir, root / "stage_base", plugin_bin)
        rev_bytes, rev_stats = run_plugin_direct(plugin_bin, staged_base, frag_dir, stats)
        assert rev_stats["hits"] == 8, rev_stats
        assert rev_stats["misses"] == 0, rev_stats
        assert rev_stats["skipped_funcs"] == 16, rev_stats
        assert rev_stats["lowered_funcs"] == 0, rev_stats
        assert rev_bytes == base_clean_bytes, "revert build must be byte-identical to baseline"
        print(f"[PASS] 6. revert edit: 8/8 modules hit (16/16 funcs skipped, byte-identical)")

        # 7. Fail-closed corruption / truncation / trailing garbage / bad schema
        target_frag = sorted(frag_dir.glob("*.fwlf"))[0]
        orig_frag_bytes = target_frag.read_bytes()

        cases = [
            ("payload_bitflip", orig_frag_bytes[:20] + bytes([orig_frag_bytes[20] ^ 0xFF]) + orig_frag_bytes[21:]),
            ("trailer_bitflip", orig_frag_bytes[:-1] + bytes([orig_frag_bytes[-1] ^ 0x01])),
            ("truncated", orig_frag_bytes[: len(orig_frag_bytes) // 2]),
            ("trailing_garbage", orig_frag_bytes + b"\xAB"),
            (
                "bad_format_version",
                (b"FWLF" + struct.pack("<II", 99, 169) + orig_frag_bytes[12:-FRAG_TRAILER_BYTES])
                + fnv_trailer_16(b"FWLF" + struct.pack("<II", 99, 169) + orig_frag_bytes[12:-FRAG_TRAILER_BYTES]),
            ),
            (
                "bad_hir_schema",
                (b"FWLF" + struct.pack("<II", 1, 999) + orig_frag_bytes[12:-FRAG_TRAILER_BYTES])
                + fnv_trailer_16(b"FWLF" + struct.pack("<II", 1, 999) + orig_frag_bytes[12:-FRAG_TRAILER_BYTES]),
            ),
        ]
        for label, bad_bytes in cases:
            # Test on a fresh copy so the previous test's repair doesn't mask it
            case_dir = root / f"corrupt_{label}"
            shutil.copytree(frag_dir, case_dir)
            (case_dir / target_frag.name).write_bytes(bad_bytes)
            out_bytes, cstats = run_plugin_direct(plugin_bin, staged_base, case_dir, stats)
            assert (case_dir / target_frag.name).read_bytes() == bad_bytes, (
                f"{label}: child must never mutate read-only cache_dir"
            )
            assert cstats["corrupt_fallbacks"] == 1, (label, cstats)
            assert cstats["hits"] == 7, (label, cstats)
            assert cstats["misses"] == 1, (label, cstats)
            assert cstats["stored_modules"] == 0, (label, cstats)
            assert cstats["lowered_funcs"] == 2, (label, cstats)
            assert out_bytes == base_clean_bytes, f"{label}: output mismatch"
        print(f"[PASS] 7. fail-closed corruption suite (6/6 cases fell back cleanly, 0 false hits)")

        # 8. Cross-module const change AND added helper function shift sym_ctx_digest (0 false hits)
        write_m8_package(pkg_dir, m5_const=20)
        write_m8_package(clean_dir, m5_const=20)
        c20_clean = faber_build_wasm(clean_dir, root / "c20_clean.wasm", build_env(home_dir, ir_cache=False))
        stats.unlink()
        c20_warm_path = root / "c20_warm.wasm"
        c20_warm = faber_build_wasm(pkg_dir, c20_warm_path, build_env(home_dir, ir_cache=True, stats_file=stats))
        c20_stats = read_stats(stats)
        assert c20_stats["hits"] == 0, c20_stats
        assert c20_stats["misses"] == 8, c20_stats
        assert c20_stats["corrupt_fallbacks"] == 0, c20_stats
        assert c20_warm == c20_clean, "const edit must invalidate sym_ctx_digest cleanly"
        assert run_node_wasm(c20_warm_path) == "val=70 tag=root:m1:m2:mid:m4:m5:m6:leaf\n"

        write_m8_package(pkg_dir, m5_const=20, m5_extra_fn=True)
        write_m8_package(clean_dir, m5_const=20, m5_extra_fn=True)
        ef_clean = faber_build_wasm(clean_dir, root / "ef_clean.wasm", build_env(home_dir, ir_cache=False))
        stats.unlink()
        ef_warm_path = root / "ef_warm.wasm"
        ef_warm = faber_build_wasm(pkg_dir, ef_warm_path, build_env(home_dir, ir_cache=True, stats_file=stats))
        ef_stats = read_stats(stats)
        assert ef_stats["hits"] == 0, ef_stats
        assert ef_stats["corrupt_fallbacks"] == 0, ef_stats
        assert ef_warm == ef_clean, "added helper fn must invalidate sym_ctx_digest cleanly"
        assert run_node_wasm(ef_warm_path) == "val=72 tag=root:m1:m2:mid:m4:m5:m6:leaf\n"
        print("[PASS] 8. cross-module const & fn-index shift invalidate sym_ctx_digest cleanly (0 false hits)")

        # 9. Absent module_digest fails closed (never read/written)
        no_digest_pkg = root / "no_digest_pkg"
        shutil.copytree(staged_base, no_digest_pkg)
        meta = json.loads((no_digest_pkg / "package.json").read_text(encoding="utf-8"))
        for row in meta["modules"]:
            if row["source"].endswith("m7.fab"):
                del row["module_digest"]
        (no_digest_pkg / "package.json").write_text(json.dumps(meta), encoding="utf-8")
        nd_frag_dir = root / "nd_frags"
        nd_stage_dir = root / "nd_stage"
        nd_bytes, nd_stats = run_plugin_direct(
            plugin_bin,
            no_digest_pkg,
            nd_frag_dir,
            stats,
            stage_dir=nd_stage_dir,
        )
        assert nd_bytes == base_clean_bytes
        assert not nd_frag_dir.exists(), "read-only cache_dir must not be created by child"
        assert nd_stats["stored_modules"] == 7, nd_stats
        assert len(list(nd_stage_dir.glob("*.fwlf"))) == 7
        print("[PASS] 9. absent module_digest fails closed (7 staged, unkeyed module skipped, cache_dir untouched)")

        # 10. FABER_IR_CACHE_BYPASS=1 bypasses L3 cleanly
        if stats.exists():
            stats.unlink()
        bypass_pkg = root / "bypass_app"
        write_m8_package(bypass_pkg)
        bypass_bytes = faber_build_wasm(
            bypass_pkg,
            root / "bypass.wasm",
            build_env(home_dir, ir_cache=True, bypass=True, stats_file=stats),
        )
        assert bypass_bytes == base_clean_bytes
        assert not stats.exists(), "FABER_IR_CACHE_BYPASS=1 must bypass L3 fragment cache"
        assert not (bypass_pkg / "target" / "faber" / "ir" / "v2" / "wasm-fragments").exists()
        print("[PASS] 10. FABER_IR_CACHE_BYPASS=1 bypasses L3 cleanly")

    print("ALL IR CACHE L3 WASM FRAGMENT VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
