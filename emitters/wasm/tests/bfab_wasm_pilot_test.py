#!/usr/bin/env python3
"""End-to-end verification for opt-in BFAB v1 HIR negotiation on the Wasm pilot (#354).

Builds `emitters/wasm` into a temporary directory (never touching `~/.faber/`),
drives a matched `faber` + `faber-emit-wasm` pair across:
  - the 4-way host x plugin capability matrix (default vs FABER_EXPERIMENTAL_BFAB=1;
    old plugin / future-only plugin / BFAB v1 plugin),
  - full vs reduced provider carriage (`package_omit_local_providers`),
  - exact `.wasm` SHA-256 byte parity between compact text and BFAB v1 (plus Node
    execution when `node` is available),
  - malformed negotiated binary rejections (bad magic, corrupted checksums,
    truncated input, unsupported BFAB version, TOC & inner HIR schema mismatch,
    unknown `hir_encoding`) verifying structured `wasm_package_error` refusals
    with zero fallback to text parsing,
  - single-file emit invariance.

Usage:
  FABER=./target/debug/faber-full python3 -B -m unittest -v emitters/wasm/tests/bfab_wasm_pilot_test.py
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
REPO_ROOT = WASM_DIR.parent.parent
RUNTIME_DIR = WASM_DIR / "runtime"

sys.path.insert(0, str(HERE))
import bfab_v1_vectors_test as ref  # noqa: E402


def _expected_hir_schema() -> int:
    envelope = (REPO_ROOT / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


def _resolve_faber() -> str:
    env = os.environ.get("FABER")
    if env:
        return env
    local_debug = REPO_ROOT / "target" / "debug" / "faber-full"
    if local_debug.exists():
        return str(local_debug)
    return shutil.which("faber") or "faber"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_shim_plugin(
    shim_dir: pathlib.Path,
    real_plugin: pathlib.Path,
    *,
    strip_bfab: bool = False,
    bfab_versions: list[int] | None = None,
    omit_local: bool | None = None,
    compact_hir: bool | None = None,
    capture_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    shim_path = shim_dir / "faber-emit-wasm"
    script = f"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys

real = {str(real_plugin)!r}
strip_bfab = {strip_bfab!r}
bfab_versions = {bfab_versions!r}
omit_local = {omit_local!r}
compact_hir = {compact_hir!r}
capture_dir = {str(capture_dir) if capture_dir else None!r}

if sys.argv[1:] == ["capabilities"]:
    r = subprocess.run([real, "capabilities"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(r.returncode)
    caps = json.loads(r.stdout)
    if strip_bfab:
        caps.pop("package_bfab_versions", None)
    if bfab_versions is not None:
        caps["package_bfab_versions"] = bfab_versions
    if omit_local is not None:
        caps["package_omit_local_providers"] = omit_local
    if compact_hir is not None:
        caps["package_compact_hir"] = compact_hir
    sys.stdout.write(json.dumps(caps) + "\\n")
    sys.exit(0)

if len(sys.argv) >= 3 and os.path.isdir(sys.argv[2]) and capture_dir is not None:
    if os.path.exists(capture_dir):
        shutil.rmtree(capture_dir)
    shutil.copytree(sys.argv[2], capture_dir)

r = subprocess.run([real, *sys.argv[1:]], stdin=sys.stdin.buffer, capture_output=True)
sys.stdout.buffer.write(r.stdout)
sys.stderr.buffer.write(r.stderr)
sys.exit(r.returncode)
"""
    shim_path.write_text(script, encoding="utf-8")
    shim_path.chmod(shim_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim_path


def _create_multi_module_package(pkg_dir: pathlib.Path) -> pathlib.Path:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "faber.toml").write_text(
        "[package]\n"
        'name = "bfab-pilot"\n'
        'version = "0.1.0"\n'
        'edition = "balbus"\n\n'
        "[paths]\n"
        'source = "."\n'
        'entry = "main.fab"\n\n'
        "[locale]\n"
        'locale = "en"\n',
        encoding="utf-8",
    )
    (pkg_dir / "shared.fab").write_text(
        "+++\n"
        'locale = "en"\n'
        "+++\n\n"
        "@ public\n"
        "class Point {\n"
        "    let int x\n"
        "    let int y\n"
        "}\n\n"
        "@ public\n"
        "fn score(Point p) → int {\n"
        "    return p.x * 3 + p.y * 7\n"
        "}\n",
        encoding="utf-8",
    )
    (pkg_dir / "left.fab").write_text(
        "+++\n"
        'locale = "en"\n'
        "+++\n\n"
        'import from "./shared" shared\n\n'
        "@ public\n"
        "fn compute_left(int n) → int {\n"
        "    let shared.Point p ← shared.Point { x ← n, y ← n + 2 }\n"
        "    return shared.score(p) + 11\n"
        "}\n",
        encoding="utf-8",
    )
    (pkg_dir / "right.fab").write_text(
        "+++\n"
        'locale = "en"\n'
        "+++\n\n"
        'import from "./shared" shared\n\n'
        "@ public\n"
        "fn compute_right(int n) → string {\n"
        "    let shared.Point p ← shared.Point { x ← n + 1, y ← n * 2 }\n"
        '    return "val=§ line\\n\\t\\"ok\\""(shared.score(p))\n'
        "}\n",
        encoding="utf-8",
    )
    (pkg_dir / "main.fab").write_text(
        "+++\n"
        'locale = "en"\n'
        "+++\n\n"
        'import from "norma:console"\n'
        'import from "./left" left\n'
        'import from "./right" right\n\n'
        "main {\n"
        "    let int a ← left.compute_left(5)\n"
        "    let string b ← right.compute_right(4)\n"
        "    let list<int> xs ← [a, a + 1, a + 2]\n"
        "    mut int total ← 0\n"
        "    for from xs let x {\n"
        "        total ← total + x\n"
        "    }\n"
        '    console.out ⇇ "sum=§ §\\n"(total, b)\n'
        "}\n",
        encoding="utf-8",
    )
    return pkg_dir


class BfabWasmPilotTests(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _faber: str
    _plugin: pathlib.Path
    _pkg_dir: pathlib.Path
    _base_bfab_capture: pathlib.Path
    _base_text_capture: pathlib.Path
    _base_wasm: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="faber-bfab-h5-")
        root = pathlib.Path(cls._tmpdir.name)
        cls._faber = _resolve_faber()

        plugin_out = root / "plugin"
        build = subprocess.run(
            [cls._faber, "build", "--target", "clif", str(WASM_DIR), "-o", str(plugin_out)],
            capture_output=True,
            text=True,
        )
        if build.returncode != 0:
            raise RuntimeError(
                f"failed to build faber-emit-wasm (rc={build.returncode}):\n"
                f"stdout:\n{build.stdout}\nstderr:\n{build.stderr}"
            )
        cls._plugin = plugin_out / "faber-emit-wasm"
        if not cls._plugin.exists():
            raise RuntimeError(f"built plugin missing at {cls._plugin}")

        cls._pkg_dir = _create_multi_module_package(root / "pkg")
        cls._base_text_capture = root / "capture_text_reduced"
        cls._base_bfab_capture = root / "capture_bfab_reduced"
        cls._base_wasm = cls._emit_via_shim(
            root / "shim_base_text",
            cls._pkg_dir,
            experimental_bfab=False,
            omit_local=True,
            compact_hir=True,
            capture_dir=cls._base_text_capture,
        )
        bfab_wasm = cls._emit_via_shim(
            root / "shim_base_bfab",
            cls._pkg_dir,
            experimental_bfab=True,
            omit_local=True,
            compact_hir=True,
            capture_dir=cls._base_bfab_capture,
        )
        if bfab_wasm != cls._base_wasm:
            raise RuntimeError(
                f"base wasm mismatch: compact={_sha256(cls._base_wasm)} bfab={_sha256(bfab_wasm)}"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    @classmethod
    def _emit_via_shim(
        cls,
        shim_dir: pathlib.Path,
        input_path: pathlib.Path,
        *,
        experimental_bfab: bool,
        strip_bfab: bool = False,
        bfab_versions: list[int] | None = None,
        omit_local: bool | None = None,
        compact_hir: bool | None = None,
        capture_dir: pathlib.Path | None = None,
        package: bool = True,
    ) -> bytes:
        shim_dir.mkdir(parents=True, exist_ok=True)
        _make_shim_plugin(
            shim_dir,
            cls._plugin,
            strip_bfab=strip_bfab,
            bfab_versions=bfab_versions,
            omit_local=omit_local,
            compact_hir=compact_hir,
            capture_dir=capture_dir,
        )
        env = os.environ.copy()
        env["HOME"] = str(shim_dir)
        env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
        if experimental_bfab:
            env["FABER_EXPERIMENTAL_BFAB"] = "1"
        else:
            env.pop("FABER_EXPERIMENTAL_BFAB", None)
        args = [cls._faber, "emit", "--target", "wasm"]
        if package:
            args.append("--package")
        args.append(str(input_path))
        proc = subprocess.run(args, env=env, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"faber emit failed (rc={proc.returncode}):\n"
                f"stderr:\n{proc.stderr.decode('utf-8', errors='replace')}"
            )
        return proc.stdout

    def _run_plugin_expect_refusal(self, pkg_dir: pathlib.Path) -> dict:
        proc = subprocess.run(
            [str(self._plugin), "emit", str(pkg_dir)],
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 65, proc.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(proc.stdout, b"")
        line = proc.stderr.decode("utf-8").strip().splitlines()[-1]
        refusal = json.loads(line)
        self.assertEqual(refusal["kind"], "refusal")
        self.assertEqual(refusal["category"], "unsupported")
        self.assertEqual(refusal["issue"], "wasm_package_error")
        self.assertEqual(refusal["target"], "wasm")
        return refusal

    def test_capabilities_advertise_bfab_v1(self) -> None:
        proc = subprocess.run(
            [str(self._plugin), "capabilities"],
            capture_output=True,
            text=True,
            check=True,
        )
        caps = json.loads(proc.stdout)
        self.assertEqual(caps["target"], "wasm")
        self.assertTrue(caps["package_omit_local_providers"])
        self.assertTrue(caps["package_compact_hir"])
        self.assertEqual(caps["package_bfab_versions"], [1])
        self.assertEqual(caps["input_tiers"], ["hir"])
        self.assertEqual(caps["schema_versions"]["hir"], _expected_hir_schema())

    def test_four_way_matrix_carriage_independence_and_wasm_parity(self) -> None:
        root = pathlib.Path(self._tmpdir.name)
        expected_sha = _sha256(self._base_wasm)
        cases = [
            ("default_host_old_plugin", False, True, None, True, False),
            ("default_host_new_plugin", False, False, None, True, False),
            ("optin_host_old_plugin", True, True, None, True, False),
            ("optin_host_future_plugin", True, False, [2, 99], True, False),
            ("optin_host_bfab_full", True, False, [2, 1], False, True),
            ("optin_host_bfab_reduced", True, False, [1], True, True),
            ("default_host_compact_full", False, False, None, False, False),
        ]
        for label, exp_bfab, strip, vers, omit, expect_bfab in cases:
            with self.subTest(case=label):
                cap_dir = root / f"cap_{label}"
                wasm = self._emit_via_shim(
                    root / f"shim_{label}",
                    self._pkg_dir,
                    experimental_bfab=exp_bfab,
                    strip_bfab=strip,
                    bfab_versions=vers,
                    omit_local=omit,
                    compact_hir=True,
                    capture_dir=cap_dir,
                )
                self.assertEqual(_sha256(wasm), expected_sha, f"{label}: wasm bytes differ")
                meta = json.loads((cap_dir / "package.json").read_text(encoding="utf-8"))
                if expect_bfab:
                    self.assertEqual(meta["hir_encoding"], "bfab")
                    self.assertEqual(meta["hir_bfab_version"], 1)
                    for mod in meta["modules"]:
                        self.assertTrue(mod["document"].endswith(".bfab"))
                        self.assertNotIn("/", mod["document"])
                        raw = (cap_dir / mod["document"]).read_bytes()
                        self.assertTrue(raw.startswith(b"BFAB"))
                else:
                    self.assertNotIn("hir_encoding", meta)
                    self.assertNotIn("hir_bfab_version", meta)
                    for mod in meta["modules"]:
                        self.assertTrue(mod["document"].endswith(".fab"))
                        raw = (cap_dir / mod["document"]).read_bytes()
                        self.assertFalse(raw.startswith(b"BFAB"))

        # Verify byte-identical execution via Node when available.
        node = shutil.which("node")
        if node is not None:
            wasm_path = root / "parity.wasm"
            wasm_path.write_bytes(self._base_wasm)
            host = RUNTIME_DIR / "host.mjs"
            proc = subprocess.run([node, str(host), str(wasm_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, 'sum=228 val=71 line\n\t"ok"\n')

    def test_malformed_negotiated_binary_refuses_without_text_fallback(self) -> None:
        root = pathlib.Path(self._tmpdir.name)

        def clone_pkg(name: str, source: pathlib.Path | None = None) -> tuple[pathlib.Path, dict]:
            dst = root / name
            shutil.copytree(source or self._base_bfab_capture, dst)
            meta = json.loads((dst / "package.json").read_text(encoding="utf-8"))
            return dst, meta

        # 1. Text .fab payload disguised under hir_encoding="bfab" must fail (no text fallback).
        dst, meta = clone_pkg("bad_text_as_bfab")
        text_meta = json.loads((self._base_text_capture / "package.json").read_text(encoding="utf-8"))
        text_doc = (self._base_text_capture / text_meta["modules"][0]["document"]).read_bytes()
        (dst / meta["modules"][0]["document"]).write_bytes(text_doc)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("bad_magic", refusal["message"])

        # 2. Text payload with .bfab extension even without hir_encoding must fail (no text fallback).
        dst, meta = clone_pkg("bad_ext_text")
        meta.pop("hir_encoding", None)
        meta.pop("hir_bfab_version", None)
        (dst / "package.json").write_text(json.dumps(meta), encoding="utf-8")
        (dst / meta["modules"][0]["document"]).write_bytes(text_doc)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("bad_magic", refusal["message"])

        # 3. Corrupted header_toc_sha256 checksum.
        dst, meta = clone_pkg("bad_header_checksum")
        doc_path = dst / meta["modules"][0]["document"]
        raw = bytearray(doc_path.read_bytes())
        raw[30] ^= 0xFF
        doc_path.write_bytes(raw)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("checksum_mismatch", refusal["message"])

        # 4. Corrupted section payload checksum.
        dst, meta = clone_pkg("bad_payload_checksum")
        doc_path = dst / meta["modules"][0]["document"]
        raw = bytearray(doc_path.read_bytes())
        raw[-1] ^= 0x01
        doc_path.write_bytes(raw)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("checksum_mismatch", refusal["message"])

        # 5. Truncated BFAB file.
        dst, meta = clone_pkg("bad_truncated")
        doc_path = dst / meta["modules"][0]["document"]
        doc_path.write_bytes(doc_path.read_bytes()[:20])
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("truncated_input", refusal["message"])

        # 6. Unsupported hir_bfab_version in package.json.
        dst, meta = clone_pkg("bad_pkg_version")
        meta["hir_bfab_version"] = 2
        (dst / "package.json").write_text(json.dumps(meta), encoding="utf-8")
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("unsupported BFAB version", refusal["message"])

        # 7. Unknown hir_encoding in package.json.
        dst, meta = clone_pkg("bad_pkg_encoding")
        meta["hir_encoding"] = "cbor"
        (dst / "package.json").write_text(json.dumps(meta), encoding="utf-8")
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("unsupported hir_encoding", refusal["message"])

        # 8. Unsupported container format_version = 2.
        dst, meta = clone_pkg("bad_container_version")
        doc_path = dst / meta["modules"][0]["document"]
        raw = bytearray(doc_path.read_bytes())
        raw[4] = 2
        doc_path.write_bytes(raw)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("unsupported_format_version", refusal["message"])

        # 9. Schema mismatch in BFAB TOC tier_schema_version = 167.
        dst, meta = clone_pkg("bad_toc_schema")
        doc_path = dst / meta["modules"][0]["document"]
        bad_root = ref.v_list(
            [ref.v_sym("artifact"), ref.v_list([ref.v_sym("header"), ref.v_uint(167), ref.v_uint(0)])]
        )
        encoded = ref.encode_container([("hir", 167, bad_root, False)])
        blob = encoded[0] if isinstance(encoded, tuple) else encoded
        doc_path.write_bytes(blob)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("unsupported HIR schema version: 167", refusal["message"])

        # 10. Inner HIR schema mismatch (TOC=169, inner header=167).
        dst, meta = clone_pkg("bad_inner_schema")
        doc_path = dst / meta["modules"][0]["document"]
        encoded = ref.encode_container([("hir", 169, bad_root, False)])
        blob = encoded[0] if isinstance(encoded, tuple) else encoded
        doc_path.write_bytes(blob)
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("unsupported HIR schema version: 167", refusal["message"])

        # 11. Non-canonical ULEB128 inside a skipped (span ...) fast-path tuple
        # (F4 80 00 20 must fail with non_canonical_varint, not consume 0x20).
        def encode_raw_hir(strings: list[str], stream: bytes, item_index: list[int] | None = None) -> bytes:
            offsets = [0]
            str_data = bytearray()
            for s in strings:
                str_data.extend(s.encode("utf-8"))
                offsets.append(len(str_data))
            flags = 1 if item_index is not None else 0
            idx_list = item_index or []
            idx_bytes = b"".join(struct.pack("<I", x) for x in idx_list)
            sec_hdr = struct.pack("<IIII", len(strings), len(str_data), len(stream), len(idx_list))
            off_bytes = b"".join(struct.pack("<I", x) for x in offsets)
            payload = sec_hdr + off_bytes + bytes(str_data) + stream + idx_bytes
            payload_sha = hashlib.sha256(payload).digest()
            sec_off = 56 + 72
            toc = struct.pack("<B15sIIQQ", 3, b"hir".ljust(15, b"\x00"), 169, flags, sec_off, len(payload)) + payload_sha
            hdr = struct.pack("<4sHHIIQ", b"BFAB", 1, 0, 1, 0, sec_off + len(payload))
            return hdr + hashlib.sha256(hdr + toc).digest() + toc + payload

        dst, meta = clone_pkg("bad_noncanon_uleb_in_span")
        doc_path = dst / meta["modules"][0]["document"]
        # (artifact (header 169) (span (non-canon uint 0: F4 80 00) 0))
        stream = bytes([0x03, 0x70, 0x02, 0x71, 0x30, 0xA9, 0x03, 0x72, 0xF4, 0x80, 0x00, 0x20])
        doc_path.write_bytes(encode_raw_hir(["artifact", "header", "span"], stream))
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("non_canonical_varint", refusal["message"])

        # 12. Invalid opcode inside a skipped (span ...) tuple.
        dst, meta = clone_pkg("bad_opcode_in_span")
        doc_path = dst / meta["modules"][0]["document"]
        stream = bytes([0x03, 0x70, 0x02, 0x71, 0x30, 0xA9, 0x03, 0x72, 0xFF, 0x20])
        doc_path.write_bytes(encode_raw_hir(["artifact", "header", "span"], stream))
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("invalid_opcode", refusal["message"])

        # 13. Invalid item_index offset inside a skipped (span ...) tuple at depth 2.
        dst, meta = clone_pkg("bad_item_index_in_span")
        doc_path = dst / meta["modules"][0]["document"]
        stream = bytes([0x02, 0x70, 0x03, 0x71, 0x20, 0x30, 0xA9])
        doc_path.write_bytes(encode_raw_hir(["artifact", "span"], stream, [1, 2, 3, 4, 6]))
        refusal = self._run_plugin_expect_refusal(dst)
        self.assertIn("invalid_item_index", refusal["message"])

    def test_single_file_emit_remains_text_and_unchanged(self) -> None:
        root = pathlib.Path(self._tmpdir.name)
        single = root / "single.fab"
        single.write_text(
            "+++\n"
            'locale = "en"\n'
            "+++\n\n"
            'import from "norma:console"\n'
            "main {\n"
            '    console.out ⇇ "single-ok\\n"\n'
            "}\n",
            encoding="utf-8",
        )
        default_wasm = self._emit_via_shim(
            root / "shim_single_default",
            single,
            experimental_bfab=False,
            package=False,
        )
        optin_wasm = self._emit_via_shim(
            root / "shim_single_optin",
            single,
            experimental_bfab=True,
            package=False,
        )
        self.assertEqual(default_wasm, optin_wasm)


if __name__ == "__main__":
    unittest.main()
