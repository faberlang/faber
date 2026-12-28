#!/usr/bin/env python3
"""Cross-reader golden-vector verification for the pure-Faber BFAB v1 reader.

Builds `emitters/wasm/src/bfab.fab` with `emitters/wasm/tests/bfab_driver.fab`
into a temporary native CLIF executable and verifies all 63 H2 golden vectors
(7 valid + 56 invalid) plus binary-search section lookup and `ITEM_INDEX` seek
against `docs/design/bfab-v1-vectors/manifest.json`.

Usage:
  FABER=./target/debug/faber-full python3 -B -m unittest -v emitters/wasm/tests/bfab_v1_faber_test.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
REPO_ROOT = WASM_DIR.parent.parent
VECTORS_DIR = REPO_ROOT / "docs" / "design" / "bfab-v1-vectors"
MANIFEST_PATH = VECTORS_DIR / "manifest.json"

sys.path.insert(0, str(HERE))
import bfab_v1_vectors_test as ref  # noqa: E402


def _resolve_faber() -> str:
    env = os.environ.get("FABER")
    if env:
        return env
    local_debug = REPO_ROOT / "target" / "debug" / "faber-full"
    if local_debug.exists():
        return str(local_debug)
    return shutil.which("faber") or "faber"


def _check_nested_unary(node: dict, depth: int, leaf: dict) -> tuple[bool, str]:
    cur = node
    for d in range(depth):
        items = cur.get("items")
        if cur.get("kind") != "list" or not isinstance(items, list) or len(items) != 1:
            return False, f"depth {d}: expected unary list, got {cur!r}"
        cur = items[0]
    if cur != leaf:
        return False, f"leaf mismatch: {cur!r} != {leaf!r}"
    return True, ""


def _build_driver(build_root: pathlib.Path) -> pathlib.Path:
    src_dir = build_root / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (build_root / "faber.toml").write_text(
        "[package]\n"
        'name = "bfab-driver"\n'
        'version = "0.1.0"\n'
        'edition = "balbus"\n\n'
        "[paths]\n"
        'source = "src"\n'
        'entry = "bfab_driver.fab"\n\n'
        "[build]\n"
        'kind = "bin"\n'
        'target = "clif"\n\n'
        "[locale]\n"
        'locale = "en"\n',
        encoding="utf-8",
    )
    shutil.copy2(WASM_DIR / "src" / "bfab.fab", src_dir / "bfab.fab")
    shutil.copy2(WASM_DIR / "src" / "hir_parse.fab", src_dir / "hir_parse.fab")
    shutil.copy2(HERE / "bfab_driver.fab", src_dir / "bfab_driver.fab")

    out_dir = build_root / "out"
    faber = _resolve_faber()
    proc = subprocess.run(
        [faber, "build", "--target", "clif", str(build_root), "-o", str(out_dir)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to build bfab_driver (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    binary = out_dir / "bfab-driver"
    if not binary.exists():
        raise RuntimeError(f"built binary missing at {binary}")
    return binary


def _collect_depth1_depth2_json(root: dict) -> list[dict]:
    out: list[dict] = []
    if root.get("kind") != "list":
        return out
    for child in root["items"]:
        out.append(child)
        if child.get("kind") == "list":
            for grand in child["items"]:
                out.append(grand)
    return out


class BfabFaberReaderTests(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _driver: pathlib.Path
    _manifest: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="faber-bfab-h4-")
        cls._driver = _build_driver(pathlib.Path(cls._tmpdir.name))
        cls._manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _run_json(self, *args: str) -> dict:
        proc = subprocess.run(
            [str(self._driver), *args],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"driver failed for {args}: rc={proc.returncode} stderr={proc.stderr!r} stdout={proc.stdout!r}",
        )
        return json.loads(proc.stdout)

    def test_valid_golden_vectors_exact_parity(self) -> None:
        valid_vectors = [v for v in self._manifest["vectors"] if v["expect"] == "valid"]
        self.assertEqual(len(valid_vectors), 7)
        for vec in valid_vectors:
            with self.subTest(vector=vec["name"]):
                got = self._run_json("dump", str(VECTORS_DIR / vec["file"]))
                self.assertTrue(got["ok"], got)
                self.assertEqual(got["format_version"], self._manifest["format_version"])
                self.assertEqual(len(got["sections"]), len(vec["sections"]))
                for gs, es in zip(got["sections"], vec["sections"]):
                    for key in (
                        "name",
                        "tier_schema_version",
                        "encoding_flags",
                        "string_table",
                        "item_index",
                    ):
                        self.assertEqual(gs[key], es[key], f"{vec['name']}:{es['name']}:{key}")
                    if "root_shape" in es:
                        rs = es["root_shape"]
                        ok, msg = _check_nested_unary(gs["root"], rs["depth"], rs["leaf"])
                        self.assertTrue(ok, msg)
                    else:
                        self.assertEqual(gs["root"], es["root"])

    def test_invalid_golden_vectors_exact_error_kinds(self) -> None:
        invalid_vectors = [v for v in self._manifest["vectors"] if v["expect"] != "valid"]
        self.assertEqual(len(invalid_vectors), 56)
        for vec in invalid_vectors:
            with self.subTest(vector=vec["name"]):
                path = str(VECTORS_DIR / vec["file"])
                if vec.get("scope") == "signing":
                    guard = self._run_json("guard", path)
                    self.assertFalse(guard["ok"], guard)
                    self.assertEqual(guard["error_kind"], vec["error_kind"])
                    cont = self._run_json("validate", path)
                    self.assertFalse(cont["ok"], cont)
                    self.assertEqual(cont["error_kind"], vec["container_error_kind"])
                else:
                    got = self._run_json("validate", path)
                    self.assertFalse(got["ok"], got)
                    self.assertEqual(got["error_kind"], vec["error_kind"])

    def test_binary_search_and_item_index_seek(self) -> None:
        vec = next(
            v for v in self._manifest["vectors"] if v["name"] == "valid-multisection-index"
        )
        path = str(VECTORS_DIR / vec["file"])
        missing = self._run_json("seek", path, "mir", "0")
        self.assertTrue(missing["ok"])
        self.assertFalse(missing["found"])

        for sec in vec["sections"]:
            if (sec["encoding_flags"] & 1) == 0:
                oob = self._run_json("seek", path, sec["name"], "0")
                self.assertFalse(oob["ok"])
                self.assertEqual(oob["error_kind"], "invalid_item_index")
                continue
            expected_items = _collect_depth1_depth2_json(sec["root"])
            self.assertEqual(len(expected_items), len(sec["item_index"]))
            for idx, exp_node in enumerate(expected_items):
                with self.subTest(section=sec["name"], item=idx):
                    got = self._run_json("seek", path, sec["name"], str(idx))
                    self.assertTrue(got["ok"], got)
                    self.assertTrue(got["found"], got)
                    self.assertEqual(got["item_count"], len(sec["item_index"]))
                    self.assertEqual(got["node"], exp_node)

            oob = self._run_json("seek", path, sec["name"], str(len(expected_items)))
            self.assertFalse(oob["ok"])
            self.assertEqual(oob["error_kind"], "invalid_item_index")

    def test_signed_guard_accepts_non_bfab_input(self) -> None:
        path = pathlib.Path(self._tmpdir.name) / "plain.fab"
        path.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain { }\n', encoding="utf-8")
        got = self._run_json("guard", str(path))
        self.assertTrue(got["ok"], got)

    def test_indexed_access_roundtrip_on_synthetic_hir(self) -> None:
        root = ref.v_list(
            [
                ref.v_sym("artifact"),
                ref.v_list([ref.v_sym("header"), ref.v_uint(169), ref.v_uint(42)]),
                ref.v_list(
                    [
                        ref.v_sym("modules"),
                        ref.v_list([ref.v_sym("module"), ref.v_str("m0")]),
                        ref.v_list([ref.v_sym("module"), ref.v_str("m1")]),
                    ]
                ),
            ]
        )
        res = ref.encode_container([("hir", 169, root, True)])
        blob = res[0] if isinstance(res, tuple) else res
        path = pathlib.Path(self._tmpdir.name) / "synthetic.bfab"
        path.write_bytes(blob)

        idx_res = self._run_json("bench-indexed", str(path), "hir", "1")
        self.assertEqual(idx_res["mode"], "indexed")
        self.assertEqual(idx_res["children"], 3)
        self.assertEqual(idx_res["tags"], 4)  # 3 children of (modules ...) + 1 header match

        seek_res = self._run_json("bench-seek", str(path), "hir", "1")
        self.assertEqual(seek_res["mode"], "seek")
        self.assertEqual(seek_res["hits"], idx_res["item_index"])


if __name__ == "__main__":
    unittest.main()
