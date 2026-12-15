#!/usr/bin/env python3
"""Fixture tests for check-radix-self-contained rules a-e and crate direction."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("check-radix-self-contained")

WORKSPACE = (
    '[workspace]\nmembers = [\n    "crates/radix-module",\n    "crates/radix-abi",\n'
    '    "crates/corpus-matrix",\n    "crates/faber",\n]\n'
)


def load_module():
    loader = importlib.machinery.SourceFileLoader("check_radix_self_contained", str(SCRIPT))
    spec = importlib.util.spec_from_loader("check_radix_self_contained", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def manifest(name: str, deps: str = "") -> str:
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\n\n[dependencies]\n{deps}'


def make_repo(root: Path, files: dict[str, str], executable: frozenset[str] = frozenset()) -> None:
    base = {
        "Cargo.toml": WORKSPACE,
        "crates/radix-module/Cargo.toml": manifest("radix-module"),
        "crates/radix-abi/Cargo.toml": manifest("radix-abi"),
        "crates/corpus-matrix/Cargo.toml": manifest("exempla", 'faber = { path = "../faber" }\n'),
        "crates/faber/Cargo.toml": manifest("faber"),
    }
    base.update(files)
    for rel, text in base.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if rel in executable:
            path.chmod(0o755)
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)


class SelfContainedGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gate = load_module()

    def scan(
        self,
        files: dict[str, str],
        executable: frozenset[str] = frozenset(),
        allowed: list[str] | None = None,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_repo(root, files, executable)
            return self.gate.scan_paths(root, allowed)

    def direction(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_repo(root, files)
            return self.gate.crate_direction(root)

    def assert_rule(self, hits: list[str], rule: str, path: str) -> None:
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith(f"{path}:1: {rule} "), hits)

    # check 3 ---------------------------------------------------------------

    def test_clean_tree_passes(self) -> None:
        hits = self.scan(
            {
                "crates/faber/src/lib.rs": 'fn f() { let _ = include_str!("../../../corpus/x.fab"); }\n',
                "scripta/tool.py": 'import sys\nprint("ok", sys.argv)\n',
                "notes.md": "see ../../../hosts and /Users/someone and faberlang_home\n",
            }
        )
        self.assertEqual(hits, [])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_repo(root, {})
            self.assertEqual(self.gate.crate_direction(root), [])

    def test_rule_a_climb_above_root(self) -> None:
        hits = self.scan(
            {"crates/faber/src/x.rs": 'let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../elsewhere");\n'}
        )
        self.assert_rule(hits, "a", "crates/faber/src/x.rs")

    def test_rule_a_climb_to_root_is_fine(self) -> None:
        hits = self.scan(
            {"crates/faber/src/x.rs": 'let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");\n'}
        )
        self.assertEqual(hits, [])

    def test_rule_a_script_resolves_from_its_directory(self) -> None:
        self.assert_rule(self.scan({"scripta/x.py": 'p = HERE / "../../data"\n'}), "a", "scripta/x.py")
        self.assertEqual(self.scan({"scripta/x.py": 'p = HERE / "../data"\n'}), [])

    def test_rule_a_include_str_resolves_from_the_source_file(self) -> None:
        hits = self.scan({"crates/faber/src/deep/x.rs": 'const A: &str = include_str!("../../../corpus/a.fab");\n'})
        self.assertEqual(hits, [])

    def test_rule_b_in_a_toml_manifest(self) -> None:
        files = {"crates/faber/build.toml": 'path = "../../../hosts/x"\n'}
        self.assert_rule(self.scan(files), "b", "crates/faber/build.toml")

    def test_rule_b_sibling_repository_path(self) -> None:
        hits = self.scan({"crates/faber/src/x.rs": 'let p = manifest.join("../../../hosts/crates/kernel");\n'})
        self.assert_rule(hits, "b", "crates/faber/src/x.rs")

    def test_rule_b_sibling_through_root_variable(self) -> None:
        self.assert_rule(self.scan({"scripta/x.py": 'HOSTS = ROOT / "../hosts"\n'}), "b", "scripta/x.py")
        self.assert_rule(self.scan({"scripta/x.sh": 'ls "$ROOT/../gradus/src"\n'}), "b", "scripta/x.sh")

    def test_rule_b_dotdot_faber_inside_repo_is_not_a_hit(self) -> None:
        files = {
            "crates/corpus-matrix/src/lib.rs": 'let p = manifest.join("../faber");\n',
            "crates/corpus-matrix/Cargo.toml": manifest("exempla", 'faber = { path = "../faber" }\n'),
        }
        self.assertEqual(self.scan(files), [])

    def test_rule_c_container_idioms(self) -> None:
        cases = {
            "scripta/a.py": 'HOME = faberlang_home()\n',
            "scripta/b.py": 'base = ROOT.parent / "faber"\n',
            "scripta/c.py": 'base = RADIX.parent\n',
            "scripta/d.py": 'src = GE.CONTAINER / "faber"\n',
            "scripta/e.py": 'IN = "/Users/someone/work/x"\n',
            "scripta/f.py": 'top = Path(__file__).resolve().parents[2]\n',
            "scripta/g.py": 'top = Path(__file__).resolve().parent.parent.parent\n',
        }
        for rel, text in cases.items():
            with self.subTest(rel=rel):
                self.assert_rule(self.scan({rel: text}), "c", rel)

    def test_rule_c_parents_within_root_is_fine(self) -> None:
        files = {"scripta/ok.py": "top = Path(__file__).resolve().parents[1]\ntop2 = Path(__file__).resolve().parent.parent\n"}
        self.assertEqual(self.scan(files), [])

    def test_rule_d_skip_on_missing_sibling(self) -> None:
        cases = {
            "scripta/a.py": 'print("skip: gradus sibling checkout not present")\n',
            "crates/faber/src/b.rs": 'eprintln!("skipping: examples tree missing");\n',
        }
        for rel, text in cases.items():
            with self.subTest(rel=rel):
                self.assert_rule(self.scan({rel: text}), "d", rel)
        hits = self.scan({"scripta/gate": 'echo skip hosts not found\n'}, frozenset({"scripta/gate"}))
        self.assert_rule(hits, "d", "scripta/gate")

    def test_rule_d_skip_without_sibling_word_is_fine(self) -> None:
        files = {"scripta/a.py": 'print("skip: toolchain missing")\nprint("sibling shape")\n'}
        self.assertEqual(self.scan(files), [])

    def test_rule_e_separate_dotdot_components(self) -> None:
        # Three joined ".." from scripta/ (depth 1) leave the repository; the same
        # three from acceptance/a/b/ (depth 3) land exactly on the root.
        self.assert_rule(
            self.scan({"scripta/x.py": 'TOP = os.path.normpath(os.path.join(HERE, "..", "..", ".."))\n'}),
            "e",
            "scripta/x.py",
        )
        deep = 'TOP = os.path.normpath(os.path.join(HERE, "..", "..", ".."))\n'
        self.assertEqual(self.scan({"acceptance/a/b/x.py": deep}), [])
        rust = 'let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("..");\n'
        self.assert_rule(self.scan({"crates/faber/src/x.rs": rust}), "e", "crates/faber/src/x.rs")

    def test_rule_e_root_variable_plus_dotdot(self) -> None:
        cases = {
            "scripta/a.py": 'FABERLANG_DIR = os.path.normpath(os.path.join(RADIX, ".."))\n',
            "scripta/b.py": 'up = ROOT / "../shared"\n',
        }
        for rel, text in cases.items():
            with self.subTest(rel=rel):
                self.assert_rule(self.scan({rel: text}), "e", rel)
        # An assignment target is not an operand: HERE-relative climbs to the root are fine.
        ok = 'RADIX = os.path.normpath(os.path.join(HERE, "..", ".."))\n'
        self.assertEqual(self.scan({"acceptance/a/x.py": ok}), [])

    def test_rule_e_manifest_parent_chain(self) -> None:
        over = 'let r = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().parent().unwrap();\n'
        self.assert_rule(self.scan({"crates/faber/src/x.rs": over}), "e", "crates/faber/src/x.rs")
        fits = 'let r = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();\n'
        self.assertEqual(self.scan({"crates/faber/src/x.rs": fits}), [])

    def test_rule_e_checkout_of_another_repository(self) -> None:
        other = "steps:\n  - uses: actions/checkout@v4\n    with:\n      repository: someone/sibling\n"
        hits = self.scan({".github/workflows/ci.yml": other})
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith(".github/workflows/ci.yml:4: e "), hits)
        own = "steps:\n  - uses: actions/checkout@v4\n    with:\n      repository: ${{ github.repository }}\n"
        self.assertEqual(self.scan({".github/workflows/ci.yml": own}), [])
        data = "repository: someone/sibling\n"
        self.assertEqual(self.scan({"packaging/manifest.yaml": data}), [])

    def test_yaml_outside_workflows_is_scanned(self) -> None:
        hits = self.scan({"project.yaml": "projects:\n  - path: ../cista\n"})
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith("project.yaml:2: b "), hits)
        self.assertEqual(self.scan({"project.yaml": "projects:\n  - path: crates/faber\n"}), [])

    def test_rule_c_operator_home_and_root_dirname(self) -> None:
        cases = {
            "scripta/a.py": 'D = Path.home() / "work" / "example"\n',
            "scripta/b.py": 'D = os.path.expanduser("~/work/example/trials")\n',
            "scripta/c.py": 'env = dict(os.environ, HOME_DIR=os.path.dirname(RADIX))\n',
            "scripta/d.py": 'cmd = f"cd {FABERLANG}"\n',
            "scripta/e.py": 'workspace = (args.workspace or root.parent).resolve()\n',
        }
        for rel, text in cases.items():
            with self.subTest(rel=rel):
                self.assert_rule(self.scan({rel: text}), "c", rel)
        self.assertEqual(self.scan({"scripta/ok.py": 'D = Path.home() / ".faber"\n'}), [])

    def test_shell_script_that_cds_to_root_resolves_literals_from_the_root(self) -> None:
        script = 'cd "$(dirname "$0")/.."\nFORMULA="../homebrew-tap/Formula/faber.rb"\n'
        hits = self.scan({"scripta/tool": script}, frozenset({"scripta/tool"}))
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith("scripta/tool:2: "), hits)
        # Without the cd, ../ from scripta/ stays inside the repository.
        plain = 'FORMULA="../crates/x"\n'
        self.assertEqual(self.scan({"scripta/tool": plain}, frozenset({"scripta/tool"})), [])

    def test_crate_scripta_scripts_are_scanned(self) -> None:
        script = 'cd ../../.. && pwd\n'
        hits = self.scan({"crates/radix-hir-x/scripta/diffcheck": script}, frozenset({"crates/radix-hir-x/scripta/diffcheck"}))
        self.assertEqual(hits, [])
        escape = 'cd ../../../.. && pwd\n'
        hits = self.scan({"crates/radix-hir-x/scripta/diffcheck": escape}, frozenset({"crates/radix-hir-x/scripta/diffcheck"}))
        self.assertEqual(len(hits), 1, hits)

    def test_extensionless_script_needs_executable_bit_and_scripta(self) -> None:
        offender = "WS=\"$(cd \"$ROOT/..\" && pwd)\"\n"
        hits = self.scan({"scripta/tool": offender}, frozenset({"scripta/tool"}))
        self.assert_rule(hits, "a", "scripta/tool")
        self.assertEqual(self.scan({"scripta/data": offender}), [])
        self.assertEqual(self.scan({"other/tool": offender}, frozenset({"other/tool"})), [])

    def test_workflows_are_scanned_and_fixtures_are_not(self) -> None:
        files = {
            ".github/workflows/ci.yml": "run: cp ../../hosts/x .\n",
            "scripta/fixtures/sample.py": 'p = "../../hosts"\n',
            "corpus/x/case.toml": 'p = "../../../hosts"\n',
            "crates/faber/testdata/x.rs": 'p = "../../../../hosts"\n',
        }
        hits = self.scan(files)
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith(".github/workflows/ci.yml:1: b "), hits)

    # allow marker ----------------------------------------------------------

    def test_allow_marker_with_reason_passes_and_is_listed(self) -> None:
        allowed: list[str] = []
        files = {"scripta/x.py": 'P = ROOT.parent / "worktrees"  # radix-self-contained: allow(own packets)\n'}
        self.assertEqual(self.scan(files, allowed=allowed), [])
        self.assertEqual(allowed, ["scripta/x.py:1: own packets"])

    def test_allow_marker_in_any_comment_syntax(self) -> None:
        allowed: list[str] = []
        files = {"scripta/x.sh": 'cd "$ROOT/.."  # radix-self-contained: allow(own packets)\n'}
        self.assertEqual(self.scan(files, allowed=allowed), [])
        self.assertEqual(allowed, ["scripta/x.sh:1: own packets"])
        allowed = []
        files = {"crates/faber/src/x.rs": 'let p = m.join("../../../x"); // radix-self-contained: allow(why)\n'}
        self.assertEqual(self.scan(files, allowed=allowed), [])
        self.assertEqual(allowed, ["crates/faber/src/x.rs:1: why"])

    def test_allow_marker_with_empty_reason_still_fails(self) -> None:
        for marker in ("allow()", "allow(   )"):
            with self.subTest(marker=marker):
                allowed: list[str] = []
                files = {"scripta/x.py": f'P = ROOT.parent / "worktrees"  # radix-self-contained: {marker}\n'}
                self.assert_rule(self.scan(files, allowed=allowed), "c", "scripta/x.py")
                self.assertEqual(allowed, [])

    def test_unmarked_sibling_read_still_fails_next_to_a_marked_line(self) -> None:
        allowed: list[str] = []
        files = {
            "scripta/x.py": (
                'P = ROOT.parent / "worktrees"  # radix-self-contained: allow(own packets)\n'
                'HOSTS = ROOT / "../hosts"\n'
            )
        }
        hits = self.scan(files, allowed=allowed)
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith("scripta/x.py:2: b "), hits)
        self.assertEqual(allowed, ["scripta/x.py:1: own packets"])

    def test_marker_on_a_clean_line_is_not_listed(self) -> None:
        allowed: list[str] = []
        files = {"scripta/x.py": 'X = 1  # radix-self-contained: allow(stale)\n'}
        self.assertEqual(self.scan(files, allowed=allowed), [])
        self.assertEqual(allowed, [])

    # check 4 ---------------------------------------------------------------

    def test_runtime_to_abi_crate_is_allowed(self) -> None:
        files = {
            "runtime/rust/Cargo.toml": manifest("faber", 'radix-abi = { path = "../../crates/radix-abi" }\n'),
            "runtime/clif/Cargo.toml": manifest("clif", 'faber = { path = "../rust" }\n'),
        }
        self.assertEqual(self.direction(files), [])

    def test_runtime_to_faber_leaf_is_allowed(self) -> None:
        files = {
            "runtime/rust/Cargo.toml": manifest("faber", 'faber-leaf = { path = "../../crates/faber-leaf" }\n'),
        }
        self.assertEqual(self.direction(files), [])

    def test_runtime_clif_to_runtime_contract_is_the_one_recorded_edge(self) -> None:
        edge = 'radix-runtime-contract = { path = "../../crates/radix-runtime-contract" }\n'
        files = {"runtime/clif/Cargo.toml": manifest("faber-host-clif", edge)}
        self.assertEqual(self.direction(files), [])
        other = {"runtime/rust/Cargo.toml": manifest("faber", edge)}
        hits = self.direction(other)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("crate-direction (ii)", hits[0])

    def test_runtime_clif_to_compiler_crate_fires_rule_ii(self) -> None:
        files = {
            "runtime/clif/Cargo.toml": manifest(
                "faber-host-clif", 'radix-mir-clif = { path = "../../crates/radix-mir-clif" }\n'
            )
        }
        hits = self.direction(files)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("crate-direction (ii)", hits[0])

    def test_runtime_depending_on_compiler_crate_fires_rule_ii(self) -> None:
        files = {"runtime/rust/Cargo.toml": manifest("faber", 'radix-module = { path = "../../crates/radix-module" }\n')}
        hits = self.direction(files)
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith("runtime/rust/Cargo.toml:6: crate-direction (ii) "), hits)

    def test_runtime_depending_outside_runtime_and_abi_fires_rule_iii(self) -> None:
        files = {"runtime/rust/Cargo.toml": manifest("faber", 'tool = { path = "../../scripta/tool" }\n')}
        hits = self.direction(files)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("crate-direction (iii)", hits[0])

    def test_workspace_member_depending_on_runtime_fires_rule_i(self) -> None:
        files = {
            "runtime/rust/Cargo.toml": manifest("faber"),
            "crates/radix-module/Cargo.toml": manifest("radix-module", 'faber = { path = "../../runtime/rust" }\n'),
        }
        hits = self.direction(files)
        self.assertEqual(len(hits), 1, hits)
        self.assertTrue(hits[0].startswith("crates/radix-module/Cargo.toml:6: crate-direction (i) "), hits)

    def test_faber_to_runtime_clif_is_the_one_recorded_reverse_edge(self) -> None:
        edge = 'faber-host-clif = { path = "../../runtime/clif" }\n'
        files = {
            "runtime/clif/Cargo.toml": manifest("faber-host-clif"),
            "runtime/rust/Cargo.toml": manifest("faber"),
            "crates/faber/Cargo.toml": manifest("faber", edge),
        }
        self.assertEqual(self.direction(files), [])
        other = dict(files)
        other.pop("crates/faber/Cargo.toml")
        other["crates/radix-module/Cargo.toml"] = manifest("radix-module", edge)
        hits = self.direction(other)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("crate-direction (i)", hits[0])
        wrong = dict(files)
        wrong["crates/faber/Cargo.toml"] = manifest("faber", 'faber = { path = "../../runtime/rust" }\n')
        hits = self.direction(wrong)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("crate-direction (i)", hits[0])

    def test_lib_path_is_not_a_dependency(self) -> None:
        files = {"runtime/rust/Cargo.toml": '[package]\nname = "faber"\n\n[lib]\npath = "src/lib.rs"\n'}
        self.assertEqual(self.direction(files), [])


if __name__ == "__main__":
    unittest.main()
