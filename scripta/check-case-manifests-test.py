#!/usr/bin/env python3
"""Regression tests for the case manifest gate."""

import ast
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-case-manifests"


class CheckCaseManifests(unittest.TestCase):
    def test_root_keys_match_loader(self):
        root = GATE.parent.parent
        source = (root / "crates/faber-corpus/src/lib.rs").read_text(encoding="utf-8")
        body = source.split("struct CaseManifest {", 1)[1].split("\n}", 1)[0]
        fields = set(re.findall(r"^    (\w+):", body, re.MULTILINE))
        # The loader's private _perf field has #[serde(rename = "perf")].
        self.assertRegex(body, r'#\[serde\(default, rename = "perf"\)\]\s+_perf:')
        fields.remove("_perf")
        fields.add("perf")
        gate = ast.parse(GATE.read_text(encoding="utf-8"))
        keys = next(node for node in gate.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "KEYS" for target in node.targets))
        self.assertEqual(fields, set(ast.literal_eval(keys.value.args[0])))

    def test_valid_and_invalid_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "corpus" / "device"
            for name, contents in {
                "valid": 'version = 1\ninput = "."\n',
                "nested": '[locale]\nlocale = "en"\nversion = 1\ninput = "."\n',
                "typo": 'version = 1\ninput = "."\ninpt = "."\n',
                "missing": 'version = 1\n',
                "syntax": 'version = [\n',
            }.items():
                path = cases / name / "case.toml"
                path.parent.mkdir(parents=True)
                path.write_text(contents, encoding="utf-8")
            result = subprocess.run([str(GATE), "--root", str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("nested/case.toml: unknown field 'locale'", result.stdout)
            nested = next(line for line in result.stdout.splitlines() if "nested/case.toml:" in line)
            self.assertIn("version must be the integer 1", nested)
            self.assertIn("input must be a string", nested)
            self.assertIn("typo/case.toml: unknown field 'inpt'", result.stdout)
            self.assertIn("missing/case.toml: input must be a string", result.stdout)
            self.assertIn("syntax/case.toml:", result.stdout)
            self.assertNotIn("valid/case.toml:", result.stdout)
            self.assertIn("5 manifests, 4 invalid", result.stdout)

    def test_optional_schema(self):
        valid = """version = 1
input = "."
id = "id"
group = "group"
category = "category"
domain = "domain"
input_root = "root"
args = ["a"]
perf = 42
[expect]
exit = -1
exit_nonzero = true
stdout_contains = "ok"
stderr_contains = ["error"]
check_only = false
files = [{path = "out", sha256 = "abc"}]
[targets.clif-jit]
args = ["b"]
device_mode = "eligible"
engine = "cpu"
threads = [1, 2]
timeout_secs = 3
[targets.c]
diagnostics = ["E1765", "SEM010:example"]
[targets.faber]
accepts = true
"""
        invalid = {
            "args": "args = 1",
            "metadata": "id = 1",
            "expect_unknown": "[expect]\nunknown = 1",
            "expect_exit": "[expect]\nexit = 2147483648",
            "expect_bool": "[expect]\ncheck_only = 1",
            "expect_stderr": "[expect]\nstderr_contains = []",
            "expect_files": '[expect]\nfiles = [{path = "x", sha256 = "y", extra = 1}]',
            "expect_missing": '[expect]\nfiles = [{path = "x"}]',
            "target_unknown": "[targets.clif-jit]\nunknown = 1",
            "target_args": "[targets.clif-jit]\nargs = [1]",
            "target_device": '[targets.clif-jit]\ndevice_mode = "other"',
            "target_threads": "[targets.clif-jit]\nthreads = [-1]",
            "target_timeout": "[targets.clif-jit]\ntimeout_secs = -1",
            "target_diagnostics_empty": "[targets.c]\ndiagnostics = []",
            "target_diagnostics_type": "[targets.c]\ndiagnostics = [1]",
            "target_diagnostics_malformed": '[targets.c]\ndiagnostics = ["bad"]',
            "target_accepts_type": "[targets.faber]\naccepts = 1",
            "target_accepts_conflicts_diagnostics": '[targets.faber]\naccepts = true\ndiagnostics = ["E1069"]',
            "target_table": "targets = { clif-jit = 1 }",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "corpus"
            for name, contents in {"valid": valid, **{
                name: 'version = 1\ninput = "."\n' + fragment + "\n"
                for name, fragment in invalid.items()
            }}.items():
                path = cases / name / "case.toml"
                path.parent.mkdir(parents=True)
                path.write_text(contents, encoding="utf-8")
            result = subprocess.run([str(GATE), "--root", str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            for name in invalid:
                self.assertIn(f"{name}/case.toml:", result.stdout)
            self.assertNotIn("valid/case.toml:", result.stdout)
            self.assertIn(f"{len(invalid) + 1} manifests, {len(invalid)} invalid", result.stdout)

    def test_domains_suite_requires_valid_category_on_fab_package_and_manifest_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "corpus" / "reference"
            ref.mkdir(parents=True)
            (ref / "corpus.toml").write_text(
                'version = 1\ncases_dir = "."\n\n[domains]\nnumerics = ["arithmetic"]\ngpu = ["kernel"]\n',
                encoding="utf-8",
            )
            # Valid single-file cases: top-level category, [case] category+domain, nested cluster.
            (ref / "ok-top.fab").write_text(
                '+++ toml\ncategory = "arithmetic"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            (ref / "ok-case.fab").write_text(
                '+++ toml\n[case]\ncategory = "kernel"\ndomain = "gpu"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            nested = ref / "nested"
            nested.mkdir()
            (nested / "corpus.toml").write_text('version = 1\ncases_dir = "."\n', encoding="utf-8")
            (nested / "missing-in-nested.fab").write_text(
                '+++ toml\nterm = "foo"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            # Invalid single-file cases: missing category, bare .fab, unknown category, wrong domain.
            (ref / "missing-cat.fab").write_text(
                '+++ toml\nkind = "concept"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            (ref / "no-header.fab").write_text("incipit {}\n", encoding="utf-8")
            (ref / "unknown-cat.fab").write_text(
                '+++ toml\ncategory = "bogus"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            (ref / "wrong-domain.fab").write_text(
                '+++ toml\n[case]\ncategory = "arithmetic"\ndomain = "gpu"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )

            # Package cases in a [domains] suite (including nested libhome ignored).
            prod = root / "corpus" / "product"
            (prod / "pkg-ok" / "src").mkdir(parents=True)
            (prod / "corpus.toml").write_text(
                'version = 1\ncases_dir = "."\n\n[domains]\ngpu = ["kernel"]\n',
                encoding="utf-8",
            )
            (prod / "pkg-ok" / "faber.toml").write_text(
                '[package]\nname = "pkg-ok"\n[paths]\nsource = "src"\nentry = "main.fab"\n',
                encoding="utf-8",
            )
            (prod / "pkg-ok" / "src" / "main.fab").write_text(
                '+++ toml\n[case]\ncategory = "kernel"\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )
            (prod / "pkg-ok" / "libhome" / "dep" / "src").mkdir(parents=True)
            (prod / "pkg-ok" / "libhome" / "dep" / "faber.toml").write_text(
                '[package]\nname = "dep"\n',
                encoding="utf-8",
            )
            (prod / "pkg-bad" / "src").mkdir(parents=True)
            (prod / "pkg-bad" / "faber.toml").write_text(
                '[package]\nname = "pkg-bad"\n[paths]\nsource = "src"\nentry = "main.fab"\n',
                encoding="utf-8",
            )
            (prod / "pkg-bad" / "src" / "main.fab").write_text(
                '+++ toml\n[case.expect]\ncheck_only = true\n\n+++ faber\nincipit {}\n',
                encoding="utf-8",
            )

            # case.toml inside a [domains] suite: valid vs missing category.
            (prod / "manifest-ok").mkdir()
            (prod / "manifest-ok" / "case.toml").write_text(
                'version = 1\ninput = "main.fab"\ncategory = "kernel"\n',
                encoding="utf-8",
            )
            (prod / "manifest-missing").mkdir()
            (prod / "manifest-missing" / "case.toml").write_text(
                'version = 1\ninput = "main.fab"\n',
                encoding="utf-8",
            )

            # Suite without [domains]: missing category is allowed.
            behavior = root / "corpus" / "behavior"
            behavior.mkdir(parents=True)
            (behavior / "corpus.toml").write_text('version = 1\ncases_dir = "."\n', encoding="utf-8")
            (behavior / "untagged.fab").write_text("incipit {}\n", encoding="utf-8")

            result = subprocess.run([str(GATE), "--root", str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("nested/missing-in-nested.fab: missing category", result.stdout)
            self.assertIn("missing-cat.fab: missing category", result.stdout)
            self.assertIn("no-header.fab: missing category", result.stdout)
            self.assertIn("unknown-cat.fab: unknown category 'bogus'", result.stdout)
            self.assertIn("wrong-domain.fab: domain 'gpu' disagrees with category 'arithmetic'", result.stdout)
            self.assertIn("pkg-bad/src/main.fab: missing category", result.stdout)
            self.assertIn("manifest-missing/case.toml: missing category", result.stdout)
            for ok_name in ("ok-top.fab", "ok-case.fab", "pkg-ok/", "manifest-ok/", "untagged.fab"):
                self.assertNotIn(ok_name, result.stdout)
            self.assertIn("2 manifests, 1 invalid; 11 [domains] cases, 7 invalid", result.stdout)

    def test_malformed_domains_table_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "corpus" / "bad"
            suite.mkdir(parents=True)
            (suite / "corpus.toml").write_text(
                'version = 1\ncases_dir = "."\n\n[domains]\na = ["dup"]\nb = ["dup"]\n',
                encoding="utf-8",
            )
            result = subprocess.run([str(GATE), "--root", str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("corpus/bad/corpus.toml: category 'dup' is in more than one domain", result.stdout)


if __name__ == "__main__":
    unittest.main()
