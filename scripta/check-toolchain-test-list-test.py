#!/usr/bin/env python3
"""Fixture test for scripta/check-toolchain-test-list (run by check-static-gates)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-toolchain-test-list"

TOOLCHAIN = '#[ignore = "toolchain test: spawns go; run with the toolchain runner"]'


def test_fn(name: str) -> str:
    return f"#[test]\n{TOOLCHAIN}\nfn {name}() {{}}\n"


def list_line(name: str, package: str = "demo") -> str:
    return f"{package}\t--lib\texpr::demo_test::{name}\n"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(GATE), "--root", str(root)], capture_output=True, text=True, check=False
    )


class CheckToolchainTestList(unittest.TestCase):
    def repo(
        self,
        files: dict[str, str],
        listed: list[str] | None = None,
        baselined: list[tuple[str, str]] | None = None,
        git: bool = True,
    ) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        entries = dict(files)
        entries["scripta/toolchain-tests.list"] = (
            "# header comment\n" + "".join(list_line(name) for name in listed or [])
        )
        entries["scripta/check-toolchain-test-list.baseline"] = (
            "# header comment\n"
            + "".join(f"{path}\t{name}\n" for path, name in baselined or [])
        )
        for rel, text in entries.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if git:
            env = {
                **os.environ,
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull,
            }
            subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
            subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)
        return root

    def test_feature_gated_test_requires_an_enabled_feature(self):
        root = self.repo({
            "crates/demo/Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\n[features]\nprobe = []\nalias = ["probe"]\n',
            "crates/demo/src/lib.rs": '#[cfg(all(test, feature = "probe"))]\nmod expr;\n',
            "crates/demo/src/expr/mod.rs": 'mod demo_test;\n',
            "crates/demo/src/expr/demo_test.rs": test_fn("go_round_trip"),
        }, listed=["go_round_trip"])
        rows = root / "scripta/toolchain-tests.list"
        self.assertEqual(run(root).returncode, 1)
        rows.write_text("demo\t--lib --features alias\texpr::demo_test::go_round_trip\n")
        self.assertEqual(run(root).returncode, 0)
        rows.write_text("demo\t--lib --features other\texpr::demo_test::go_round_trip\n")
        self.assertEqual(run(root).returncode, 1)

    def test_inline_and_function_feature_gates(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: '#[cfg(feature = "outer")]\nmod inner {\n'
                               '#[cfg(feature = "inner")]\n' + test_fn("probe") + '}\n'})
        rows = root / "scripta/toolchain-tests.list"
        rows.write_text("demo\t--lib --features outer\texpr::demo_test::inner::probe\n")
        self.assertEqual(run(root).returncode, 1)
        rows.write_text("demo\t--lib --features outer,inner\texpr::demo_test::inner::probe\n")
        self.assertEqual(run(root).returncode, 0)

    def test_default_all_any_and_not_feature_constraints(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({
            "crates/demo/Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\n[features]\ndefault = ["base"]\nbase = []\nextra = []\nblocked = []\n',
            "crates/demo/src/lib.rs": 'mod expr;\n',
            "crates/demo/src/expr/mod.rs": 'mod demo_test;\n',
            rel: '#[cfg(all(feature = "base", any(feature = "extra", feature = "blocked"), not(feature = "blocked")))]\n' + test_fn("probe"),
        }, listed=["probe"])
        rows = root / "scripta/toolchain-tests.list"
        rows.write_text('demo\t--lib --features extra\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)
        rows.write_text('demo\t--lib --no-default-features --features extra\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features extra,blocked\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 1)

    def test_cfg_attr_and_target_required_features(self):
        root = self.repo({
            "crates/demo/Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\n[[test]]\nname = "probe"\nrequired-features = ["target"]\n[features]\ntarget = []\nextra = []\n',
            "crates/demo/tests/probe.rs": '#![cfg_attr(test, cfg(feature = "extra"))]\n' + test_fn('probe'),
        })
        rows = root / 'scripta/toolchain-tests.list'
        rows.write_text('demo\t--test probe --features target\tprobe\n')
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--test probe --features target,extra\tprobe\n')
        self.assertEqual(run(root).returncode, 0)
        rows.write_text('demo\t--test probe --features extra\tprobe\n')
        self.assertEqual(run(root).returncode, 1)

    def test_feature_gate_on_inline_module_containing_path_mount(self):
        root = self.repo({
            'crates/demo/Cargo.toml': '[package]\nname = "demo"\nversion = "0.1.0"\n[features]\nouter = []\ninner = []\n',
            'crates/demo/src/lib.rs': '#[cfg(feature = "outer")]\nmod nested {\n#[cfg(feature = "inner")]\n#[path = "probe.rs"]\nmod probe;\n}\n',
            'crates/demo/src/nested/probe.rs': test_fn('probe'),
        })
        rows = root / 'scripta/toolchain-tests.list'
        rows.write_text('demo\t--lib --features inner\tnested::probe::probe\n')
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features inner,outer\tnested::probe::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_feature_gate_on_inline_module_with_conventional_child(self):
        root = self.repo({
            'crates/demo/Cargo.toml': '[package]\nname = "demo"\nversion = "0.1.0"\n[features]\nouter = []\n',
            'crates/demo/src/lib.rs': '#[cfg(feature = "outer")]\nmod expr { mod demo_test; }\n',
            'crates/demo/src/expr/demo_test.rs': test_fn('probe'),
        }, listed=['probe'])
        rows = root / 'scripta/toolchain-tests.list'
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features outer\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_optional_dependency_feature_enabled_through_alias_and_all_features(self):
        root = self.repo({
            'crates/demo/Cargo.toml': '[package]\nname = "demo"\nversion = "0.1.0"\n[dependencies]\nhelper = { version = "1", optional = true }\n[features]\nalias = ["helper/some-feature"]\n',
            'crates/demo/src/lib.rs': '#[cfg (feature = "helper")]\nmod expr;\n',
            'crates/demo/src/expr/mod.rs': 'mod demo_test;\n',
            'crates/demo/src/expr/demo_test.rs': test_fn('probe'),
        }, listed=['probe'])
        rows = root / 'scripta/toolchain-tests.list'
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features alias\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)
        rows.write_text('demo\t--lib --all-features\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)
        rows.write_text('demo\t--lib --features helper/some-feature\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_mutually_exclusive_definitions_share_a_test_identity(self):
        rel = 'crates/demo/src/expr/demo_test.rs'
        root = self.repo({rel: '#[cfg(feature = "fast")]\n' + test_fn('probe') +
                               '#[cfg(not(feature = "fast"))]\n' + test_fn('probe')})
        rows = root / 'scripta/toolchain-tests.list'
        rows.write_text('demo\t--lib --features fast\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)
        rows.write_text('demo\t--lib\texpr::demo_test::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_inner_module_cfg_restricts_the_test(self):
        rel = 'crates/demo/src/expr/demo_test.rs'
        root = self.repo({rel: 'mod inner {\n#![cfg(feature = "only")]\n' + test_fn('probe') + '}\n'})
        rows = root / 'scripta/toolchain-tests.list'
        rows.write_text('demo\t--lib\texpr::demo_test::inner::probe\n')
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features only\texpr::demo_test::inner::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_path_mounts_with_same_module_name_keep_their_own_cfg(self):
        root = self.repo({
            'crates/demo/Cargo.toml': '[package]\nname = "demo"\nversion = "0.1.0"\n[features]\na = []\nb = []\n',
            'crates/demo/src/lib.rs': 'mod first { #[cfg(feature = "a")] #[path = "probe.rs"] mod probe; }\nmod second { #[cfg(feature = "b")] #[path = "probe.rs"] mod probe; }\n',
            'crates/demo/src/first/probe.rs': test_fn('probe'),
            'crates/demo/src/second/probe.rs': test_fn('probe'),
        })
        rows = root / 'scripta/toolchain-tests.list'
        rows.write_text('demo\t--lib --features a\tfirst::probe::probe\ndemo\t--lib --features a\tsecond::probe::probe\n')
        self.assertEqual(run(root).returncode, 1)
        rows.write_text('demo\t--lib --features a\tfirst::probe::probe\ndemo\t--lib --features b\tsecond::probe::probe\n')
        self.assertEqual(run(root).returncode, 0)

    def test_listed_test_passes(self):
        root = self.repo(
            {"crates/demo/src/expr/demo_test.rs": test_fn("go_round_trip")},
            listed=["go_round_trip"],
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok:", result.stdout)
        self.assertIn("1 ignored toolchain tests", result.stdout)

    def test_unlisted_test_fails_and_is_named(self):
        root = self.repo(
            {"crates/demo/src/expr/demo_test.rs": test_fn("go_round_trip")}
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "offender: crates/demo/src/expr/demo_test.rs: go_round_trip", result.stdout
        )
        self.assertIn("1 ignored toolchain test(s)", result.stderr)

    def test_multiline_ignore_attribute_is_not_silently_skipped(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: '#[test]\n#[ignore =\n  "toolchain test: spawns go"]\nfn probe() {}\n'})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"offender: {rel}: probe", result.stdout)

    def test_other_ignored_test_does_not_satisfy_the_line(self):
        # A listed name is a different test: the name in the file decides.
        root = self.repo(
            {"crates/demo/src/expr/demo_test.rs": test_fn("go_round_trip")},
            listed=["some_other_test"],
        )
        self.assertEqual(run(root).returncode, 1)

    def test_same_leaf_wrong_package_module_or_target_does_not_match(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        for row in ("other\t--lib\texpr::demo_test::go_round_trip\n",
                    "demo\t--lib\texpr::other_test::go_round_trip\n",
                    "demo\t--bin demo\texpr::demo_test::go_round_trip\n"):
            with self.subTest(row=row):
                root = self.repo({rel: test_fn("go_round_trip")})
                (root / "scripta/toolchain-tests.list").write_text(row)
                result = run(root)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("offender:", result.stdout)

    def test_collision_does_not_make_baseline_stale(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: test_fn("go_round_trip")}, baselined=[(rel, "go_round_trip")])
        (root / "scripta/toolchain-tests.list").write_text(
            "other\t--lib\texpr::demo_test::go_round_trip\n")
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_same_leaf_in_another_inline_module_is_not_baselined(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: test_fn("probe") + "mod other {\n" + test_fn("probe") + "}\n"},
                         baselined=[(rel, "probe")])
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("other::probe", result.stdout)

    def test_path_mount_in_binary_is_not_a_library_test(self):
        root = self.repo({
            "crates/demo/Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\n',
            "crates/demo/src/lib.rs": 'mod tests {}\n',
            "crates/demo/src/main.rs": '#[path = "probe.rs"] mod tests;\n',
            "crates/demo/src/probe.rs": test_fn("probe"),
        })
        rows = root / "scripta/toolchain-tests.list"
        rows.write_text("demo\t--lib\ttests::probe\n")
        self.assertEqual(run(root).returncode, 1)
        rows.write_text("demo\t--bin demo\ttests::probe\n")
        self.assertEqual(run(root).returncode, 0)

    def test_explicit_path_inline_module_and_target(self):
        root = self.repo({
            "crates/demo/Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\n',
            "crates/demo/src/lib.rs": 'mod expr;\n',
            "crates/demo/src/expr.rs": '#[path = "renamed.rs"]\nmod tests;\n',
            "crates/demo/src/renamed.rs": 'mod nested {\n' + test_fn("probe") + '}\n',
        })
        rows = root / "scripta/toolchain-tests.list"
        rows.write_text("demo\t--lib\texpr::tests::nested::probe\n")
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows.write_text("demo\t--lib\texpr::tests::probe\n")
        self.assertEqual(run(root).returncode, 1)

    def test_baselined_test_passes_and_is_counted(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: test_fn("go_round_trip")}, baselined=[(rel, "go_round_trip")])
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 baselined", result.stdout)

    def test_baselined_test_that_gains_a_line_is_stale(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo(
            {rel: test_fn("go_round_trip")},
            listed=["go_round_trip"],
            baselined=[(rel, "go_round_trip")],
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("stale baseline:", result.stdout)
        self.assertIn("now listed", result.stdout)

    def test_baseline_entry_for_a_gone_test_is_stale(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo(
            {rel: test_fn("go_round_trip")},
            listed=["go_round_trip"],
            baselined=[(rel, "renamed_away")],
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("stale baseline:", result.stdout)
        self.assertIn("no longer an ignored toolchain test", result.stdout)

    def test_attributes_between_ignore_and_fn_keep_the_name(self):
        root = self.repo(
            {
                "crates/demo/src/expr/demo_test.rs": (
                    f"#[test]\n{TOOLCHAIN}\n#[should_panic]\n"
                    "fn go_round_trip() {}\n"
                )
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("go_round_trip", result.stdout)

    def test_multiline_reason_string_keeps_the_name(self):
        root = self.repo(
            {
                "crates/demo/src/expr/demo_test.rs": (
                    '#[test]\n#[ignore = "toolchain test: spawns go; \\\n'
                    'run with the toolchain runner"]\nfn go_round_trip() {}\n'
                )
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("go_round_trip", result.stdout)

    def test_non_toolchain_ignore_is_not_counted(self):
        root = self.repo(
            {
                "crates/demo/src/expr/demo_test.rs": (
                    '#[test]\n#[ignore = "requires naga CLI"]\nfn probe() {}\n'
                )
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 ignored toolchain tests", result.stdout)

    def test_comment_only_mention_is_not_counted(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": (
                    "// #[ignore = \"toolchain test: spawns go\"]\n"
                    "/* #[ignore = \"toolchain test: spawns go\"] */\n"
                )
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 ignored toolchain tests", result.stdout)

    def test_malformed_list_line_is_a_hard_error(self):
        root = self.repo({})
        (root / "scripta/toolchain-tests.list").write_text(
            "demo\t--lib\n", encoding="utf-8"
        )
        self.assertEqual(run(root).returncode, 2)

    def test_platform_column_is_checked(self):
        rel = "crates/demo/src/expr/demo_test.rs"
        root = self.repo({rel: test_fn("probe")})
        rows = root / "scripta/toolchain-tests.list"
        rows.write_text("demo\t--lib\texpr::demo_test::probe\tmacos\n")
        self.assertEqual(run(root).returncode, 0)
        rows.write_text("demo\t--lib\texpr::demo_test::probe\tmacoss\n")
        result = run(root)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown platform", result.stderr)

    def test_not_a_git_repo_is_usage_error(self):
        root = self.repo(
            {"crates/demo/src/expr/demo_test.rs": test_fn("go_round_trip")},
            git=False,
        )
        self.assertEqual(run(root).returncode, 2)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
