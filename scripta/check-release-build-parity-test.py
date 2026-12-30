#!/usr/bin/env python3
"""Regression tests for the shared release-build parity check."""

import importlib.machinery
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).resolve().parent / "check-release-build-parity"
LOADER = importlib.machinery.SourceFileLoader("release_build_parity", str(CHECK))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
PARITY = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(PARITY)

RELEASE = Path(".github/workflows/build-faber-edge.yml")
STUDIO_CI = Path(".github/workflows/studio-ci.yml")
RECIPE = Path("scripta/locked-release-build")


class CheckReleaseBuildParity(unittest.TestCase):
    def test_linker_target_must_belong_to_the_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "Cargo.toml").write_text('[[bin]]\nname = "faber-bare"\n', encoding="utf-8")
            for directive, valid in (
                ("cargo:rustc-link-arg-bin=faber", False),
                ("cargo::rustc-link-arg-bin=faber-full", False),
                ("cargo:rustc-link-arg-bin=faber-bare", True),
                ("cargo:rustc-link-arg-bins", True),
            ):
                with self.subTest(directive=directive):
                    (package / "build.rs").write_text(
                        f'println!("{directive}=/STACK:16777216");\n', encoding="utf-8"
                    )
                    self.assertEqual(PARITY.cli_link_problems(package) == [], valid)

    def test_stage1_builds_use_thin_for_host_and_release_targets(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        commands = recipe.replace("\\\n", " ")
        for command in ("build", "zigbuild"):
            matches = [line for line in commands.splitlines()
                       if f"cargo {command} --locked --release -p faber-bundle --bin faber-thin" in line]
            self.assertEqual(len(matches), 2 if command == "build" else 1)
            for line in matches:
                self.assertIn("--no-default-features --features emit-rust,prebuilt-clif-runtime", line)
        self.assertIn('STAGE1_BINARY="${RELEASE_BIN_DIR}/faber-thin${EXE_SUFFIX}"', recipe)
        self.assertIn('/release/faber-thin${HOST_EXE_SUFFIX}', recipe)
        self.assertIn('--stage1-bin', recipe)
        self.assertIn('FABER_STAGE1_BIN', recipe)

    def test_release_packages_the_full_executable(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        for before, after in (
            ("--bin faber-full", "--bin faber-full-partial"),
            ('BINARY="${RELEASE_BIN_DIR}/faber-full', 'BINARY="${RELEASE_BIN_DIR}/faber-bare'),
        ):
            with self.subTest(before=before):
                self.assertTrue(PARITY.recipe_build_problems(recipe.replace(before, after)))

    def test_each_target_build_keeps_release_features(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        self.assertEqual(PARITY.recipe_build_problems(recipe), [])
        features = "--features all-emitters,prebuilt-clif-runtime"
        pos = 0
        for command in ("zigbuild", "xwin build", "build"):
            start = recipe.index(features, pos)
            pos = start + len(features)
            broken = recipe[:start] + "--features emit-rust" + recipe[pos:]
            self.assertTrue(
                any(f"cargo {command}" in problem for problem in PARITY.recipe_build_problems(broken)),
                f"expected parity check to catch broken {command}",
            )

    def test_recipe_does_not_deny_warnings(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        self.assertEqual(PARITY.recipe_warning_problems(recipe), [])
        with_deny = recipe.replace('RELEASE_RUSTFLAGS="${RUSTFLAGS:-}"', 'RELEASE_RUSTFLAGS="${RUSTFLAGS:-} -D warnings"')
        self.assertTrue(PARITY.recipe_warning_problems(with_deny))
        commented = recipe + "\n# RELEASE_RUSTFLAGS=\"-D warnings\"\n"
        self.assertEqual(PARITY.recipe_warning_problems(commented), [])

    def test_recipe_neutralizes_encoded_rustflags(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        self.assertEqual(PARITY.recipe_encoded_flags_problems(recipe), [])
        without_unset = recipe.replace("unset CARGO_ENCODED_RUSTFLAGS", "unset NOT_THE_VARIABLE")
        self.assertTrue(PARITY.recipe_encoded_flags_problems(without_unset))
        commented = without_unset + "\n# unset CARGO_ENCODED_RUSTFLAGS\n"
        self.assertTrue(PARITY.recipe_encoded_flags_problems(commented))

    def test_encoded_rustflags_unset_after_the_build_is_reported(self):
        recipe = RECIPE.read_text(encoding="utf-8")
        moved = recipe.replace("unset CARGO_ENCODED_RUSTFLAGS\n", "")
        moved += "\nunset CARGO_ENCODED_RUSTFLAGS\n"
        problems = PARITY.recipe_encoded_flags_problems(moved)
        self.assertTrue(any("before the release" in problem for problem in problems))

    def test_recipe_clears_encoded_rustflags_for_the_release_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            bindir = tmpdir / "bin"
            markers = tmpdir / "markers"
            bindir.mkdir()
            markers.mkdir()
            rustc = bindir / "rustc"
            cargo = bindir / "cargo"
            stage0 = bindir / "stage0"
            rustc.write_text('#!/bin/sh\necho "rustc 1.99.1 fake"\n', encoding="utf-8")
            stage0.write_text('#!/bin/sh\necho "pub fn fixture() {}"\n', encoding="utf-8")
            cargo.write_text(
                "#!/bin/sh\n"
                'case "$1" in --version) echo "cargo 1.99.1 fake"; exit 0;; esac\n'
                'printf \'%s\\n\' "${CARGO_ENCODED_RUSTFLAGS-<unset>}" >> "$MARKER_DIR/encoded"\n'
                "bin=\n"
                "triple=\n"
                "prev=\n"
                'for arg in "$@"; do\n'
                '  case "$prev" in\n'
                '    --bin) bin="$arg" ;;\n'
                '    --target) triple="$arg" ;;\n'
                "    -p)\n"
                '      if [ "$1" = build ] && [ -n "${FABER_GENERATED_EMITTERS_DIR:-}" ]; then\n'
                '        case "$arg" in\n'
                "          faber-gen-*)\n"
                '            name="${arg#faber-gen-}"\n'
                '            mkdir -p "$FABER_GENERATED_EMITTERS_DIR"\n'
                '            printf \'%s\\n\' "pub fn fixture() {}" > "$FABER_GENERATED_EMITTERS_DIR/$name.rs"\n'
                "            ;;\n"
                "        esac\n"
                "      fi\n"
                "      ;;\n"
                "  esac\n"
                '  prev="$arg"\n'
                "done\n"
                'if [ -n "$triple" ] && [ -n "$bin" ]; then\n'
                '  printf %s "${CARGO_ENCODED_RUSTFLAGS-<unset>}" > "$MARKER_DIR/encoded.$bin"\n'
                '  printf %s "${RUSTFLAGS-<unset>}" > "$MARKER_DIR/rustflags.$bin"\n'
                '  mkdir -p "$CARGO_TARGET_DIR/$triple/release"\n'
                '  printf \'#!/bin/sh\\necho "faber fake"\\n\' > "$CARGO_TARGET_DIR/$triple/release/$bin"\n'
                '  chmod +x "$CARGO_TARGET_DIR/$triple/release/$bin"\n'
                '  [ "$bin" = faber-full ] && exit 99\n'
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            rustc.chmod(0o755)
            cargo.chmod(0o755)
            stage0.chmod(0o755)
            env = os.environ.copy()
            env.pop("BASH_ENV", None)
            env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
            env["MARKER_DIR"] = str(markers)
            env["FABER_STAGE0"] = str(stage0)
            env["CARGO_TARGET_DIR"] = str(tmpdir / "target")
            env["CARGO_ENCODED_RUSTFLAGS"] = "--cfg caller_injected"
            env.pop("RUSTFLAGS", None)
            result = subprocess.run(
                ["bash", str(RECIPE), "aarch64-apple-darwin"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 99, result.stdout + result.stderr)
            encoded_lines = (markers / "encoded").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(encoded_lines), 3)
            self.assertTrue(all(line == "<unset>" for line in encoded_lines), encoded_lines)
            for binary in ("faber-thin", "faber-full"):
                with self.subTest(binary=binary):
                    self.assertEqual((markers / f"encoded.{binary}").read_text(encoding="utf-8"), "<unset>")
                    rustflags = (markers / f"rustflags.{binary}").read_text(encoding="utf-8")
                    self.assertNotIn("-D warnings", rustflags)
                    self.assertIn("--remap-path-prefix", rustflags)
                    self.assertIn("=/cargo/registry", rustflags)
                    self.assertIn("=/cargo/git", rustflags)

    def test_recipe_docs_only_name_existing_callers(self):
        documented_callers = (
            RECIPE,
            Path("scripta/release-gate"),
            Path("scripta/check-static-gates"),
            Path("scripta/check-release-build-parity"),
        )
        for path in documented_callers:
            with self.subTest(path=path):
                self.assertNotIn("nightly", path.read_text(encoding="utf-8").lower())

    def test_inlined_cargo_build_is_reported(self):
        inlined_build = """
          cargo build --locked --release -p faber --bin faber-bare \\
            --features prebuilt-clif-runtime --target triple
        """
        problems = PARITY.workflow_problems(RELEASE, inlined_build)
        self.assertTrue(problems)
        self.assertTrue(all(str(RELEASE) in problem for problem in problems))
        self.assertTrue(any("shared recipe" in problem for problem in problems))

    def test_shared_recipe_call_passes(self):
        workflow = RELEASE.read_text(encoding="utf-8")
        self.assertEqual(PARITY.workflow_problems(RELEASE, workflow), [])

    def test_workflow_cannot_inline_packaging_after_shared_build(self):
        workflow = (
            'scripta/locked-release-build "${{ matrix.target }}"\n'
            "python3 scripta/package-archive --staging dist/payload\n"
        )
        problems = PARITY.workflow_problems(RELEASE, workflow)
        self.assertTrue(any("scripta/package-archive" in problem for problem in problems))

    def test_workflow_must_keep_toolchain_and_both_archive_identities(self):
        workflow = 'scripta/locked-release-build "${{ matrix.target }}"\n'
        problems = PARITY.workflow_problems(RELEASE, workflow)
        self.assertTrue(any("toolchain must be pinned" in problem for problem in problems))
        self.assertTrue(any("identity receipt" in problem for problem in problems))

    def test_recipe_refuses_an_unpinned_rust_toolchain_before_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = Path(tmp)
            rustc = bindir / "rustc"
            cargo = bindir / "cargo"
            rustc.write_text('#!/bin/sh\necho "rustc 1.88.0 fake"\n', encoding="utf-8")
            cargo.write_text('#!/bin/sh\necho "cargo 1.88.0 fake"\n', encoding="utf-8")
            rustc.chmod(0o755)
            cargo.chmod(0o755)
            env = os.environ.copy()
            env.pop("BASH_ENV", None)
            env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
            result = subprocess.run(
                ["bash", str(RECIPE), "x86_64-unknown-linux-gnu"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("requires Rust/Cargo 1.99.1", result.stderr)

    def test_recipe_rejects_non_integer_source_date_epoch_before_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = Path(tmp)
            rustc = bindir / "rustc"
            cargo = bindir / "cargo"
            rustc.write_text('#!/bin/sh\necho "rustc 1.99.1 fake"\n', encoding="utf-8")
            cargo.write_text('#!/bin/sh\necho "cargo 1.99.1 fake"\n', encoding="utf-8")
            rustc.chmod(0o755)
            cargo.chmod(0o755)
            env = os.environ.copy()
            env.pop("BASH_ENV", None)
            env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
            env["SOURCE_DATE_EPOCH"] = "not-an-epoch"
            result = subprocess.run(
                ["bash", str(RECIPE), "x86_64-unknown-linux-gnu"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("SOURCE_DATE_EPOCH must be", result.stderr)

    def test_studio_ci_keeps_release_flags_check_parity(self):
        studio_ci = STUDIO_CI.read_text(encoding="utf-8")
        self.assertEqual(PARITY.studio_ci_problems(studio_ci), [])
        self.assertTrue(PARITY.studio_ci_problems(studio_ci.replace("FABER_VERIFY_ONLY", "OTHER")))
        self.assertTrue(PARITY.studio_ci_problems(studio_ci.replace(" -D warnings", "")))
        self.assertTrue(
            PARITY.studio_ci_problems(studio_ci.replace("--features full-targets", "--features hir-faber"))
        )
        self.assertTrue(
            PARITY.studio_ci_problems(studio_ci.replace("--no-default-features ", ""))
        )
        self.assertTrue(
            PARITY.studio_ci_problems(
                studio_ci.replace("--features full-targets", "--features full-targets,prebuilt-clif-runtime")
            )
        )
        self.assertTrue(
            PARITY.studio_ci_problems(studio_ci.replace("unset CARGO_ENCODED_RUSTFLAGS", "unset OTHER"))
        )
        self.assertTrue(
            PARITY.studio_ci_problems(studio_ci.replace("/release-check", ""))
        )

    def test_scan_release_leakage_detects_cargo_git_paths(self):
        scan = Path("scripta/scan-release-leakage")
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cargo_home = tmpdir / "cargo-home"
            clean_bin = tmpdir / "faber-clean"
            leaked_bin = tmpdir / "faber-leaked"
            clean_bin.write_bytes(b"faber clean binary /cargo/git/checkouts/faber-emit-rust\n")
            leaked_bin.write_bytes(
                f"panic at {cargo_home}/git/checkouts/faber-emit-rust-123/src/lib.rs:1\n".encode("utf-8")
            )
            env = os.environ.copy()
            env.pop("BASH_ENV", None)
            env.pop("CARGO_TARGET_DIR", None)
            env["CARGO_HOME"] = str(cargo_home)

            clean_res = subprocess.run(
                ["bash", str(scan), str(clean_bin)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(clean_res.returncode, 0, clean_res.stdout + clean_res.stderr)
            self.assertIn(f"cargo-git paths", clean_res.stdout)
            self.assertIn(f"({cargo_home}/git): 0", clean_res.stdout)

            leaked_res = subprocess.run(
                ["bash", str(scan), str(leaked_bin)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(leaked_res.returncode, 1, leaked_res.stdout + leaked_res.stderr)
            self.assertIn(f"({cargo_home}/git): 1", leaked_res.stdout)
            self.assertIn("FAIL — 1 leakage occurrence(s)", leaked_res.stdout)


if __name__ == "__main__":
    unittest.main()

# Keep executable when run directly from a checkout.
