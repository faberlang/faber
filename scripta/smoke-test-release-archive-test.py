#!/usr/bin/env python3
"""Fixture tests for faber/scripta/smoke-test-release-archive.

Covers argument parsing, fixture writing, clean-prefix env construction,
layout checks, embedded-asset failure classification, execution output
verification, and version-mismatch classification against synthetic archives
built with scripta/package-archive.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("smoke-test-release-archive")
PACKAGE_ARCHIVE = Path(__file__).with_name("package-archive")
COMPONENT = "faber"
TRIPLE = "aarch64-apple-darwin"
VERSION = "1.5.1"
WRONG_VERSION = "1.4.0"
ARCHIVE = f"{COMPONENT}-v{VERSION}-{TRIPLE}.tar.gz"


def load_script():
    loader = importlib.machinery.SourceFileLoader("smoke_test_mod", str(SCRIPT))
    spec = importlib.util.spec_from_loader("smoke_test_mod", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


FHIR_BUNDLE_STUB = 'mkdir -p "$bundle"; touch "$bundle/faber-hir.toml"'


def passing_targets_lines() -> str:
    rows = [
        "faber available=yes check=yes build=yes run=no package=no leaves=- note=re-emit",
        "metal available=yes check=yes build=yes run=yes package=yes leaves=- note=metal",
        "fhir available=yes check=yes build=yes run=no package=yes leaves=- note=fhir",
        "clif available=yes check=yes build=yes run=no package=yes leaves=- note=clif",
    ]
    for target in (
        "amd",
        "basic",
        "c",
        "cuda",
        "fortran",
        "go",
        "haskell",
        "isa",
        "odin",
        "pascal",
        "python",
        "rust",
        "swift",
        "ts",
        "wasm",
        "wgsl",
    ):
        rows.append(
            f"{target} available=yes check=no build=no run=no package=no leaves=- "
            f"note=stub plugin=in-process://faber-emit-{target}"
        )
    return "\\n".join(rows)


def passing_stub(version: str) -> str:
    targets_payload = passing_targets_lines()
    return (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f'  echo "faber {version}"\n'
        "  exit 0\n"
        "fi\n"
        'case "$1" in\n'
        "  run) case \"$2\" in */norma) printf 'amor\\n{\"n\":42}\\n' ;; "
        "*) printf 'Salve, munde!\\n' ;; esac ;;\n"
        '  build) [ "$2" = "--target" ] && [ "$3" = "fhir" ] || exit 1; '
        'bundle="$4/target/faber-hir"; '
        f'{FHIR_BUNDLE_STUB}; printf "%s\\n" "$bundle" ;;\n'
        '  emit) case "$3" in\n'
        "    amd) printf 'target triple = \"amdgcn-amd-amdhsa\"\\n' ;;\n"
        "    basic) printf '10 REM FABER BASIC\\n20 END\\n' ;;\n"
        "    c) printf 'int main(void) { return 0; }\\n' ;;\n"
        "    cuda) printf '.version 7.8\\n.visible .entry kir_k0() {}\\n' ;;\n"
        "    fortran) printf 'program main\\nend program main\\n' ;;\n"
        "    go) printf 'package main\\nfunc main() {}\\n' ;;\n"
        "    haskell) printf 'module Main (main) where\\nmain :: IO ()\\nmain = pure ()\\n' ;;\n"
        "    isa) printf '\\177ELF\\002\\001\\001\\000\\000\\000' ;;\n"
        "    metal) printf '#include <metal_stdlib>\\nkernel void kir_k0() {}\\n' ;;\n"
        "    odin) printf 'package main\\nmain :: proc() {}\\n' ;;\n"
        "    pascal) printf 'program faber_program;\\nbegin\\nend.\\n' ;;\n"
        "    python) printf 'def main(): pass\\n' ;;\n"
        "    rust) printf 'fn main() {}\\n' ;;\n"
        "    swift) printf 'func main() {}\\n' ;;\n"
        "    ts) printf 'function main() {}\\n' ;;\n"
        "    wasm) printf '\\000asm\\001\\000\\000\\000\\000' ;;\n"
        "    wgsl) printf '@compute @workgroup_size(1)\\nfn main() {}\\n' ;;\n"
        "    *) echo \"unknown target: $3\" >&2; exit 2 ;;\n"
        "  esac ;;\n"
        f"  targets) printf '{targets_payload}\\n' ;;\n"
        "  doctor) printf 'library_home_source=embedded\\n' ;;\n"
        "  check|explain) exit 0 ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n"
        "exit 0\n"
    )


def write_binary(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


# A launcher without a compiled-in Rust emitter: `faber check` refuses a package
# whose manifest declares the plugin-served `rust` target (E1746, exit 69), the
# way `scripta/verify-dev-kit` saw the edge build fail.
RUSTLESS_CHECK_STUB = (
    "  check) for pkg; do :; done; "
    "if grep -q 'target = \"rust\"' \"$pkg/faber.toml\" 2>/dev/null; then "
    "echo 'error[E1746]: target `rust` is not compiled into this faber build' >&2; exit 69; fi; "
    "exit 0 ;;\n"
)


def build_release_archive(
    root: Path,
    *,
    stub: str,
    version: str,
    triple: str = TRIPLE,
    binary_rel: str = "bin/faber",
    mode: int = 0o755,
) -> Path:
    staging = root / "staging"
    out = root / "out"
    binary_path = staging / binary_rel
    write_binary(binary_path, stub)
    binary_path.chmod(mode)
    res = subprocess.run(
        [
            sys.executable, str(PACKAGE_ARCHIVE),
            "--staging", str(staging),
            "--component", COMPONENT,
            "--version", version,
            "--triple", triple,
            "--out", str(out),
        ],
        check=False, capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"package-archive failed: {res.stdout}\n{res.stderr}")
    return out / f"{COMPONENT}-v{version}-{triple}.tar.gz"


class SmokeTestReleaseArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="smoke-test-"))
        self.mod = load_script()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def run_script(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            check=False, capture_output=True, text=True,
        )

    def test_requires_archive_or_download_into(self) -> None:
        res = self.run_script("--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("exactly one of --archive / --download-into", res.stderr)

    def test_rejects_both_archive_and_download_into(self) -> None:
        res = self.run_script(
            "--archive", str(self.root), "--download-into", str(self.root),
            "--version", VERSION, "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("exactly one of --archive / --download-into", res.stderr)

    def test_requires_version_and_triple(self) -> None:
        archive = self.root / ARCHIVE
        res = self.run_script("--archive", str(archive))
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        res = self.run_script("--archive", str(archive), "--version", VERSION)
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)

    def test_rejects_unknown_expect_fail_class(self) -> None:
        archive = self.root / "x.tar.gz"
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "nonsense",
        )
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)

    def test_rejects_missing_archive_file(self) -> None:
        missing = self.root / "does-not-exist.tar.gz"
        res = self.run_script("--archive", str(missing), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1)
        self.assertIn("archive not found", res.stderr)

    def test_write_hello_world_fixture(self) -> None:
        root = self.root / "hello"
        self.mod.write_hello_world(root)
        self.assertTrue((root / "faber.toml").is_file())
        self.assertTrue((root / "src" / "main.fab").is_file())
        faber_toml = (root / "faber.toml").read_text(encoding="utf-8")
        self.assertIn('name = "smoke-hello"', faber_toml)
        self.assertNotIn("[reader]", faber_toml)
        main_fab = (root / "src" / "main.fab").read_text(encoding="utf-8")
        self.assertIn('print "Salve, munde!"', main_fab)
        # The release launcher carries no Rust emitter: `faber check` refuses a
        # package declaring the plugin-served `rust` target (E1746), so the
        # fixture declares the compiled-in default target instead.
        self.assertIn('target = "clif"\n', faber_toml)
        self.assertNotIn("rust", faber_toml)

    def test_write_norma_consumer_fixture(self) -> None:
        root = self.mod.write_norma_consumer(self.root / "norma")
        manifest = (root / "faber.toml").read_text(encoding="utf-8")
        source = (root / "src" / "main.fab").read_text(encoding="utf-8")
        self.assertIn('[locale]\nlocale = "en"', manifest)
        self.assertIn('target = "clif"', manifest)
        case_path = SCRIPT.parent.parent / "corpus/behavior/release-archive-norma-consumer/main.fab"
        case = case_path.read_text(encoding="utf-8")
        self.assertEqual(source, case.split("+++ faber\n", 1)[1].split("\n+++ text stdout", 1)[0])
        smoke_manifest = tomllib.loads(manifest)
        case_manifest = tomllib.loads(case_path.with_name("faber.toml").read_text(encoding="utf-8"))
        self.assertEqual(smoke_manifest["build"], case_manifest["build"])
        self.assertEqual(smoke_manifest["locale"], case_manifest["locale"])
        self.assertEqual(smoke_manifest["package"], case_manifest["package"])
        self.assertEqual(smoke_manifest["paths"]["entry"], case_manifest["paths"]["entry"])
        for module in ("console", "text", "json"):
            self.assertIn(f'import from "norma:{module}"', source)
        for call in ("console.print(", "text.reverse(", "json.parse(", "json.stringify("):
            self.assertIn(call, source)

    def test_clean_env_is_minimal(self) -> None:
        work = self.root / "work"
        env = self.mod.clean_env(work)
        self.assertEqual(env["HOME"], str(work / "home"))
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        self.assertEqual(env["TMPDIR"], str(work / "tmp"))
        self.assertEqual(env["LC_ALL"], "C")
        self.assertEqual(sorted(env.keys()), ["HOME", "LC_ALL", "PATH", "TMPDIR"])

    def test_locate_binary_finds_flat_and_wrapped_layouts(self) -> None:
        prefix = self.root / "prefix"
        write_binary(prefix / "bin" / "faber", passing_stub(VERSION))
        self.assertEqual(self.mod.locate_binary(prefix), prefix / "bin" / "faber")

        wrapped = self.root / "wrapped"
        write_binary(wrapped / f"faber-v1.5.0-{TRIPLE}" / "faber", passing_stub(VERSION))
        self.assertIsNotNone(self.mod.locate_binary(wrapped))

    def test_wrong_version_archive(self) -> None:
        archive = build_release_archive(
            self.root, stub=passing_stub(WRONG_VERSION), version=VERSION
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "version-mismatch",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("negative proof GREEN", res.stdout)
        self.assertIn("version-mismatch", res.stdout)

    def test_missing_embedded_library_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace("library_home_source=embedded", "library_home_source=none")
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "pack-error",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("negative proof GREEN", res.stdout)

    def test_silent_runner_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace("printf 'Salve, munde!\\n'", ":")
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "codegen-error",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("negative proof GREEN", res.stdout)

    def test_run_lane_wrong_output_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace("printf 'Salve, munde!\\n'", "printf 'Vale!\\n'")
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "codegen-error",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("negative proof GREEN", res.stdout)

    def test_norma_jit_decline_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "*/norma) printf 'amor\\n{\"n\":42}\\n'",
            "*/norma) echo 'E0051: clif-jit declined' >&2; exit 1",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("codegen-error", res.stdout)
        self.assertIn("clif-jit declined", res.stdout)
        self.assertIn("exit status: 1", res.stdout)

    def test_norma_wrong_output_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "*/norma) printf 'amor\\n{\"n\":42}\\n'",
            "*/norma) echo warning >&2; printf 'wrong\\n{\"n\":42}\\n'",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("codegen-error", res.stdout)
        self.assertIn("norma-consumer", res.stdout)
        self.assertIn("exit status: 0", res.stdout)
        self.assertIn("wrong", res.stdout)
        self.assertIn("warning", res.stdout)

    def test_norma_nonzero_exit_with_expected_stdout_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "*/norma) printf 'amor\\n{\"n\":42}\\n'",
            "*/norma) printf 'amor\\n{\"n\":42}\\n'; exit 1",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("codegen-error", res.stdout)

    def test_norma_runs_in_clean_environment_with_default_engine(self) -> None:
        stub = passing_stub(VERSION).replace(
            "*/norma) printf",
            '*/norma) [ "$#" -eq 2 ] && [ "$PATH" = /usr/bin:/bin ] && '
            '[ "$HOME" = "$PWD/home" ] && [ "$TMPDIR" = "$PWD/tmp" ] && '
            '[ "$LC_ALL" = C ] || exit 1; printf',
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("RELEASABLE", res.stdout)

    def test_fhir_interface_rejects_a_file_at_the_printed_path(self) -> None:
        stub = passing_stub(VERSION).replace(
            FHIR_BUNDLE_STUB, 'mkdir -p "$4/target"; touch "$bundle"'
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "codegen-error",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("negative proof GREEN", res.stdout)
        self.assertIn("[FAIL] faber build --target fhir prints the target/faber-hir bundle directory", res.stdout)

    def test_release_archive_passes(self) -> None:
        archive = build_release_archive(
            self.root, stub=passing_stub(VERSION), version=VERSION
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[PASS] faber build --target fhir prints the target/faber-hir bundle directory", res.stdout)
        self.assertIn("RELEASABLE", res.stdout)

    def test_edge_binary_version_passes_and_rejects_plain_version(self) -> None:
        edge_version = f"{VERSION}+edge"
        edge_archive = build_release_archive(
            self.root / "edge", stub=passing_stub(edge_version), version=VERSION
        )
        res = self.run_script(
            "--archive", str(edge_archive),
            "--version", VERSION,
            "--binary-version", edge_version,
            "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn(f"faber --version first line is exactly 'faber {edge_version}'", res.stdout)
        self.assertIn("RELEASABLE", res.stdout)

        plain_archive = build_release_archive(
            self.root / "plain", stub=passing_stub(VERSION), version=VERSION
        )
        res_mismatch = self.run_script(
            "--archive", str(plain_archive),
            "--version", VERSION,
            "--binary-version", edge_version,
            "--triple", TRIPLE,
            "--expect-fail-class", "version-mismatch",
        )
        self.assertEqual(res_mismatch.returncode, 0, res_mismatch.stdout + res_mismatch.stderr)
        self.assertIn("negative proof GREEN", res_mismatch.stdout)

    def first_bare_check(self) -> tuple[list[str], dict[str, str], Path, Path]:
        """The first bare-binary assertion (`check --locale en <hello-world>`) against a
        launcher whose `check` refuses a `rust`-declaring package, as a release launcher
        without a Rust emitter does (E1746). Returns (command, env, cwd, hello root)."""
        binary = self.root / "bare" / "bin" / "faber"
        write_binary(binary, passing_stub(VERSION).replace("  check|explain) exit 0 ;;\n", RUSTLESS_CHECK_STUB))
        work = self.root / "work"
        (work / "tmp").mkdir(parents=True)
        env = self.mod.clean_env(work)
        label, cmd = self.mod.bare_binary_assertions(binary, work)[0]
        self.assertEqual(label, "bare binary: faber check --locale en <hello-world>")
        return cmd, env, work, work / "hello"

    def test_clif_hello_world_passes_a_launcher_without_a_rust_emitter(self) -> None:
        cmd, env, work, _ = self.first_bare_check()
        res = self.mod.run(cmd, env, work)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_rust_declaring_hello_world_is_refused_by_the_launcher_target_gate(self) -> None:
        # The gate stub is real: the same launcher refuses the fixture when it
        # declares the plugin-served `rust` target, so the clif declaration is
        # what keeps the suite green.
        cmd, env, work, hello = self.first_bare_check()
        manifest = hello / "faber.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace('target = "clif"', 'target = "rust"'),
            encoding="utf-8",
        )
        res = self.mod.run(cmd, env, work)
        self.assertEqual(res.returncode, 69, res.stdout + res.stderr)
        self.assertIn("error[E1746]: target `rust` is not compiled into this faber build", res.stderr)

    def _never_exec_stub(self, log: Path) -> str:
        return f'#!/bin/sh\necho executed >> "{log}"\nexit 1\n'

    def test_no_exec_passes_without_executing_binary(self) -> None:
        log = self.root / "exec.log"
        archive = build_release_archive(
            self.root / "posix", stub=self._never_exec_stub(log), version=VERSION
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE, "--no-exec",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn(
            "[PASS] archive binary faber present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("[PASS] archive layout: bin/faber", res.stdout)
        self.assertIn("RELEASABLE", res.stdout)
        self.assertFalse(log.exists(), "binary must not execute under --no-exec")

    def test_no_exec_windows_triple_passes_with_exe_and_non_exec_mode(self) -> None:
        log = self.root / "win-exec.log"
        win_triple = "x86_64-pc-windows-msvc"
        archive = build_release_archive(
            self.root / "win",
            stub=self._never_exec_stub(log),
            version=VERSION,
            triple=win_triple,
            binary_rel="bin/faber.exe",
            mode=0o644,
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", win_triple, "--no-exec",
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn(
            "[PASS] archive binary faber.exe present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("[PASS] archive layout: bin/faber.exe", res.stdout)
        self.assertIn("RELEASABLE", res.stdout)
        self.assertFalse(log.exists(), "binary must not execute under --no-exec")

    def test_no_exec_rejects_wrong_binary_name_for_windows_triple(self) -> None:
        win_triple = "x86_64-pc-windows-msvc"
        archive = build_release_archive(
            self.root / "win-wrong-name",
            stub=passing_stub(VERSION),
            version=VERSION,
            triple=win_triple,
            binary_rel="bin/faber",
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", win_triple, "--no-exec",
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(
            "[FAIL] archive binary faber.exe present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("name=faber", res.stdout)

    def test_no_exec_rejects_wrong_binary_name_for_posix_triple(self) -> None:
        archive = build_release_archive(
            self.root / "posix-wrong-name",
            stub=passing_stub(VERSION),
            version=VERSION,
            triple=TRIPLE,
            binary_rel="bin/faber.exe",
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE, "--no-exec",
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(
            "[FAIL] archive binary faber present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("name=faber.exe", res.stdout)

    def test_no_exec_rejects_non_executable_posix_binary(self) -> None:
        archive = build_release_archive(
            self.root / "nonexec",
            stub=passing_stub(VERSION),
            version=VERSION,
            mode=0o644,
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE, "--no-exec",
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(
            "[FAIL] archive binary faber present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("mode=0o644", res.stdout)

    def test_no_exec_rejects_zero_byte_binary(self) -> None:
        archive = build_release_archive(
            self.root / "empty",
            stub="",
            version=VERSION,
            mode=0o755,
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE, "--no-exec",
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(
            "[FAIL] archive binary faber present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("size=0", res.stdout)

    def test_no_exec_rejects_wrapped_layout_missing_bin_entry(self) -> None:
        archive = build_release_archive(
            self.root / "wrapped-layout",
            stub=passing_stub(VERSION),
            version=VERSION,
            binary_rel=f"faber-v{VERSION}-{TRIPLE}/bin/faber",
        )
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE, "--no-exec",
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(
            "[PASS] archive binary faber present, non-empty, and valid mode (exec deferred)",
            res.stdout,
        )
        self.assertIn("[FAIL] archive layout: bin/faber", res.stdout)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)

    def test_emitter_smoke_specs_match_in_process_emitters(self) -> None:
        self.assertEqual(
            tuple(sorted(self.mod.EMITTER_SMOKE_SPECS)),
            self.mod.IN_PROCESS_EMITTERS,
        )

    def test_unavailable_emitter_in_targets_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "fortran available=yes check=no build=no run=no package=no leaves=- note=stub plugin=in-process://faber-emit-fortran",
            "fortran available=no check=no build=no run=no package=no leaves=- note=external plugin unavailable: error[E1933] plugin=in-process://faber-emit-fortran",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class codegen-error)", res.stdout)
        self.assertIn("error[E1933]", res.stdout)

        neg = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "codegen-error",
        )
        self.assertEqual(neg.returncode, 0, neg.stdout + neg.stderr)
        self.assertIn("negative proof GREEN", neg.stdout)

    def test_missing_in_process_emitter_in_targets_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "\\nodin available=yes check=no build=no run=no package=no leaves=- note=stub plugin=in-process://faber-emit-odin",
            "",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("missing in-process targets: odin", res.stdout)

    def test_disk_plugin_instead_of_in_process_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "plugin=in-process://faber-emit-odin",
            "plugin=/tmp/faber-emit-odin",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class layout)", res.stdout)
        self.assertIn("targets not served in-process: odin", res.stdout)

    def test_emitter_shape_hash_refusal_is_rejected(self) -> None:
        stub = (
            passing_stub(VERSION)
            .replace(
                "    wasm) printf '\\000asm\\001\\000\\000\\000\\000' ;;\n",
                "    wasm) echo 'error: unsupported HIR shape hash' >&2; exit 65 ;;\n",
            )
            .replace(
                "    wgsl) printf '@compute @workgroup_size(1)\\nfn main() {}\\n' ;;\n",
                "    wgsl) echo 'error: unsupported HIR shape' >&2; exit 70 ;;\n",
            )
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class codegen-error)", res.stdout)
        self.assertIn("wasm: exit 65", res.stdout)
        self.assertIn("wgsl: exit 70", res.stdout)

    def test_binary_emitter_invalid_header_is_rejected(self) -> None:
        stub = passing_stub(VERSION).replace(
            "    wasm) printf '\\000asm\\001\\000\\000\\000\\000' ;;\n",
            "    wasm) printf 'not-a-wasm-module\\n' ;;\n",
        )
        archive = build_release_archive(self.root, stub=stub, version=VERSION)
        res = self.run_script("--archive", str(archive), "--version", VERSION, "--triple", TRIPLE)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("UNRELEASABLE:", res.stdout)
        self.assertIn("(class codegen-error)", res.stdout)
        self.assertIn("WebAssembly magic/version header", res.stdout)

        neg = self.run_script(
            "--archive", str(archive), "--version", VERSION, "--triple", TRIPLE,
            "--expect-fail-class", "codegen-error",
        )
        self.assertEqual(neg.returncode, 0, neg.stdout + neg.stderr)
        self.assertIn("negative proof GREEN", neg.stdout)


if __name__ == "__main__":
    unittest.main()
