#!/usr/bin/env python3
"""Fixture tests for scripta/verify-dev-kit.

Runs the clean-room verification in-process against a stub launcher that
stands for a release launcher without a Rust emitter: `faber check` refuses a
package declaring the plugin-served `rust` target (E1746, exit 69) and
`faber build` has no `faber-emit-rust` to dispatch to. That is the launcher
`scripta/locked-release-build` ships, so the verification must pass against it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import shutil
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("verify-dev-kit")
VERSION = "1.35.0"


def load_script():
    loader = importlib.machinery.SourceFileLoader("verify_dev_kit_mod", str(SCRIPT))
    spec = importlib.util.spec_from_loader("verify_dev_kit_mod", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def launcher_stub(log: Path) -> str:
    """A launcher without a Rust emitter that records every subcommand it sees."""
    return (
        "#!/bin/sh\n"
        f'echo "$1" >> "{log}"\n'
        'case "$1" in\n'
        f'  --version) echo "faber {VERSION}" ;;\n'
        "  explain)\n"
        '    if [ "$4" = "zz" ]; then\n'
        "      echo \"error: failed to load reader locale 'zz'\" >&2\n"
        "      echo 'next action: install the locale pack' >&2\n"
        "      exit 69\n"
        "    fi\n"
        '    echo "explained $2" ;;\n'
        "  check)\n"
        '''    if grep -q 'target = .rust.' "$2/faber.toml" 2>/dev/null; then\n'''
        "      echo 'error[E1746]: target `rust` is not compiled into this faber build' >&2\n"
        "      exit 69\n"
        "    fi\n"
        '    echo "ok: $2" >&2 ;;\n'
        "  build)\n"
        "    echo \"error: unknown target \\`rust\\`: no executable \\`faber-emit-rust\\` "
        "in ~/.faber/emitters or PATH\" >&2\n"
        "    exit 1 ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
        "exit 0\n"
    )


def manifest_text(launcher: Path) -> str:
    digest = hashlib.sha256(launcher.read_bytes()).hexdigest()
    return (
        "pinnedInputs:\n"
        "  packs:\n"
        "    - name: launcher\n"
        "      component: faber\n"
        f'      version: "{VERSION}"\n'
        f"      digest: sha256:{digest}\n"
    )


class VerifyDevKitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="verify-dev-kit-test-"))
        self.mod = load_script()
        self.log = self.root / "stub.log"
        self.payload = self.root / "payload"
        self.launcher = self.payload / "bin" / "faber"
        self.launcher.parent.mkdir(parents=True)
        self.launcher.write_text(launcher_stub(self.log), encoding="utf-8")
        self.launcher.chmod(0o755)
        self.manifest = self.root / "release-manifest.yaml"

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def verify(self) -> tuple[int, str]:
        """Run the verification on the stub payload; return its exit status and output."""
        text = manifest_text(self.launcher)
        self.manifest.write_text(text, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = self.mod.verify(
                argparse.Namespace(manifest=self.manifest, version=VERSION),
                self.payload,
                text,
                self.root / "work",
            )
        return status, out.getvalue()

    def subcommands(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()

    def test_minimal_package_declares_the_target_and_reader_locale(self) -> None:
        root = self.root / "la"
        self.mod.write_minimal_package(root, name="pkg-la", reader_locale="la", target="clif")
        manifest = (root / "faber.toml").read_text(encoding="utf-8")
        self.assertIn("[build]\ntarget = 'clif'\nkind = \"bin\"\n", manifest)
        self.assertNotIn("rust", manifest)
        self.assertIn("[reader]\nlocale = 'la'\n", manifest)
        self.assertEqual((root / "src" / "main.fab").read_text(encoding="utf-8"), 'nota "Salve, munde!"\n')

        plain = self.root / "plain"
        self.mod.write_minimal_package(plain, name="pkg-plain", reader_locale=None, target="clif")
        manifest = (plain / "faber.toml").read_text(encoding="utf-8")
        self.assertNotIn("[reader]", manifest)
        self.assertEqual(
            (plain / "src" / "main.fab").read_text(encoding="utf-8"), 'print "Salve, munde!"\n'
        )

    def test_verify_passes_against_a_launcher_without_a_rust_emitter(self) -> None:
        status, out = self.verify()
        self.assertEqual(status, 0, out)
        self.assertIn('[PASS] [reader] locale = "la" package check', out)
        self.assertIn("[PASS] launcher digest matches manifest", out)
        self.assertIn("[PASS] tampered launcher detected by digest mismatch", out)
        self.assertIn("[PASS] unknown reader locale fails closed with next action", out)
        self.assertIn("verify PASSED", out)
        # The launcher is never asked to build: the kit ships no Rust emitter.
        self.assertNotIn("build", self.subcommands())
        self.assertIn("check", self.subcommands())

    def test_reader_locale_package_declaring_rust_fails_the_verification(self) -> None:
        # The stub gate is real: with the pre-fix fixture (a `rust`-declaring
        # package) the same launcher refuses the check, and the verification
        # reports the edge build's failure instead of passing.
        write_minimal_package = self.mod.write_minimal_package

        def write_rust_package(root: Path, **kwargs) -> None:
            kwargs["target"] = "rust"
            write_minimal_package(root, **kwargs)

        self.mod.write_minimal_package = write_rust_package
        status, out = self.verify()
        self.assertEqual(status, 1, out)
        self.assertIn('[FAIL] [reader] locale = "la" package check', out)
        self.assertIn("error[E1746]: target `rust` is not compiled into this faber build", out)
        self.assertIn("verify FAILED (1 failing check(s))", out)


if __name__ == "__main__":
    unittest.main()
