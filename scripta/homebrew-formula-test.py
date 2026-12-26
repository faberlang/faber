#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for scripta/homebrew-formula: checksum files in, one formula out."""

import importlib.machinery
import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("homebrew-formula")
MAC = "a" * 64
LINUX = "b" * 64


def load_script():
    loader = importlib.machinery.SourceFileLoader("homebrew_formula", str(SCRIPT))
    spec = importlib.util.spec_from_loader("homebrew_formula", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


hf = load_script()


def write_checksums(directory, version, entries):
    for triple, digest in entries.items():
        name = f"faber-v{version}-{triple}.tar.gz"
        (Path(directory) / f"{name}.sha256").write_text(f"{digest}  {name}\n")


class HomebrewFormulaTest(unittest.TestCase):
    def test_published_triples_become_branches_in_platform_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.20.0", {
                "x86_64-unknown-linux-gnu": LINUX,
                "aarch64-apple-darwin": MAC,
            })
            text = hf.formula("1.20.0", hf.read_checksums("1.20.0", tmp))
        self.assertIn('version "1.20.0"', text)
        mac = text.index("if OS.mac? && Hardware::CPU.arm?")
        linux = text.index("elsif OS.linux? && Hardware::CPU.intel?")
        self.assertLess(mac, linux)
        self.assertIn(
            "faber-v1.20.0/faber-v1.20.0-aarch64-apple-darwin.tar.gz", text)
        self.assertIn(f'sha256 "{MAC}"', text)
        self.assertIn(f'sha256 "{LINUX}"', text)
        self.assertIn("aarch64-apple-darwin, x86_64-unknown-linux-gnu", text)

    def test_other_versions_in_the_directory_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.20.0", {"aarch64-apple-darwin": MAC})
            write_checksums(tmp, "1.19.1", {"x86_64-unknown-linux-gnu": LINUX})
            found = hf.read_checksums("1.20.0", tmp)
        self.assertEqual(found, {"aarch64-apple-darwin": MAC})

    def test_unknown_triple_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.20.0", {"riscv64gc-unknown-linux-gnu": MAC})
            with self.assertRaisesRegex(ValueError, "no Homebrew platform"):
                hf.read_checksums("1.20.0", tmp)

    def test_windows_triples_are_skipped_by_homebrew_formula(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.39.0", {
                "aarch64-apple-darwin": MAC,
                "x86_64-unknown-linux-gnu": LINUX,
                "x86_64-pc-windows-msvc": "e" * 64,
            })
            found = hf.read_checksums("1.39.0", tmp)
        self.assertEqual(
            found,
            {
                "aarch64-apple-darwin": MAC,
                "x86_64-unknown-linux-gnu": LINUX,
            },
        )

    def test_missing_checksums_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "no faber-v1.20.0"):
                hf.read_checksums("1.20.0", tmp)

    def test_malformed_digest_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.20.0", {"aarch64-apple-darwin": "not-a-digest"})
            with self.assertRaisesRegex(ValueError, "not a sha256"):
                hf.read_checksums("1.20.0", tmp)

    def test_device_runtime_resource_included_when_checksums_given(self):
        dev_mac = "c" * 64
        dev_linux = "d" * 64
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.38.0", {
                "aarch64-apple-darwin": MAC,
                "x86_64-unknown-linux-gnu": LINUX,
            })
            for triple, digest in [
                ("aarch64-apple-darwin", dev_mac),
                ("x86_64-unknown-linux-gnu", dev_linux),
            ]:
                name = f"faber-device-runtime-v1.38.0-{triple}.tar.gz"
                (Path(tmp) / f"{name}.sha256").write_text(f"{digest}  {name}\n")
            text = hf.formula(
                "1.38.0",
                hf.read_checksums("1.38.0", tmp),
                "1.38.0",
                hf.read_checksums("1.38.0", tmp, component="faber-device-runtime"),
            )
        self.assertIn('resource "faber-device-runtime" do', text)
        self.assertIn(
            "faber-device-runtime-v1.38.0/faber-device-runtime-v1.38.0-aarch64-apple-darwin.tar.gz",
            text,
        )
        self.assertIn(f'sha256 "{dev_mac}"', text)
        self.assertIn(f'sha256 "{dev_linux}"', text)
        self.assertIn('resource("faber-device-runtime").stage do', text)
        self.assertIn('(prefix/"devices").install', text)
        self.assertIn('bin.install launcher => "faber-full"', text)
        self.assertIn('bin.install_symlink "faber-full" => "faber"', text)
        self.assertIn('bin.install_symlink "faber" => "fsh"', text)

    def test_metal_emitter_resource_included_on_macos_only_when_given(self):
        metal_mac = "f" * 64
        with tempfile.TemporaryDirectory() as tmp:
            write_checksums(tmp, "1.38.0", {
                "aarch64-apple-darwin": MAC,
                "x86_64-unknown-linux-gnu": LINUX,
            })
            metal_name = "faber-emit-metal-v1.38.0-aarch64-apple-darwin.tar.gz"
            (Path(tmp) / f"{metal_name}.sha256").write_text(f"{metal_mac}  {metal_name}\n")
            text = hf.formula(
                "1.38.0",
                hf.read_checksums("1.38.0", tmp),
                metal_version="1.38.0",
                metal_checksums=hf.read_checksums("1.38.0", tmp, component="faber-emit-metal"),
            )
        self.assertIn('resource "faber-emit-metal" do', text)
        self.assertIn(f'sha256 "{metal_mac}"', text)
        self.assertIn('(prefix/"emitters").install', text)
        # Linux branch must not carry a Metal resource.
        linux_branch = text[text.index("elsif OS.linux?"):text.index("else\n")]
        self.assertNotIn("faber-emit-metal", linux_branch)


if __name__ == "__main__":
    unittest.main()
