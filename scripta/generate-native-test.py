#!/usr/bin/env python3
"""Fixture tests for scripta/generate-native and root bootstrap.toml."""

from __future__ import annotations

import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "scripta" / "generate-native"
BOOTSTRAP = ROOT / "bootstrap.toml"

EXPECTED_TRIPLES = (
    "aarch64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def make_stub_faber(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def make_tarball(
    archive_path: Path,
    member_name: str,
    payload: bytes,
    *,
    mode: int = 0o755,
) -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        info = tarfile.TarInfo(name=member_name)
        info.size = len(payload)
        info.mode = mode
        tf.addfile(info, io.BytesIO(payload))
    return hashlib.sha256(archive_path.read_bytes()).hexdigest()


def write_bootstrap(
    path: Path,
    *,
    archive: str,
    sha256: str,
    triple: str = "aarch64-apple-darwin",
    version: str = "1.42.0",
    commit: str = "ff5e57e0947cab893052ade09e45e78109beb7d0",
) -> None:
    path.write_text(
        f"""[stage0]
repo = "faberlang/releases"
release = "faber-edge"
version = "{version}"
commit = "{commit}"

[stage0.targets."{triple}"]
archive = "{archive}"
sha256 = "{sha256}"
""",
        encoding="utf-8",
    )


def make_crate(root: Path, name: str) -> Path:
    pkg = root / "native" / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "faber.toml").write_text('[build]\nkind = "lib"\n', encoding="utf-8")
    return pkg


class GenerateNativeTest(unittest.TestCase):
    def run_gen(
        self,
        *args: str,
        env_overrides: dict[str, str | None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("FABER_STAGE0", None)
        env.pop("FABER_STAGE0_CACHE_DIR", None)
        for key, value in (env_overrides or {}).items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        return subprocess.run(
            [sys.executable, str(GENERATE), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_repo_bootstrap_toml_valid(self) -> None:
        data = tomllib.loads(BOOTSTRAP.read_text(encoding="utf-8"))
        stage0 = data["stage0"]
        self.assertEqual(stage0["repo"], "faberlang/releases")
        self.assertEqual(stage0["release"], f"faber-v{stage0['version']}")
        self.assertEqual(stage0["version"], "1.42.0")
        self.assertRegex(stage0["commit"], COMMIT_RE)

        targets = stage0["targets"]
        self.assertEqual(set(targets.keys()), set(EXPECTED_TRIPLES))
        for triple in EXPECTED_TRIPLES:
            entry = targets[triple]
            self.assertEqual(entry["archive"], f"faber-v{stage0['version']}-{triple}.tar.gz")
            self.assertRegex(entry["sha256"], SHA256_RE)

    def test_invalid_or_missing_bootstrap_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            missing = root / "missing.toml"
            res = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(missing),
                "--cache-dir",
                str(root / "cache"),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("not found", res.stderr)

            bad_toml = root / "bad.toml"
            bad_toml.write_text("[stage0\nnot valid toml", encoding="utf-8")
            res = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bad_toml),
                "--cache-dir",
                str(root / "cache"),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("failed to parse", res.stderr)

            bad_sha = root / "bad-sha.toml"
            write_bootstrap(bad_sha, archive="faber-test.tar.gz", sha256="not-a-sha")
            res = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bad_sha),
                "--cache-dir",
                str(root / "cache"),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid sha256", res.stderr)

    def test_default_crates_includes_radix_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "radix-target")
            out = root / "out"
            stub = root / "faber"
            make_stub_faber(stub, "printf 'pub fn target() {}\\n'\n")
            res = self.run_gen(
                "--root",
                str(root),
                "--stage0",
                str(stub),
                "--out",
                str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("radix-target", res.stdout)
            self.assertEqual((out / "radix-target.rs").read_text(encoding="utf-8"), "pub fn target() {}\n")

    def test_empty_crate_list_exits_zero_without_download(self) -> None:
        import importlib.machinery
        import importlib.util
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        loader = importlib.machinery.SourceFileLoader("generate_native_mod", str(GENERATE))
        spec = importlib.util.spec_from_loader("generate_native_mod", loader)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(mod.DEFAULT_CRATES, ("radix-target",))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            missing_bootstrap = root / "nonexistent-bootstrap.toml"
            buf = io.StringIO()
            with patch.object(mod, "DEFAULT_CRATES", ()), redirect_stdout(buf):
                rc = mod.main(
                    [
                        "--root",
                        str(root),
                        "--bootstrap",
                        str(missing_bootstrap),
                        "--cache-dir",
                        str(cache),
                        "--download-base-url",
                        "file:///does-not-exist",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("nothing to do", buf.getvalue())
            self.assertFalse(cache.exists())

    def test_stage0_resolution_order_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            out = root / "out"
            cache = root / "cache"

            cli_bin = root / "cli-faber"
            env_bin = root / "env-faber"
            make_stub_faber(cli_bin, "printf 'pub fn from_cli() {}\\n'\n")
            make_stub_faber(env_bin, "printf 'pub fn from_env() {}\\n'\n")

            # Explicit --stage0 beats FABER_STAGE0.
            res = self.run_gen(
                "--root",
                str(root),
                "--stage0",
                str(cli_bin),
                "--out",
                str(out),
                "--cache-dir",
                str(cache),
                "alpha",
                env_overrides={"FABER_STAGE0": str(env_bin)},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((out / "alpha.rs").read_text(encoding="utf-8"), "pub fn from_cli() {}\n")

            # FABER_STAGE0 beats cache/download.
            res = self.run_gen(
                "--root",
                str(root),
                "--out",
                str(out),
                "--cache-dir",
                str(cache),
                "--bootstrap",
                str(root / "no-bootstrap.toml"),
                "alpha",
                env_overrides={"FABER_STAGE0": str(env_bin)},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((out / "alpha.rs").read_text(encoding="utf-8"), "pub fn from_env() {}\n")

            # Missing --stage0 fails clearly.
            res = self.run_gen(
                "--root",
                str(root),
                "--stage0",
                str(root / "missing-cli"),
                "--out",
                str(out),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("--stage0 not found", res.stderr)

            # Missing FABER_STAGE0 fails clearly.
            res = self.run_gen(
                "--root",
                str(root),
                "--out",
                str(out),
                "alpha",
                env_overrides={"FABER_STAGE0": str(root / "missing-env")},
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("FABER_STAGE0 not found", res.stderr)

    def test_download_verify_cache_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            dist = root / "dist"
            cache = root / "cache"
            out = root / "out"
            archive_name = "faber-1.42.0-aarch64-apple-darwin.tar.gz"
            archive_path = dist / archive_name
            stub_bytes = b"#!/bin/sh\nprintf 'pub fn from_cache() {}\\n'\n"
            digest = make_tarball(archive_path, "bin/faber", stub_bytes)

            bootstrap = root / "bootstrap.toml"
            write_bootstrap(bootstrap, archive=archive_name, sha256=digest)

            base_url = dist.as_uri()
            first = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bootstrap),
                "--cache-dir",
                str(cache),
                "--download-base-url",
                base_url,
                "--triple",
                "aarch64-apple-darwin",
                "--out",
                str(out),
                "alpha",
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("downloading Stage-0", first.stdout)
            self.assertEqual(
                (out / "alpha.rs").read_text(encoding="utf-8"),
                "pub fn from_cache() {}\n",
            )

            # Remove source archive to prove second invocation reuses cache without downloading.
            archive_path.unlink()
            second = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bootstrap),
                "--cache-dir",
                str(cache),
                "--download-base-url",
                base_url,
                "--triple",
                "aarch64-apple-darwin",
                "--out",
                str(out),
                "alpha",
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertNotIn("downloading Stage-0", second.stdout)
            self.assertIn("unchanged", second.stdout)

    def test_sha256_mismatch_fails_closed_without_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            dist = root / "dist"
            cache = root / "cache"
            out = root / "out"
            archive_name = "faber-1.42.0-aarch64-apple-darwin.tar.gz"
            make_tarball(dist / archive_name, "bin/faber", b"#!/bin/sh\necho bad\n")

            bootstrap = root / "bootstrap.toml"
            write_bootstrap(bootstrap, archive=archive_name, sha256="0" * 64)

            res = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bootstrap),
                "--cache-dir",
                str(cache),
                "--download-base-url",
                dist.as_uri(),
                "--triple",
                "aarch64-apple-darwin",
                "--out",
                str(out),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("SHA-256 mismatch", res.stderr)
            self.assertEqual(list(cache.rglob("faber")), [])
            self.assertEqual(list(cache.rglob("*.tar.gz")), [])

    def test_tar_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            dist = root / "dist"
            cache = root / "cache"
            archive_name = "faber-1.42.0-aarch64-apple-darwin.tar.gz"
            digest = make_tarball(dist / archive_name, "../evil", b"nope")

            bootstrap = root / "bootstrap.toml"
            write_bootstrap(bootstrap, archive=archive_name, sha256=digest)

            res = self.run_gen(
                "--root",
                str(root),
                "--bootstrap",
                str(bootstrap),
                "--cache-dir",
                str(cache),
                "--download-base-url",
                dist.as_uri(),
                "--triple",
                "aarch64-apple-darwin",
                "--out",
                str(root / "out"),
                "alpha",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("traversal", res.stderr)
            self.assertFalse((root / "evil").exists())

    def test_write_if_changed_preserves_mtime_and_rewrites_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            out = root / "out"
            dest = out / "alpha.rs"
            stub = root / "faber"
            make_stub_faber(
                stub,
                'if [ -n "${EMIT_OUT:-}" ]; then printf \'%s\\n\' "$EMIT_OUT"; else printf \'pub fn v1() {}\\n\'; fi\n',
            )

            first = self.run_gen("--root", str(root), "--stage0", str(stub), "--out", str(out), "alpha")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("wrote", first.stdout)

            sentinel_ns = 1_700_000_000_000_000_000
            os.utime(dest, ns=(sentinel_ns, sentinel_ns))

            second = self.run_gen("--root", str(root), "--stage0", str(stub), "--out", str(out), "alpha")
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIn("unchanged", second.stdout)
            self.assertEqual(dest.stat().st_mtime_ns, sentinel_ns)

            third = self.run_gen(
                "--root",
                str(root),
                "--stage0",
                str(stub),
                "--out",
                str(out),
                "alpha",
                env_overrides={"EMIT_OUT": "pub fn v2() {}"},
            )
            self.assertEqual(third.returncode, 0, third.stderr)
            self.assertIn("wrote", third.stdout)
            self.assertEqual(dest.read_text(encoding="utf-8"), "pub fn v2() {}\n")
            self.assertNotEqual(dest.stat().st_mtime_ns, sentinel_ns)

    def test_check_mode_matches_drifts_and_never_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_crate(root, "alpha")
            out = root / "out"
            dest = out / "alpha.rs"
            stub = root / "faber"
            make_stub_faber(
                stub,
                'if [ -n "${EMIT_OUT:-}" ]; then printf \'%s\\n\' "$EMIT_OUT"; else printf \'pub fn fixed() {}\\n\'; fi\n',
            )

            # Missing output file (and missing output directory): exits 1 without creating anything.
            missing = self.run_gen(
                "--root", str(root), "--stage0", str(stub), "--out", str(out), "--check", "alpha"
            )
            self.assertEqual(missing.returncode, 1)
            self.assertIn("missing generated file", missing.stdout)
            self.assertFalse(out.exists())

            # Generate baseline file.
            gen = self.run_gen("--root", str(root), "--stage0", str(stub), "--out", str(out), "alpha")
            self.assertEqual(gen.returncode, 0, gen.stderr)

            sentinel_ns = 1_700_000_000_000_000_000
            os.utime(dest, ns=(sentinel_ns, sentinel_ns))

            # Matching check exits 0 and does not touch mtime.
            ok = self.run_gen(
                "--root", str(root), "--stage0", str(stub), "--out", str(out), "--check", "alpha"
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(dest.stat().st_mtime_ns, sentinel_ns)

            # Drifted check exits 1, reports diff, and leaves file untouched.
            drift = self.run_gen(
                "--root",
                str(root),
                "--stage0",
                str(stub),
                "--out",
                str(out),
                "--check",
                "alpha",
                env_overrides={"EMIT_OUT": "pub fn drifted() {}"},
            )
            self.assertEqual(drift.returncode, 1)
            self.assertIn("drifted", drift.stdout)
            self.assertIn("+pub fn drifted() {}", drift.stdout)
            self.assertEqual(dest.read_text(encoding="utf-8"), "pub fn fixed() {}\n")
            self.assertEqual(dest.stat().st_mtime_ns, sentinel_ns)


if __name__ == "__main__":
    unittest.main()
