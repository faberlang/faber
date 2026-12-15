import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = load("check-emitters")
planner = load("plan-emitters")


class EmitterTests(unittest.TestCase):
    def test_picks_highest_stable_version_per_plugin(self):
        rows = [dict(tag_name=f"faber-emit-rust-v{v}", draft=False, prerelease=False, assets=[])
                for v in ("1.9.0", "1.10.0", "2.0.0-rc1", "2.0.0")]
        rows[-1]["draft"] = True
        with patch.object(planner.subprocess, "check_output", return_value=json.dumps([rows])):
            self.assertEqual([row["tag_name"] for row in planner.releases()["rust"]],
                             [rows[1]["tag_name"], rows[0]["tag_name"]])

    def test_new_workspace_member_and_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "faber.toml").write_text('[workspace]\nmembers=["demo"]')
            member = root / "demo"
            member.mkdir()
            (member / "faber.toml").write_text('[paths]\nsource="src"\nentry="entry.fab"')
            (member / "edge-probe.json").write_text('{"tier":"experimental"}')
            def inventory(published):
                return planner.plan(root, "a"*40, published, ["faberlang/faber-emit-ts"], lambda _: None)
            initial = inventory({})
            self.assertEqual(initial["typescript"]["kind"], "builtin")
            self.assertEqual(initial["demo"]["tier"], "experimental")
            self.assertEqual(initial["demo"]["entry"], "demo/src/entry.fab")
            self.assertEqual(initial["rust"]["kind"], "missing")
            moved = inventory({"ts": [dict(tag_name="faber-emit-ts-v1.0.0")]})
            self.assertEqual(moved["typescript"]["tier"], "stable")
            self.assertEqual(moved["typescript"]["owner"], "faberlang/faber-emit-ts")
            self.assertEqual(moved["typescript"]["kind"], "release")

    def test_release_does_not_shadow_public_workspace_provider(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "faber.toml").write_text('[workspace]\nmembers=["python", "isa"]')
            for name in ("python", "isa"):
                (root / name).mkdir()
                (root / name / "faber.toml").write_text('[paths]\nsource="src"\nentry="main.fab"')
            releases = {"python": [dict(tag_name="faber-emit-python-v1.0.0")]}
            rows = planner.plan(root, "a"*40, releases, ["faberlang/faber-emit-isa"], lambda _: {})
            self.assertEqual(rows["python"]["kind"], "release")
            self.assertEqual(rows["python"]["tier"], "stable")
            self.assertEqual(rows["workspace-python"]["kind"], "workspace")
            self.assertEqual(rows["workspace-python"]["tag"], "a"*40)
            self.assertEqual(rows["workspace-python"]["name"], "python")
            self.assertEqual(rows["isa"]["kind"], "workspace")

    def test_metal_requires_a_release_or_workspace_route(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "faber.toml").write_text('[workspace]\nmembers=[]')
            repo = "faberlang/faber-emit-metal"
            for repos in ([], [repo]):
                item = planner.plan(root, "a" * 40, {}, repos, lambda _: None)["metal"]
                self.assertEqual(item["kind"], "missing")
                self.assertEqual(item["error"], "required emitter missing from inventory")
            release = dict(tag_name="faber-emit-metal-v1.0.0")
            item = planner.plan(root, "a" * 40, {"metal": [release]}, [repo], lambda _: None)["metal"]
            self.assertEqual(item["kind"], "release")
            self.assertEqual(item["owner"], repo)
            self.assertEqual(item["source"], planner.KERNEL)
            self.assertEqual(item["contains"], "kernel void ")
            self.assertEqual(item["tier"], "stable")

    def test_probe_selects_newest_schema_compatible_release(self):
        releases = [dict(tag_name=f"faber-emit-rust-v1.{i}.0") for i in (3, 2, 1)]
        item = dict(name="rust", kind="release", tier="stable", owner="faberlang/faber-emit-rust",
                    tag=releases[0]["tag_name"], releases=releases)
        mismatch = (
            "library failed: faber library: plugin expects hir schema version 158, "
            "this faber emits 161 on the single-input route; upgrade `faber-emit-rust` "
            "to a version compatible with HIR schema 161 (for managed installations, "
            "try `faber library update faber-emit-rust`)"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "plan.json").write_text(json.dumps({"rust": item}))
            def probe(_faber, _triple, candidate, _workspace):
                if candidate["release"] == releases[0]:
                    raise ValueError(mismatch)
            with patch.object(mod, "probe", side_effect=probe) as mock:
                result = mod.check("faber", "a" * 40, "test", root)["checks"]["rust"]
            self.assertTrue(result["passed"])
            self.assertEqual(result["tag"], releases[1]["tag_name"])
            self.assertEqual(mock.call_count, 2)
            def fallback_smoke_failure(_faber, _triple, candidate, _workspace):
                if candidate["release"] == releases[0]:
                    raise ValueError(mismatch)
                raise ValueError("missing expected rust output")
            with patch.object(mod, "probe", side_effect=fallback_smoke_failure) as mock:
                result = mod.check("faber", "a" * 40, "test", root)["checks"]["rust"]
            self.assertFalse(result["passed"])
            self.assertEqual(result["tag"], releases[1]["tag_name"])
            self.assertEqual(mock.call_count, 2)
            with patch.object(mod, "probe", side_effect=ValueError("missing expected rust output")) as mock:
                result = mod.check("faber", "a" * 40, "test", root)["checks"]["rust"]
            self.assertFalse(result["passed"])
            self.assertEqual(result["tag"], releases[0]["tag_name"])
            self.assertEqual(mock.call_count, 1)
            with patch.object(mod, "probe", side_effect=ValueError(mismatch)):
                result = mod.check("faber", "a" * 40, "test", root)["checks"]["rust"]
            self.assertFalse(result["passed"])
            self.assertEqual(result["tag"], releases[0]["tag_name"])
            self.assertIn("no compatible release", result["error"])
            (root / "plan.json").write_text(json.dumps({"rust": dict(item, releases=[])}))
            result = mod.check("faber", "a" * 40, "test", root)["checks"]["rust"]
            self.assertFalse(result["passed"])
            self.assertEqual(result["error"], "no compatible release")

    def test_checksum_rejected_before_extraction(self):
        row = dict(tag_name="faber-emit-rust-v1.0.0", assets=[dict(
            name="faber-emit-rust-v1.0.0-test.tar.gz", digest="sha256:" + hashlib.sha256(b"x").hexdigest())])
        with patch.object(mod, "download", return_value=b"wrong"), self.assertRaisesRegex(ValueError, "SHA-256"):
            mod.install_binary(row, "test", "faber-emit-rust", Path("."))

    def test_plugin_must_be_called_even_if_builtin_would_pass(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            binary = root / "faber"
            binary.write_text("""#!/bin/sh
set -eu
test -z "${GH_TOKEN:-}"
test "$HOME" = "$PWD"
echo 'fn main() {}'
""")
            binary.chmod(0o700)
            item = dict(name="ts", kind="workspace", source="main { }", entry="test.fab", contains="fn main")
            with self.assertRaisesRegex(ValueError, "not called"):
                mod.probe(binary, "test", item, root)
            mod.probe(binary, "test", dict(item, kind="builtin"), root)


if __name__ == "__main__":
    unittest.main()
