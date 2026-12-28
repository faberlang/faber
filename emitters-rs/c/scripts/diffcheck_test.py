#!/usr/bin/env python3
"""Exercise C differential-check selection and pass criteria with a fake toolchain.

No source is compiled or executed by these tests: the compiler, emitter, runner,
and generated binaries are stand-ins that expose the harness's control flow.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent.parent
MOCK_BINARY = r'''#!/usr/bin/env python3
import os
import sys
for flag, message in {
    "--invalid-regex-find": "regex syntax error",
    "--invalid-regex-split": "regex syntax error",
    "--nul-char-text": "text character contains NUL",
    "--decimal-align-overflow": "integer overflow",
    "--decimal-power-overflow": "integer overflow",
}.items():
    if flag in sys.argv:
        print("error: " + message, file=sys.stderr)
        sys.exit(70)
if "--trap-class" in sys.argv:
    class_index = sys.argv.index("--trap-class")
    status = int(sys.argv[class_index + 1])
    print("error: runtime class test", file=sys.stderr)
    sys.exit(status)
if "--overflow-capacity" in sys.argv:
    print("error: collection allocation size overflow", file=sys.stderr)
    sys.exit(70)
print("ok")
sys.exit(0 if RUNTIME else int(os.environ.get("MOCK_BIN_EXIT", "0")))
'''
MOCK_TOOL = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["MOCK_LOG"], "a") as log:
    log.write(json.dumps([name, *args]) + "\n")
if name == "cargo":
    sys.exit(0)
if name == "faber-full":
    if args[0] == "emit":
        print("/* fake translation unit */")
    else:
        print("ok")
        sys.exit(int(os.environ.get("MOCK_RUN_EXIT", "0")))
    sys.exit(0)
if "--version" in args:
    print("fake C compiler")
    sys.exit(0)
if "-fsyntax-only" in args:
    sys.exit(0)
output = Path(args[args.index("-o") + 1])
is_runtime = output.name == "faber_test"
output.write_text(__MOCK_BINARY__.replace("RUNTIME", repr(is_runtime)))
output.chmod(0o755)
'''.replace("__MOCK_BINARY__", repr(MOCK_BINARY))


class DiffcheckTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.here = self.root / "emitters-rs/c"
        (self.here / "scripts").mkdir(parents=True)
        (self.here / "reference-tests/integration/fixtures/run").mkdir(parents=True)
        self.script = self.here / "scripts/diffcheck"
        shutil.copyfile(HERE / "scripts/diffcheck", self.script)
        scripta = self.root / "scripta"
        scripta.mkdir()
        for name in ("fab-section", "fab_sections.py"):
            shutil.copyfile(HERE.parents[1] / "scripta" / name, scripta / name)
        (scripta / "fab-section").chmod(0o755)
        self.manifest = self.here / "reference-tests/integration/genus-list-corpus.txt"
        shutil.copyfile(HERE / "reference-tests/integration/genus-list-corpus.txt", self.manifest)
        self.sources = [
            line for line in self.manifest.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for relative in self.sources:
            source = self.root / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("+++ text stdout\nok\n\n+++ faber\nprint 1\n")
        (self.here / "reference-tests/integration/fixtures/run/genus_list_storage.fab").touch()
        tools = self.root / "tools"
        tools.mkdir()
        for name in ["cc", "cargo"]:
            tool = tools / name
            tool.write_text(MOCK_TOOL)
            tool.chmod(0o755)
        faber = self.root / "target/debug/faber-full"
        faber.parent.mkdir(parents=True)
        faber.write_text(MOCK_TOOL)
        faber.chmod(0o755)
        self.log = self.root / "calls.jsonl"
        self.env = dict(os.environ, FABER_FULL_BIN=str(faber), CC=str(tools / "cc"), MOCK_LOG=str(self.log), TMPDIR=str(self.root))
        self.env["PATH"] = str(tools) + os.pathsep + os.environ["PATH"]

    def run_diffcheck(self, *args, **env):
        return subprocess.run(
            ["bash", str(self.script), *args], cwd=self.root,
            env=dict(self.env, **env), capture_output=True, text=True, timeout=15,
        )

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_focused_selection_uses_strict_flags_and_all_pass_sources(self):
        result = self.run_diffcheck("--genus-lists", CFLAGS="-not-strict")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("diffcheck: 7 matched, 0 differ", result.stdout)
        calls = self.calls()
        emitted = {call[-1] for call in calls if call[:2] == ["faber-full", "emit"]}
        expected = {str(self.root / relative) for relative in self.sources}
        expected.add(str(self.here / "reference-tests/integration/fixtures/run/genus_list_storage.fab"))
        self.assertEqual(emitted, expected)
        ran = {call[-1] for call in calls if call[:2] == ["faber-full", "run"]}
        self.assertEqual(ran, expected)
        for call in calls:
            if call[0] == "cc" and "--version" not in call:
                for flag in ["-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror",
                             "-fsanitize=undefined,address", "-fno-sanitize-recover=all"]:
                    self.assertIn(flag, call)
                self.assertNotIn("-not-strict", call)

    def test_default_selection_includes_the_corpus_pass_subset(self):
        result = self.run_diffcheck()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("diffcheck: 7 matched, 0 differ", result.stdout)

    def test_missing_source_fails_before_toolchain_lookup(self):
        (self.root / self.sources[-1]).unlink()
        result = self.run_diffcheck("--genus-lists")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing run source", result.stderr)
        self.assertFalse(self.log.exists())

    def test_empty_manifest_fails_before_toolchain_lookup(self):
        self.manifest.write_text("# no sources\n")
        result = self.run_diffcheck("--genus-lists")
        self.assertEqual(result.returncode, 1)
        self.assertIn("empty genus-list corpus manifest", result.stderr)
        self.assertFalse(self.log.exists())

    def test_matching_nonzero_exits_do_not_satisfy_corpus_passes(self):
        result = self.run_diffcheck("--genus-lists", MOCK_RUN_EXIT="1", MOCK_BIN_EXIT="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("diffcheck: 1 matched, 6 differ", result.stdout)

    def test_matching_output_must_also_match_the_corpus_golden(self):
        (self.root / self.sources[0]).write_text("+++ text stdout\ndifferent\n\n+++ faber\nprint 1\n")
        result = self.run_diffcheck("--genus-lists")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("diffcheck: 6 matched, 1 differ", result.stdout)

    def test_focused_selection_rejects_extra_arguments(self):
        result = self.run_diffcheck("--genus-lists", "ignored.fab")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
