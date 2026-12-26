#!/usr/bin/env python3
"""Static checks for the release guide's fenced-example contract."""

import runpy
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = runpy.run_path(str(ROOT / "scripta/check-skill-examples"))


class ReleaseSkillExamples(unittest.TestCase):
    def test_all_embedded_writing_examples_must_pass(self):
        guide = (ROOT / "skills/release/faber/SKILL.md").read_text(encoding="utf-8")
        blocks = CHECKER["extract_blocks"](guide)
        self.assertTrue(blocks)
        for block in blocks:
            contract = CHECKER["contract_for"](block.info)
            self.assertTrue(contract.valid and contract.ok and not contract.skipped, block.info)
        hello = (ROOT / "skills/release/faber/hello.fab").read_text(encoding="utf-8")
        self.assertEqual(blocks[0].source, hello)

    def test_guide_uses_installed_resources(self):
        guide = (ROOT / "skills/release/faber/SKILL.md").read_text(encoding="utf-8")
        for command in ("faber corpus search", "faber corpus show", "faber explain", "faber check"):
            self.assertIn(command, guide)
        for checkout_path in ("grammar/EBNF.md", "corpus/reference/", "faberlang/SKILL.md"):
            self.assertNotIn(checkout_path, guide)
        self.assertNotIn("binaries go stale", guide)

    def test_parser_finds_indented_and_tilde_fences(self):
        text = "  ~~~fab fragment\nmain {}\n  ~~~\n```fab reject=E0679\nmain {}\n```\n"
        blocks = CHECKER["extract_blocks"](text)
        self.assertEqual(len(blocks), 2)
        self.assertTrue(CHECKER["contract_for"](blocks[0].info).skipped)
        self.assertFalse(CHECKER["contract_for"](blocks[1].info).ok)

    def _make_stub_faber(
        self,
        root: Path,
        log_path: Path,
        fail_test: bool = False,
        fail_run: bool = False,
        run_stdout: str = "",
    ) -> Path:
        stub = root / "fake-faber"
        script = (
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            f"log = pathlib.Path({str(log_path)!r})\n"
            "cmd, target = sys.argv[1], sys.argv[2]\n"
            "target_path = pathlib.Path(target)\n"
            "sibling = target_path.parent / 'lib.fab'\n"
            "sibling_text = sibling.read_text() if sibling.exists() else ''\n"
            "target_text = target_path.read_text() if target_path.exists() else ''\n"
            "with log.open('a', encoding='utf-8') as f:\n"
            "    f.write(f'{cmd}:{target_path.name}:{sibling_text.strip()}\\n')\n"
            f"if cmd == 'test' and ({fail_test!r} or 'BROKEN' in sibling_text or 'FAIL_THIS' in target_text):\n"
            "    print('error: test failed', file=sys.stderr)\n"
            "    sys.exit(65)\n"
            "if cmd == 'run':\n"
            f"    if {fail_run!r} or 'BROKEN' in sibling_text or 'FAIL_RUN' in target_text:\n"
            "        print('error: runtime trap', file=sys.stderr)\n"
            "        sys.exit(70)\n"
            f"    sys.stdout.write({run_stdout!r})\n"
        )
        stub.write_text(script, encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
        return stub

    def test_ordinary_block_does_not_invoke_faber_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text("```fab\nmain {}\n```\n", encoding="utf-8")
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage")
            self.assertEqual((checked, failed), (1, 0))
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].startswith("check:"))

    def test_faber_test_section_and_proba_trigger_and_propagate_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab file=src/a.fab\n+++ faber\nmain {}\n+++ faber test\ntest \"t\" {}\n```\n"
                "```fab file=src/b.proba\ntest \"p\" {}\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage-ok")
            self.assertEqual((checked, failed), (2, 0))
            calls = [line.split(":")[0] for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls, ["check", "check", "test", "test"])

            fail_log = tmp_path / "fail.log"
            fail_stub = self._make_stub_faber(tmp_path, fail_log, fail_test=True)
            checked, failed = CHECKER["check_file"](str(fail_stub), md, tmp_path / "stage-fail")
            self.assertEqual((checked, failed), (2, 2))

    def test_sibling_edits_after_test_block_are_tested_after_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab file=src/t.proba\ntest \"uses lib\" {}\n```\n"
                "```fab file=src/lib.fab\n# BROKEN\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage")
            self.assertEqual((checked, failed), (2, 1))

    def test_fab_run_contract_checks_execution_and_stdout(self):
        self.assertTrue(CHECKER["contract_for"]("fab run").run)
        self.assertFalse(CHECKER["contract_for"]("fab run reject=E1038").valid)
        self.assertFalse(CHECKER["contract_for"]("fab run fragment").valid)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log, run_stdout="10\n6\n2\n")
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab run\n+++ faber\nmain {}\n\n+++ text stdout\n10\n6\n2\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage-ok")
            self.assertEqual((checked, failed), (1, 0))
            calls = [line.split(":")[0] for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls, ["check", "run"])

            bad_md = tmp_path / "bad.md"
            bad_md.write_text(
                "```fab run\n+++ faber\nmain {}\n\n+++ text stdout\nwrong\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), bad_md, tmp_path / "stage-bad")
            self.assertEqual((checked, failed), (1, 1))

            trap_stub = self._make_stub_faber(tmp_path, tmp_path / "trap.log", fail_run=True)
            plain_md = tmp_path / "plain.md"
            plain_md.write_text("```fab run\nmain {}\n```\n", encoding="utf-8")
            checked, failed = CHECKER["check_file"](str(trap_stub), plain_md, tmp_path / "stage-trap")
            self.assertEqual((checked, failed), (1, 1))

    def test_fab_run_waits_for_later_sibling_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab run file=src/main.fab\nmain {}\n```\n"
                "```fab file=src/lib.fab\n# BROKEN\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage")
            self.assertEqual((checked, failed), (2, 1))
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[-1], "run:main.fab:# BROKEN")
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[-1], "test:t.proba:# BROKEN")

    def test_duplicate_file_path_tests_each_block_own_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab file=src/a.fab\n+++ faber\nmain {}\n+++ faber test\n# FAIL_THIS\n```\n"
                "```fab file=src/a.fab\n+++ faber\nmain {}\n+++ faber test\n# OK\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage")
            self.assertEqual((checked, failed), (2, 1))

    def test_fab_run_contract_checks_execution_and_stdout(self):
        self.assertTrue(CHECKER["contract_for"]("fab run").run)
        self.assertFalse(CHECKER["contract_for"]("fab run reject=E1038").valid)
        self.assertFalse(CHECKER["contract_for"]("fab run fragment").valid)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log, run_stdout="10\n6\n2\n")
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab run\n+++ faber\nmain {}\n\n+++ text stdout\n10\n6\n2\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage-ok")
            self.assertEqual((checked, failed), (1, 0))
            calls = [line.split(":")[0] for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls, ["check", "run"])

            bad_md = tmp_path / "bad.md"
            bad_md.write_text(
                "```fab run\n+++ faber\nmain {}\n\n+++ text stdout\nwrong\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), bad_md, tmp_path / "stage-bad")
            self.assertEqual((checked, failed), (1, 1))

            trap_stub = self._make_stub_faber(tmp_path, tmp_path / "trap.log", fail_run=True)
            plain_md = tmp_path / "plain.md"
            plain_md.write_text("```fab run\nmain {}\n```\n", encoding="utf-8")
            checked, failed = CHECKER["check_file"](str(trap_stub), plain_md, tmp_path / "stage-trap")
            self.assertEqual((checked, failed), (1, 1))

    def test_fab_run_waits_for_later_sibling_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "calls.log"
            stub = self._make_stub_faber(tmp_path, log)
            md = tmp_path / "skill.md"
            md.write_text(
                "```fab run file=src/main.fab\nmain {}\n```\n"
                "```fab file=src/lib.fab\n# BROKEN\n```\n",
                encoding="utf-8",
            )
            checked, failed = CHECKER["check_file"](str(stub), md, tmp_path / "stage")
            self.assertEqual((checked, failed), (2, 1))
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[-1], "run:main.fab:# BROKEN")


if __name__ == "__main__":
    unittest.main()
