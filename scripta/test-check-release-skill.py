#!/usr/bin/env python3
"""Static checks for the release guide's fenced-example contract."""

import runpy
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


if __name__ == "__main__":
    unittest.main()
