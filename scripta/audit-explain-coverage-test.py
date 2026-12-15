#!/usr/bin/env python3
"""Regression checks for the explain coverage audit's corpus ownership."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "explain_audit", ROOT / "scripta/audit-explain-coverage.py"
)
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


class ExplainCoverageTest(unittest.TestCase):
    def test_redirect_terms_are_explained_without_becoming_owners(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "legacy-redirects.toml").write_text(
                '[[redirects]]\nterm = "generis"\ntarget = "genus"\n'
                '[[redirects]]\nterm = "old-name"\ntarget = "new-name"\n'
            )
            terms, owners = audit.collect_explained_terms(corpus)
        self.assertEqual(terms, {"generis", "old-name"})
        self.assertEqual(owners, {})

    def test_all_owners_have_explain_registry_metadata(self):
        terms, owners = audit.collect_explained_terms(ROOT / "corpus")
        kinds = {
            "keyword", "operator", "operator-group", "annotation", "literal",
            "type", "existing-home", "modifier", "legacy", "concept",
            "conversion", "conversio",
        }
        for path in sorted({path for paths in owners.values() for path in paths}):
            source = (ROOT / path).read_text()
            header = source.split("\n+++", 1)[0].split("\n", 1)[1]
            frontmatter = tomllib.loads(header)
            with self.subTest(path=path):
                self.assertIn(frontmatter.get("kind"), kinds)
                for field in ("category", "summary", "syntax"):
                    self.assertTrue(frontmatter.get(field), f"{path}: missing {field}")
                self.assertTrue(frontmatter.get("canonical", True))
                for related in frontmatter.get("related", []):
                    self.assertIn(related, terms, f"{path}: unknown related term")

    def test_gradient_and_transpose_have_distinct_explanatory_owners(self):
        _, owners = audit.collect_explained_terms(ROOT / "corpus")
        gradient = "corpus/reference/reject/gradient/selected-gradient-reject.fab"
        transpose = "corpus/reference/operator-group/transpose/glyph-transpose.fab"
        self.assertEqual(owners["∇"], [gradient])
        self.assertEqual(owners["⊺"], [transpose])

        source = (ROOT / gradient).read_text()
        header, _ = source.removeprefix("+++ toml\n").split("\n+++ ", 1)
        frontmatter = tomllib.loads(header)
        self.assertTrue(frontmatter["canonical"])
        self.assertIn("∇", frontmatter["syntax"])
        self.assertIn("[place, ...]", frontmatter["syntax"])
        self.assertIn("E0888", frontmatter["diagnostics"])


if __name__ == "__main__":
    unittest.main()
