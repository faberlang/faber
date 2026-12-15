#!/usr/bin/env python3
"""Fixture test for scripta/check-corpus-expected (run by check-static-gates)."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-corpus-expected"


def fab(front: str = "", stdout: str | None = None) -> str:
    """A corpus file: an optional header, an optional stdout section, then the program."""
    body = "print 1\n"
    if stdout is None:
        return f"+++\n{front}+++\n{body}" if front else body
    header = f"+++ toml\n{front}\n" if front else ""
    return f"{header}+++ text stdout\n{stdout}\n+++ faber\n{body}"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(GATE), "--root", str(root)], capture_output=True, text=True, check=False
    )


def write_registry(root: Path, entries: list[str]) -> None:
    registry = root / "crates/radix-diagnostics/src/registry.rs"
    registry.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"    {row}," for row in entries)
    registry.write_text(
        f"define_diagnostic_registry! {{\n{rows}\n}}\n",
        encoding="utf-8",
    )


class CheckCorpusExpected(unittest.TestCase):
    def corpus(self, files: dict[str, str]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel, text in files.items():
            path = root / "corpus" / "reference" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_ok_corpus_passes(self):
        root = self.corpus(
            {
                "a/with-golden.fab": fab('term = "a"\n', stdout="1\n"),
                "a/golden-without-header.fab": fab(stdout="1\n"),
                "a/reject-oracle.fab": fab(
                    'kind = "reject"\ndiagnostics = ["E0001", "W0001"]\n'
                ),
                "a/declared.fab": fab('no_expected = "prints-nothing"\n'),
                "a/rejects.fab": fab(
                    'no_expected = "rejects"\ndiagnostic = "E0001"\n'
                ),
            }
        )
        write_registry(
            root,
            [
                '(FirstError, "E0001", Error)',
                '(FirstWarning, "W0001", Warning)',
            ],
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_offenders_fail_and_are_listed(self):
        root = self.corpus(
            {
                "a/with-golden.fab": fab(stdout="1\n"),
                "b/stray-sidecar.fab": fab('term = "b"\n'),
                "b/stray-sidecar.expected": "1\n",
                "a/declared.fab": fab('no_expected = "reads-stdin"\n'),
                "b/missing.fab": fab('term = "b"\n'),
                "b/unknown.fab": fab('no_expected = "because"\n'),
                "b/ruling-less.fab": fab('no_expected = "awaiting-ruling"\n'),
                "b/reject-without-oracle.fab": fab('kind = "reject"\n'),
                "b/diagnostic-without-oracle.fab": fab('diagnostic = "E0001"\n'),
                "b/wrapped-token.fab": fab('diagnostics = ["error[E0001]"]\n'),
                "b/legacy-colon-token.fab": fab('diagnostics = ["SEM010:x"]\n'),
                "b/legacy-rejects-token.fab": fab(
                    'no_expected = "rejects"\ndiagnostic = "PARSE010:issue"\n'
                ),
                "b/empty-oracle.fab": fab("diagnostics = []\n"),
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("corpus/reference/b/missing.fab", result.stdout)
        self.assertIn("corpus/reference/b/unknown.fab", result.stdout)
        self.assertIn("unknown no_expected reason 'because'", result.stdout)
        self.assertIn("corpus/reference/b/ruling-less.fab", result.stdout)
        self.assertNotIn("corpus/reference/a/", result.stdout)
        self.assertIn("corpus/reference/b/stray-sidecar.fab", result.stdout)
        self.assertIn("corpus/reference/b/reject-without-oracle.fab", result.stdout)
        self.assertIn("must carry a `diagnostics", result.stdout)
        self.assertIn("corpus/reference/b/diagnostic-without-oracle.fab", result.stdout)
        self.assertIn("corpus/reference/b/wrapped-token.fab", result.stdout)
        self.assertIn('entries must be canonical flat "[EWI]nnnn" strings', result.stdout)
        self.assertIn("corpus/reference/b/legacy-colon-token.fab", result.stdout)
        self.assertIn("corpus/reference/b/legacy-rejects-token.fab", result.stdout)
        self.assertIn("corpus/reference/b/empty-oracle.fab", result.stdout)
        self.assertIn("non-empty list", result.stdout)
        self.assertIn("10 corpus file(s)", result.stderr)

    def test_sexp_ir_sections_split_with_their_oracle(self):
        # The dual layout of corpus/reference/case/sections/sexp-ir-sections.fab:
        # a program, a stdout golden and tiered IR sections in one file.
        source = (
            '+++ toml\nkind = "case"\n\n'
            "+++ faber\nmain {\n    print \"source\"\n}\n\n"
            "+++ text stdout\nsource\n\n"
            "+++ sexp hir\n(hir)\n\n"
            "+++ sexp mir\n(mir)\n\n"
            "+++ sexp kir sha256:"
            + "a" * 64
            + "\n(kir)\n"
        )
        root = self.corpus({"a/sexp-ir.fab": source})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sexp_ir_only_file_splits_with_a_declared_reason(self):
        # An IR-only file has no program; the gate accepts it with a declared
        # reason, as it does for a declaration-only library module.
        source = '+++ toml\nno_expected = "declaration-only"\n\n+++ sexp hir\n(hir)\n'
        root = self.corpus({"a/ir-only.fab": source})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_bad_sexp_ir_sections_do_not_split(self):
        digest = "sha256:" + "a" * 64
        cases = {
            "a/unknown-tier.fab": "+++ faber\nmain {}\n\n+++ sexp bogus\n(x)\n",
            "a/duplicate-tier.fab": "+++ faber\nmain {}\n\n+++ sexp hir\n(a)\n\n+++ sexp hir\n(b)\n",
            "a/empty-payload.fab": "+++ faber\nmain {}\n\n+++ sexp mir\n\n",
            "a/bad-digest.fab": "+++ faber\nmain {}\n\n+++ sexp kir sha256:xyz\n(x)\n",
            "a/extra-word.fab": f"+++ faber\nmain {{}}\n\n+++ sexp hir {digest} x\n(y)\n",
            "a/tierless.fab": "+++ faber\nmain {}\n\n+++ sexp\n(x)\n",
        }
        root = self.corpus(cases)
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("sections do not split: line 4: unknown sexp tier 'bogus'", result.stdout)
        self.assertIn("line 7: duplicate sexp hir section", result.stdout)
        self.assertIn("line 4: empty sexp mir section", result.stdout)
        self.assertIn("malformed marker '+++ sexp kir sha256:xyz'", result.stdout)
        self.assertIn("malformed marker '+++ sexp hir sha256:", result.stdout)
        self.assertIn("malformed marker '+++ sexp'", result.stdout)
        self.assertIn("6 corpus file(s)", result.stderr)

    def test_missing_corpus_is_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(Path(tmp)).returncode, 2)

    def test_known_codes_checked_against_locale_fallback(self):
        root = self.corpus(
            {
                "known.fab": fab('diagnostics = ["E0001"]\n'),
                "unknown.fab": fab('diagnostics = ["E9999"]\n'),
            }
        )
        pack = root / "locale/la/pack.toml"
        pack.parent.mkdir(parents=True)
        pack.write_text('[diagnostics.E0001]\nmessage = "ok"\n', encoding="utf-8")
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("unknown.fab", result.stdout)
        self.assertNotIn("/known.fab", result.stdout)

    def test_stdout_section_does_not_silence_declaration_checks(self):
        root = self.corpus(
            {
                "a/plain-stdout.fab": fab(stdout="1\n"),
                "a/stdout-registered.fab": fab(
                    'diagnostics = ["E0001"]\n', stdout="1\n"
                ),
                "a/stdout-rejects-known.fab": fab(
                    'no_expected = "rejects"\ndiagnostic = "E0001"\n',
                    stdout="1\n",
                ),
                "a/stdout-reject-oracle.fab": fab(
                    'kind = "reject"\ndiagnostics = ["E0001"]\n',
                    stdout="1\n",
                ),
                "b/stdout-reject-without-oracle.fab": fab(
                    'kind = "reject"\n', stdout="1\n"
                ),
                "b/stdout-bare-diagnostic.fab": fab(
                    'diagnostic = "E0001"\n', stdout="1\n"
                ),
                "b/stdout-unregistered.fab": fab(
                    'diagnostics = ["E9999"]\n', stdout="1\n"
                ),
                "b/stdout-malformed-oracle.fab": fab(
                    'diagnostics = "E0001"\n', stdout="1\n"
                ),
                "b/stdout-legacy-rejects.fab": fab(
                    'no_expected = "rejects"\ndiagnostic = "SEM008:phantom_issue"\n',
                    stdout="1\n",
                ),
            }
        )
        write_registry(root, ['(FirstError, "E0001", Error)'])
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("corpus/reference/a/", result.stdout)
        self.assertIn("corpus/reference/b/stdout-unregistered.fab", result.stdout)
        self.assertIn("declared diagnostic code is not registered in DIAGNOSTIC_CODES", result.stdout)
        self.assertIn("E9999", result.stdout)
        self.assertIn("corpus/reference/b/stdout-malformed-oracle.fab", result.stdout)
        self.assertIn("must be a non-empty list", result.stdout)
        self.assertIn("corpus/reference/b/stdout-legacy-rejects.fab", result.stdout)
        self.assertIn("corpus/reference/b/stdout-reject-without-oracle.fab", result.stdout)
        self.assertIn("corpus/reference/b/stdout-bare-diagnostic.fab", result.stdout)
        self.assertIn("5 corpus file(s)", result.stderr)

    def test_malformed_toml_is_an_offender(self):
        root = self.corpus({"a/broken.fab": "+++ toml\nno_equals_here\n+++ faber\nprint 1\n"})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("front matter is not valid TOML", result.stdout)

    def test_flat_diagnostic_codes_validate_against_central_registry(self):
        root = self.corpus(
            {
                "known.fab": fab('diagnostics = ["E0001", "W0001"]\n'),
                "unknown.fab": fab('diagnostics = ["E9999"]\n'),
                "zero.fab": fab('diagnostics = ["E0000"]\n'),
            }
        )
        write_registry(
            root,
            [
                '(FirstError, "E0001", Error)',
                '(FirstWarning, "W0001", Warning)',
            ],
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("/known.fab", result.stdout)
        self.assertIn("unknown.fab", result.stdout)
        self.assertIn("E9999", result.stdout)
        self.assertIn("zero.fab", result.stdout)

    def test_non_reference_corpus_diagnostic_headers_are_validated(self):
        root = self.corpus({"ref/ok.fab": fab(stdout="1\n")})
        behavior = root / "corpus" / "behavior"
        cases = {
            "helper/lib.fab": "print 1\n",
            "good/main.fab": fab('diagnostics = ["E0001"]\n'),
            "legacy/main.fab": fab('diagnostics = ["SEM010:store_constant_out_of_range"]\n'),
            "unregistered/main.fab": fab('diagnostics = ["E9999"]\n'),
            "legacy-single/main.fab": fab('diagnostic = "PARSE010:bad"\n'),
        }
        for rel, text in cases.items():
            path = behavior / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        write_registry(root, ['(FirstError, "E0001", Error)'])

        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("corpus/behavior/helper/lib.fab", result.stdout)
        self.assertNotIn("corpus/behavior/good/main.fab", result.stdout)
        self.assertIn("corpus/behavior/legacy/main.fab", result.stdout)
        self.assertIn("corpus/behavior/unregistered/main.fab", result.stdout)
        self.assertIn("corpus/behavior/legacy-single/main.fab", result.stdout)
        self.assertIn("3 corpus file(s)", result.stderr)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
