#!/usr/bin/env python3
"""Fixtures for the stage-1 canonical .fab section check."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("check-fab-section-order.py")
SPEC = importlib.util.spec_from_file_location("check_fab_section_order", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECK = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))

SPEC.loader.exec_module(CHECK)

import fab_sections as SECTIONS  # noqa: E402


class SectionOrderCheckTests(unittest.TestCase):
    def test_canonical_sections_and_separator_pass(self) -> None:
        source = (
            "+++ toml\nkey = 1\n\n+++ latex explain\n$x = 1$\n\n+++ faber\nmain {}\n\n+++ faber test\ntest {}\n"
            "\n+++ text stdin\nin\n\n+++ json stdout\n{}\n\n+++ text stderr\nerr\n"
        )
        self.assertEqual(CHECK.inspect("good.fab", source), [])

    def test_latex_explain_after_faber_is_noncanonical(self) -> None:
        source = "+++ faber\nmain {}\n\n+++ latex explain\n$x = 1$\n"
        errors = CHECK.inspect("late-explain.fab", source)
        self.assertEqual(len(errors), 1)
        self.assertIn("noncanonical section order", errors[0])

    def test_code_first_program_followed_by_latex_explain_passes(self) -> None:
        source = "main {}\n\n+++ latex explain\n$x = 1$\n\n+++ text stdout\nok\n"
        self.assertEqual(CHECK.inspect("code-first.fab", source), [])

    def test_names_bad_order_and_missing_separator(self) -> None:
        source = "+++ text stdout\nout\n+++ faber\nmain {}\n"
        errors = CHECK.inspect("bad.fab", source)
        self.assertEqual(len(errors), 2)
        self.assertIn("bad.fab:3: missing empty separator line", errors[0])
        self.assertIn("bad.fab:3: noncanonical section order", errors[1])

    def test_unknown_section_is_an_anchor(self) -> None:
        source = "+++ text stdout\nout\n\n+++ custom extension\nopaque\n\n+++ faber\nmain {}\n"
        self.assertEqual(CHECK.inspect("unknown.fab", source), [])

    def test_extra_blank_lines_count_as_section_content(self) -> None:
        source = "+++ faber\nmain {}\n\n\n+++ text stdout\nout\n"
        self.assertEqual(CHECK.inspect("extra.fab", source), [])

    def test_legacy_pair_has_toml_then_program_order(self) -> None:
        source = "+++\nkey = 1\n\n+++\nmain {}\n"
        self.assertEqual(CHECK.inspect("legacy.fab", source), [])

    def test_bare_header_rejects_section_marker_and_missing_close(self) -> None:
        mixed = "+++\nlocale = \"en\"\n\n+++ faber\nmain {}\n"
        errors = CHECK.inspect("mixed.fab", mixed)
        self.assertEqual(len(errors), 1)
        self.assertIn("mixed.fab:4: section marker inside the bare +++ header", errors[0])

        unclosed = "+++\nlocale = \"en\"\n"
        errors = CHECK.inspect("unclosed.fab", unclosed)
        self.assertEqual(len(errors), 1)
        self.assertIn("unclosed.fab:1: unclosed bare +++ header", errors[0])

    def test_shebang_before_toml_section_passes(self) -> None:
        source = (
            "#!/usr/bin/env fsh\n"
            "+++ toml\nlocale = \"en\"\n\n"
            "+++ faber\nmain {}\n\n"
            "+++ faber test\ntest \"ok\" {}\n"
        )
        self.assertEqual(CHECK.inspect("script.fab", source), [])

    def test_shebang_still_enforces_separator_and_order_on_later_sections(self) -> None:
        source = "#!/usr/bin/env fsh\n+++ faber\nmain {}\n+++ toml\nlocale = \"en\"\n"
        errors = CHECK.inspect("bad-shebang.fab", source)
        self.assertEqual(len(errors), 2)
        self.assertIn("bad-shebang.fab:4: missing empty separator line", errors[0])
        self.assertIn("bad-shebang.fab:4: noncanonical section order", errors[1])

    def test_lean_sections_follow_ir_in_model_then_proof_order(self) -> None:
        digest = "a" * 64
        good = (
            "+++ toml\nlocale = \"en\"\n\n"
            "+++ faber\nmain {}\n\n"
            "+++ sexp kir\n(kir)\n\n"
            f"+++ lean model sha256:{digest}\ndef main : Unit := ()\n\n"
            "+++ lean proof\ntheorem ok : True := trivial\n"
        )
        self.assertEqual(CHECK.inspect("lean-good.fab", good), [])

        bad = (
            "+++ faber\nmain {}\n\n"
            "+++ lean proof\ntheorem ok : True := trivial\n\n"
            f"+++ lean model sha256:{digest}\ndef main : Unit := ()\n"
        )
        errors = CHECK.inspect("lean-bad.fab", bad)
        self.assertEqual(len(errors), 1)
        self.assertIn("noncanonical section order", errors[0])

        # lean-before-kir must fail once sexp sections are ranked (not treated as anchors).
        reversed_ir = (
            "+++ faber\nmain {}\n\n"
            f"+++ lean model sha256:{digest}\ndef main : Unit := ()\n\n"
            "+++ sexp kir\n(kir)\n"
        )
        errors = CHECK.inspect("lean-before-kir.fab", reversed_ir)
        self.assertEqual(len(errors), 1)
        self.assertIn(
            "noncanonical section order: +++ sexp kir follows +++ lean model sha256:",
            errors[0],
        )

    def test_sexp_ir_tiers_rank_hir_air_mir_kir_lir(self) -> None:
        digest = "b" * 64
        ranks = [
            ("+++ sexp hir", 8),
            ("+++ sexp air", 9),
            ("+++ sexp mir", 10),
            ("+++ sexp kir", 11),
            ("+++ sexp lir", 12),
            ("+++ lean model", 13),
            ("+++ lean proof", 14),
        ]
        seen: set[int] = set()
        previous: int | None = None
        for marker, expected in ranks:
            rank = CHECK.section_rank(marker)
            self.assertEqual(rank, expected, marker)
            self.assertNotIn(rank, seen, f"rank {rank} collides for {marker}")
            seen.add(rank)
            if previous is not None:
                self.assertGreater(rank, previous, marker)
            previous = rank
        self.assertEqual(CHECK.section_rank(f"+++ sexp air sha256:{digest}"), 9)
        self.assertEqual(CHECK.section_rank(f"+++ sexp kir sha256:{digest}"), 11)
        self.assertIsNone(CHECK.section_rank("+++ sexp kir sha256:bad"))
        self.assertIsNone(CHECK.section_rank("+++ sexp xir"))

        good = (
            "+++ faber\nmain {}\n\n"
            "+++ sexp hir\n(hir)\n\n"
            "+++ sexp air\n(air)\n\n"
            "+++ sexp mir\n(mir)\n\n"
            "+++ sexp kir\n(kir)\n\n"
            "+++ sexp lir\n(lir)\n\n"
            "+++ lean model\ndef main : Unit := ()\n\n"
            "+++ lean proof\ntheorem ok : True := trivial\n"
        )
        self.assertEqual(CHECK.inspect("sexp-good.fab", good), [])

        bad = "+++ faber\nmain {}\n\n+++ sexp kir\n(kir)\n\n+++ sexp air\n(air)\n"
        errors = CHECK.inspect("sexp-bad.fab", bad)
        self.assertEqual(len(errors), 1)
        self.assertIn("noncanonical section order: +++ sexp air follows +++ sexp kir", errors[0])

    def test_license_sections_follow_toml_and_keep_authored_order(self) -> None:
        source = (
            "+++ toml\nlocale = \"en\"\n\n"
            "+++ license mit\nMIT License\n\n"
            "+++ license apache-2.0\nApache License 2.0\n\n"
            "+++ latex explain\n$x = 1$\n\n"
            "+++ faber\nmain {}\n"
        )
        self.assertEqual(CHECK.inspect("license-good.fab", source), [])

    def test_license_after_a_later_section_is_noncanonical(self) -> None:
        source = "+++ faber\nmain {}\n\n+++ license mit\nMIT License\n"
        errors = CHECK.inspect("license-bad.fab", source)
        self.assertEqual(len(errors), 1)
        self.assertIn("noncanonical section order: +++ license mit follows +++ faber", errors[0])

    def test_malformed_license_marker_is_an_unknown_anchor(self) -> None:
        for marker in ("+++ license", "+++ license mit extra", "+++ license mit/x"):
            self.assertIsNone(CHECK.section_rank(marker), marker)
        source = "+++ toml\nlocale = \"en\"\n\n+++ license\nMIT License\n\n+++ faber\nmain {}\n"
        self.assertEqual(CHECK.inspect("license-malformed.fab", source), [])

    def test_marker_line_inside_an_open_literal_is_payload(self) -> None:
        source = (
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let forma patch ← `--- a/foo\n+++ b/foo\n`\n"
            "    let string t ← «\n+++ c/bar\n»\n}\n\n+++ faber test\ntest {}\n\n+++ text stdout\nok\n"
        )
        self.assertEqual(CHECK.inspect("literal.fab", source), [])
        parts = SECTIONS.split_source(source)
        self.assertIn("+++ b/foo\n`", parts.body)
        self.assertEqual(parts.sections[0].content, "ok\n")
        self.assertIsNotNone(parts.test)

    def test_marker_line_in_a_non_faber_payload_is_still_a_marker(self) -> None:
        # A TeX backtick quote opens nothing, and neither does a `«` in a stream payload.
        source = "main {}\n\n+++ latex explain\n`quoted'\n+++ b/foo\n\n+++ text stdout\n«\n"
        errors = CHECK.inspect("latex.fab", source)
        self.assertEqual(len(errors), 1)
        self.assertIn("latex.fab:5: missing empty separator line before +++ b/foo", errors[0])


if __name__ == "__main__":
    unittest.main()
