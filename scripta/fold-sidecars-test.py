#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fixture tests for scripta/fold-sidecars: the layout, the refusals, and idempotence."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
FOLD = SCRIPTA / "fold-sidecars"
sys.path.insert(0, str(SCRIPTA))
from fab_sections import IrSection, Parts, SplitError, render, split_source  # noqa: E402

# A stand-in for `trash` that only deletes, so the tests leave nothing in the user's Trash.
TRASH_STUB = "#!/bin/sh\nfor path in \"$@\"; do rm -f \"$path\"; done\n"


class FoldSidecars(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trash = self.root / "trash-stub"
        self.trash.write_text(TRASH_STUB)
        self.trash.chmod(0o755)
        self.tree = self.root / "tree"
        self.tree.mkdir()

    def write(self, relative: str, text: str | bytes) -> Path:
        path = self.tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
        return path

    def fold(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(FOLD), "--trash-command", str(self.trash), *args, str(self.tree)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_legacy_header_becomes_toml_and_sections_precede_the_program(self):
        fab = self.write("a.fab", '+++\nlocale = "en"\n+++\n\nprint 1\n')
        self.write("a.expected", "1\n")
        self.write("a.stdin", "in\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            fab.read_text(),
            '+++ toml\nlocale = "en"\n\n+++ text stdin\nin\n\n+++ text stdout\n1\n\n+++ faber\n\nprint 1\n',
        )
        self.assertEqual(split_source(fab.read_text()).body, "\nprint 1\n")
        self.assertFalse((self.tree / "a.expected").exists())
        self.assertFalse((self.tree / "a.stdin").exists())

    def test_toml_header_is_kept(self):
        fab = self.write("a.fab", '+++ toml\nlocale = "la"\n\n+++ faber\nprint 1\n')
        self.write("a.expected", "1\n")
        self.assertEqual(self.fold().returncode, 0)
        self.assertEqual(
            fab.read_text(), '+++ toml\nlocale = "la"\n\n+++ text stdout\n1\n\n+++ faber\nprint 1\n'
        )

    def test_no_header_means_no_toml_section(self):
        fab = self.write("a.fab", "print 1\n")
        self.write("a.expected", "1\n")
        self.assertEqual(self.fold().returncode, 0)
        self.assertEqual(fab.read_text(), "+++ text stdout\n1\n\n+++ faber\nprint 1\n")

    def test_existing_sections_are_kept_and_all_three_streams_are_ordered(self):
        fab = self.write("a.fab", "+++ text stdin\nin\n+++ faber\nprint 1\n")
        self.write("a.expected", "1\n")
        self.write("a.stderr.expected", "warn\n")
        self.assertEqual(self.fold().returncode, 0)
        self.assertEqual(
            fab.read_text(),
            "+++ text stdin\nin\n\n+++ text stdout\n1\n\n+++ text stderr\nwarn\n\n+++ faber\nprint 1\n",
        )

    def test_package_sidecars_go_to_the_entry_file(self):
        self.write("pkg/faber.toml", '[paths]\nsource = "src"\nentry = "main.fab"\n')
        entry = self.write("pkg/src/main.fab", "print 1\n")
        self.write("pkg/stdout.expected", "1\n")
        self.write("pkg/stdin.txt", "in\n")
        self.assertEqual(self.fold().returncode, 0)
        self.assertEqual(
            entry.read_text(), "+++ text stdin\nin\n\n+++ text stdout\n1\n\n+++ faber\nprint 1\n"
        )

    def test_a_marker_line_is_refused_unless_escaped_as_base64(self):
        fab = self.write("a.fab", "print 1\n")
        self.write("a.expected", "+++\n")
        refused = self.fold()
        self.assertEqual(refused.returncode, 1)
        self.assertIn("refused", refused.stdout)
        self.assertEqual(fab.read_text(), "print 1\n")
        self.assertTrue((self.tree / "a.expected").exists())
        escaped = self.fold("--base64-marker-lines")
        self.assertEqual(escaped.returncode, 0, escaped.stdout + escaped.stderr)
        parts = split_source(fab.read_text())
        self.assertEqual(parts.body, "print 1\n")
        self.assertTrue(parts.sections[0].marker.startswith("+++ base64 stdout sha256:"))

    def test_non_utf8_and_duplicate_streams_are_refused_without_writing(self):
        good = self.write("good.fab", "print 1\n")
        self.write("good.expected", "1\n")
        self.write("bad.fab", "print 2\n")
        self.write("bad.expected", b"\xff\xfe\n")
        self.write("dup.fab", "+++ text stdout\nx\n+++ faber\nprint 3\n")
        self.write("dup.expected", "3\n")
        result = self.fold()
        self.assertEqual(result.returncode, 1)
        self.assertIn("bad.expected: not UTF-8", result.stdout)
        self.assertIn("dup.fab already has a stdout section", result.stdout)
        self.assertEqual(good.read_text(), "print 1\n")  # nothing was written
        self.assertTrue((self.tree / "good.expected").exists())

    def test_loosened_folds_are_counted(self):
        self.write("a.fab", "print 1\n")
        self.write("a.expected", "1  \n\n")
        self.write("b.fab", "print 2\n")
        self.write("b.expected", "2\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0)
        self.assertIn("1 folds loosened", result.stdout)

    def test_stdin_that_text_normalization_would_change_keeps_its_exact_bytes(self):
        fab = self.write("a.fab", "print 1\n")
        self.write("a.stdin", "alpha\n\n")
        self.write("b.fab", "print 2\n")
        self.write("b.stdin", "beta\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        exact = split_source(fab.read_text()).sections[0]
        self.assertTrue(exact.marker.startswith("+++ base64 stdin sha256:"))
        plain = split_source((self.tree / "b.fab").read_text()).sections[0]
        self.assertEqual(plain.marker, "+++ text stdin")

    def test_reject_oracle_folds_into_the_header_and_other_goldens_stay(self):
        fab = self.write("r.fab", '+++\nkind = "reject"\nlocale = "en"\n+++\n\nprint 1\n')
        self.write(
            "r.expected",
            "# Reject oracle for the exemplum.\n"
            "error[SEM010:membership_over_text]\n"
            "SEM010:membership_requires_collection\n"
            "error: SEM010.membership_operand_unresolved\n"
            "SEM010:membership_operand_unresolved\n",
        )
        self.write("x.format.expected", "formatted\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            fab.read_text(),
            '+++ toml\nkind = "reject"\nlocale = "en"\n'
            'diagnostics = ["SEM010:membership_over_text", '
            '"SEM010:membership_requires_collection", '
            '"SEM010:membership_operand_unresolved"]\n'
            "\n+++ faber\n\nprint 1\n",
        )
        self.assertFalse((self.tree / "r.expected").exists())
        self.assertTrue((self.tree / "x.format.expected").exists())

    def test_a_diagnostic_declaring_exemplum_folds_its_oracle_too(self):
        fab = self.write(
            "d.fab", '+++ toml\ndiagnostic = "SEM010:x"\n\n+++ faber\nprint 1\n'
        )
        self.write("d.expected", "SEM010:x\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('diagnostics = ["SEM010:x"]', fab.read_text())
        self.assertFalse((self.tree / "d.expected").exists())

    def test_an_oracle_sidecar_with_a_non_token_line_is_refused(self):
        fab = self.write("r.fab", '+++\nkind = "reject"\n+++\nprint 1\n')
        self.write("r.expected", "SEM010:x\nnot a token\n")
        result = self.fold()
        self.assertEqual(result.returncode, 1)
        self.assertIn("refused", result.stdout)
        self.assertIn("not a diagnostic token", result.stdout)
        self.assertEqual(fab.read_text(), '+++\nkind = "reject"\n+++\nprint 1\n')
        self.assertTrue((self.tree / "r.expected").exists())

    def test_an_oracle_sidecar_with_an_empty_token_list_is_refused(self):
        self.write("r.fab", '+++\nkind = "reject"\n+++\nprint 1\n')
        self.write("r.expected", "# only a comment\n")
        result = self.fold()
        self.assertEqual(result.returncode, 1)
        self.assertIn("reject oracle is empty", result.stdout)
        self.assertTrue((self.tree / "r.expected").exists())

    def test_a_sidecar_of_a_headerless_program_folds_as_stdout(self):
        # Not a reject exemplum (no header, so no `kind`/`diagnostic`): the
        # sidecar is the program's output, and folds as a stdout section.
        self.write("h.fab", "print 1\n")
        self.write("h.expected", "SEM010:x\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("+++ text stdout", (self.tree / "h.fab").read_text())

    def test_a_header_already_carrying_diagnostics_refuses_the_sidecar(self):
        fab = self.write(
            "r.fab", '+++\nkind = "reject"\ndiagnostics = ["SEM010:x"]\n+++\nprint 1\n'
        )
        self.write("r.expected", "SEM010:x\n")
        result = self.fold()
        self.assertEqual(result.returncode, 1)
        self.assertIn("already carries a diagnostics key", result.stdout)
        self.assertEqual(fab.read_text(), '+++\nkind = "reject"\ndiagnostics = ["SEM010:x"]\n+++\nprint 1\n')
        self.assertTrue((self.tree / "r.expected").exists())

    def test_check_mode_fails_while_a_sidecar_remains_and_passes_after_the_fold(self):
        self.write("a.fab", "print 1\n")
        self.write("a.expected", "1\n")
        self.assertEqual(self.fold("--check").returncode, 1)
        self.assertTrue((self.tree / "a.expected").exists())
        self.assertEqual(self.fold().returncode, 0)
        self.assertEqual(self.fold("--check").returncode, 0)

    def test_second_run_changes_nothing(self):
        fab = self.write("a.fab", '+++\nlocale = "en"\n+++\nprint 1\n')
        self.write("a.expected", "1\n")
        self.fold()
        once = fab.read_text()
        self.fold()
        self.assertEqual(fab.read_text(), once)

    def test_a_sidecar_of_a_test_only_file_folds_without_a_program_marker(self):
        test_only = '+++ toml\nlocale = "en"\n\n+++ faber test\ntest "holds" {\n    assert 1 ≡ 1\n}\n'
        fab = self.write("t.fab", test_only)
        self.write("t.stdin", "in\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        text = fab.read_text()
        self.assertNotIn("+++ faber\n", text)
        parts = split_source(text)
        self.assertEqual(parts.body, "")
        self.assertIn('test "holds"', parts.test)
        self.assertEqual(parts.sections[0].marker, "+++ text stdin")
        self.assertFalse((self.tree / "t.stdin").exists())

    def test_a_fold_keeps_a_final_ir_payload_without_a_newline(self):
        fab = self.write("a.fab", "+++ sexp hir\n(payload)")
        self.write("a.stdin", "in\n")
        result = self.fold()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(fab.read_text(), "+++ text stdin\nin\n\n+++ sexp hir\n(payload)")
        self.assertEqual(split_source(fab.read_text()).ir[-1].content, "(payload)")

    def test_generated_suite_sidecars_count_as_remaining(self):
        self.write("cases/x/case.toml", 'input_root = "corpus"\ninput = "x.fab"\n')
        self.write("cases/x/stdout.expected", "1\n")
        result = self.fold("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("sidecar remains", result.stdout)


class CanonicalRendering(unittest.TestCase):
    def test_a_test_only_file_renders_without_a_program_marker(self):
        source = '+++ toml\nlocale = "en"\n\n+++ faber test\ntest "holds" {\n    assert 1 ≡ 1\n}\n'
        parts = split_source(source)
        self.assertEqual(parts.body, "")
        rendered = render(parts)
        self.assertNotIn("+++ faber\n", rendered)
        self.assertIn("+++ faber test\n", rendered)
        self.assertEqual(split_source(rendered), parts)

    def test_a_program_file_keeps_its_program_marker(self):
        rendered = render(split_source("+++ faber\nprint 1\n"))
        self.assertEqual(rendered, "+++ faber\nprint 1\n")

    def test_an_ir_only_file_keeps_its_last_payload_bytes(self):
        source = "+++ sexp hir\n(payload)\n"
        parts = split_source(source)
        self.assertEqual(parts.body, "")
        self.assertEqual(render(parts), source)
        self.assertEqual(split_source(render(parts)), parts)

    def test_an_ir_only_file_without_a_final_newline_round_trips(self):
        source = "+++ sexp hir\n(payload)"
        parts = split_source(source)
        self.assertEqual(parts.ir[-1].content, "(payload)")
        self.assertEqual(render(parts), source)
        self.assertEqual(split_source(render(parts)), parts)

    def test_an_ir_only_file_with_several_tiers_round_trips(self):
        digest = "sha256:" + "a" * 64
        source = f"+++ sexp hir {digest}\n(hir)\n\n+++ sexp kir\n(kir)\n"
        parts = split_source(source)
        self.assertEqual(parts.ir[0].digest, "a" * 64)
        self.assertEqual(render(parts), source)
        self.assertEqual(split_source(render(parts)), parts)

    def test_a_last_ir_payload_without_a_final_newline_stays_the_only_one(self):
        digest = "sha256:" + "a" * 64
        source = f"+++ sexp hir {digest}\n(hir)\n\n+++ sexp kir\n(kir)"
        parts = split_source(source)
        self.assertEqual(parts.ir[-1].content, "(kir)")
        self.assertEqual(render(parts), source)
        self.assertEqual(split_source(render(parts)), parts)

    def test_an_ir_payload_before_a_program_still_takes_its_line_end(self):
        # Only the file's last IR piece keeps a missing newline: with a program after it the
        # payload needs the newline that ends its line, or the program marker joins it.
        parts = Parts(None, "main { }\n", ir=[IrSection("hir", "+++ sexp hir", None, "(payload)")])
        self.assertEqual(render(parts), "+++ sexp hir\n(payload)\n\n+++ faber\nmain { }\n")
        self.assertEqual(split_source(render(parts)).ir[-1].content, "(payload)\n")


class LicenseSections(unittest.TestCase):
    """`+++ license <type>` in fab_sections: split, render, and the refusals."""

    def test_split_exposes_licenses_in_file_order_outside_the_body(self):
        source = (
            "+++ license mit\nMIT License\n\nCopyright (c) 2026\n\n"
            "+++ faber\nmain { }\n\n"
            "+++ license apache-2.0\nApache License 2.0\n\n"
            "+++ text stdout\nok\n"
        )
        parts = split_source(source)
        self.assertEqual([section.license_type for section in parts.licenses], ["mit", "apache-2.0"])
        self.assertEqual(parts.licenses[0].marker, "+++ license mit")
        self.assertEqual(parts.licenses[0].content, "MIT License\n\nCopyright (c) 2026\n")
        self.assertEqual(parts.licenses[1].content, "Apache License 2.0\n")
        self.assertEqual(parts.body, "main { }\n")
        self.assertNotIn("License", parts.body)

    def test_render_places_licenses_after_the_header_in_file_order(self):
        source = (
            "+++ toml\nlocale = \"en\"\n\n"
            "+++ latex explain\n$x = 1$\n\n"
            "+++ license mit\nMIT License\n\n"
            "+++ faber\nmain { }\n\n"
            "+++ license BSD-3-Clause\nRedistribution and use.\n"
        )
        parts = split_source(source)
        self.assertEqual(
            render(parts),
            "+++ toml\nlocale = \"en\"\n\n"
            "+++ license mit\nMIT License\n\n"
            "+++ license BSD-3-Clause\nRedistribution and use.\n\n"
            "+++ latex explain\n$x = 1$\n\n"
            "+++ faber\nmain { }\n",
        )
        self.assertEqual(split_source(render(parts)), parts)

    def test_malformed_duplicate_empty_and_license_only_sources_are_refused(self):
        cases = [
            ("+++ faber\nmain { }\n\n+++ license\nMIT\n", "malformed marker"),
            ("+++ faber\nmain { }\n\n+++ license mit extra\nMIT\n", "malformed marker"),
            ("+++ faber\nmain { }\n\n+++ license  mit\nMIT\n", "malformed marker"),
            ("+++ faber\nmain { }\n\n+++ license mit/x\nMIT\n", "malformed marker"),
            ("+++ faber\nmain { }\n\n+++ license mit\na\n\n+++ license mit\nb\n", "duplicate license mit"),
            ("+++ faber\nmain { }\n\n+++ license mit\n \n", "empty license mit"),
            ("+++ license mit\nMIT License\n", "no program"),
        ]
        for source, reason in cases:
            with self.subTest(source=source), self.assertRaises(SplitError) as caught:
                split_source(source)
            self.assertIn(reason, str(caught.exception))
        # Distinct types may repeat and compare as exact strings.
        parts = split_source("+++ license mit\na\n\n+++ license MIT\nb\n\n+++ faber\nmain { }\n")
        self.assertEqual([section.license_type for section in parts.licenses], ["mit", "MIT"])


class SectionedCorpus(unittest.TestCase):
    def test_a_stdout_section_after_the_program_is_not_program_text(self):
        source = (SCRIPTA.parent / "corpus/reference/keyword/lineam/lineam-stdin.fab").read_text(encoding="utf-8")
        parts = split_source(source)
        self.assertIn("main {", parts.body)
        self.assertNotIn("one\ntwo\nnone", parts.body)
        self.assertEqual(parts.sections[-1].stream, "stdout")
        self.assertEqual(parts.sections[-1].marker, "+++ text stdout")
        self.assertNotIn("+++", parts.body)

    def test_one_blank_line_before_a_marker_is_a_separator(self):
        parts = split_source("main { }\n\n+++ text stdout\nok\n")
        self.assertEqual(parts.body, "main { }\n")
        parts = split_source("main { }\n\n\n+++ text stdout\nok\n")
        self.assertEqual(parts.body, "main { }\n\n")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
