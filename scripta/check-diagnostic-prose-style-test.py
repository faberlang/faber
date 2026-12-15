#!/usr/bin/env python3
"""Fixture tests for scripta/check-diagnostic-prose-style.py."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("check-diagnostic-prose-style.py")
SPEC = importlib.util.spec_from_file_location("check_diagnostic_prose_style", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)


def check_one(code: str, message: str | None, help_text: str | None) -> list[str]:
    entry: dict[str, str] = {}
    if message is not None:
        entry["message"] = message
    if help_text is not None:
        entry["help"] = help_text
    return MOD.check_pack({"diagnostics": {code: entry}})


class DiagnosticProseStyleTest(unittest.TestCase):
    def test_clean_fragments_pass(self) -> None:
        self.assertEqual(
            check_one(
                "E0001",
                "expected `]` after `{apud}` coordinates",
                "close the `{apud}` coordinate list with `]`",
            ),
            [],
        )
        # Acronym/proper-noun starts and char literals stay allowed.
        self.assertEqual(
            check_one(
                "E0002",
                "JSON keys must be quoted strings",
                "compare against a char literal like 'a' or quote the key",
            ),
            [],
        )
        # Runtime ERRnnn rows are exempt until aligned onto flat codes.
        self.assertEqual(
            check_one("ERR001", "Index out of bounds.", "Check the index."),
            [],
        )

    def test_rejects_missing_help_and_duplicate(self) -> None:
        errs = check_one("E0010", "package build failed", None)
        self.assertTrue(any("E0010.help: missing or empty" in e for e in errs))
        errs = check_one("E0011", "empty regex literal", "empty regex literal")
        self.assertTrue(any("duplicates message verbatim" in e for e in errs))

    def test_rejects_uppercase_trailing_period_and_multi_sentence(self) -> None:
        errs = check_one("E0020", "Package build failed.", "Fix it. Try again.")
        self.assertTrue(any("starts with uppercase token 'Package'" in e for e in errs))
        self.assertTrue(any("E0020.message: ends with trailing period" in e for e in errs))
        self.assertTrue(any("starts with uppercase token 'Fix'" in e for e in errs))
        self.assertTrue(any("multi-sentence split" in e for e in errs))

    def test_rejects_single_quotes_and_unbalanced_backticks(self) -> None:
        errs = check_one("E0030", "expected ']' after '{name}'", "close with a backtick (`)")
        self.assertTrue(any("uses single quotes around '{name}'" in e for e in errs))
        self.assertTrue(any("uses single quotes around token ']'" in e for e in errs))
        self.assertTrue(any("unbalanced backticks" in e for e in errs))

    def test_rejects_inline_remedy_in_message(self) -> None:
        errs = check_one(
            "E0040",
            "C-style `//` comments are not valid in Faber; use `#` for line comments",
            "put `#` at the start of each comment line",
        )
        self.assertTrue(any("inline imperative remedy" in e for e in errs))

    def test_rejects_latin_leaks_and_planning_phrases(self) -> None:
        errs = check_one(
            "E0050",
            "Phase 04 `iace` requires a Figura shape in de iteration",
            "fix the AST construct for lowering",
        )
        self.assertTrue(any("forbidden phrase 'Phase 04'" in e for e in errs))
        self.assertTrue(any("raw Latin token(s) ['Figura', 'iace']" in e for e in errs))
        self.assertTrue(any("raw Latin code token(s) ['de iteration']" in e for e in errs))
        self.assertTrue(any("fix the AST construct for lowering" in e for e in errs))

    def test_cross_locale_rejects_missing_empty_unbalanced_and_single_quotes(self) -> None:
        en_data = {
            "diagnostics": {
                "E0001": {"message": "first error", "help": "fix first error"},
                "E0002": {"message": "second error", "help": "fix second error"},
            }
        }
        bad_es = {
            "diagnostics": {
                "E0001": {"message": "primer 'error'", "help": "corregir `error"},
            }
        }
        errs = MOD.check_cross_locale_pack(bad_es, en_data, "es")
        joined = "\n".join(errs)
        self.assertIn("missing 1 flat diagnostic(s): E0002", joined)
        self.assertIn("uses single quotes around 'error'", joined)
        self.assertIn("has unbalanced backticks", joined)

    def test_check_all_packs_rejects_nonzero_budget_and_nonempty_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "locale" / "en").mkdir(parents=True)
            (root / "locale" / "es").mkdir(parents=True)
            (root / "locale" / "registry.toml").write_text(
                '[[locales]]\nid = "en"\n[[locales]]\nid = "es"\n',
                encoding="utf-8",
            )
            (root / "locale" / "en" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "first error"\nhelp = "fix first error"\n',
                encoding="utf-8",
            )
            (root / "locale" / "es" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primer error"\nhelp = "corrige el error"\n',
                encoding="utf-8",
            )
            (root / "locale" / "absent-rows-budget.toml").write_text("[budget]\nes = 0\n", encoding="utf-8")
            (root / "locale" / "legacy-placeholder-baseline.toml").write_text("", encoding="utf-8")
            errs, pack_count, flat_count = MOD.check_all_packs(root)
            self.assertEqual(errs, [])
            self.assertEqual(pack_count, 2)
            self.assertEqual(flat_count, 1)

            (root / "locale" / "absent-rows-budget.toml").write_text("[budget]\nes = 2\n", encoding="utf-8")
            (root / "locale" / "legacy-placeholder-baseline.toml").write_text(
                '[differences.es]\n"E0001.message" = { missing = ["x"], extra = [] }\n',
                encoding="utf-8",
            )
            errs, _, _ = MOD.check_all_packs(root)
            joined = "\n".join(errs)
            self.assertIn("es budget is 2", joined)
            self.assertIn("legacy-placeholder-baseline.toml: must remain empty", joined)


    def test_diagnostic_shards_merge_and_fail_closed(self) -> None:
        root = Path(tempfile.mkdtemp())
        (root / "locale" / "en").mkdir(parents=True)
        (root / "locale" / "en" / "diagnostics").mkdir()
        (root / "locale" / "en" / "pack.toml").write_text(
            '[pack]\nid = "en"\n\n[diagnostics.E0001]\nmessage = "one"\nhelp = "a"\n',
            encoding="utf-8",
        )
        (root / "locale" / "en" / "diagnostics" / "b.toml").write_text(
            '[diagnostics.E0002]\nmessage = "two"\nhelp = "b"\n', encoding="utf-8"
        )
        pack_path = root / "locale" / "en" / "pack.toml"

        # Shard rows are visible to the cross-pack parity check.
        en_data = MOD.load_pack_document(pack_path)
        self.assertEqual(list(en_data["diagnostics"]), ["E0001", "E0002"])
        pack_only = {"diagnostics": {"E0001": en_data["diagnostics"]["E0001"]}}
        missing = MOD.check_cross_locale_pack(pack_only, en_data, "xx")
        self.assertEqual(
            [err for err in missing if err.startswith("[xx] missing")],
            ["[xx] missing 1 flat diagnostic(s): E0002"],
        )
        self.assertEqual(MOD.check_cross_locale_pack(en_data, en_data, "xx"), [])

        # An empty/comments-only shard merges with no rows added.
        (root / "locale" / "en" / "diagnostics" / "c.toml").write_text(
            "# no rows yet\n", encoding="utf-8"
        )
        self.assertEqual(
            list(MOD.load_pack_document(pack_path)["diagnostics"]),
            ["E0001", "E0002"],
        )

        shard = root / "locale" / "en" / "diagnostics" / "b.toml"
        shard.write_text('[diagnostics.E0001]\nmessage = "dup"\nhelp = "d"\n', encoding="utf-8")
        with self.assertRaisesRegex(MOD.PackShardError, r"repeats diagnostic code E0001"):
            MOD.load_pack_document(pack_path)

        shard.write_text('[types]\ntypus = "type"\n', encoding="utf-8")
        with self.assertRaisesRegex(MOD.PackShardError, r"top-level \[types\] is not allowed"):
            MOD.load_pack_document(pack_path)

    def test_check_all_packs_defers_translated_missing_rows_until_strict_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for loc in ("en", "la", "es"):
                (root / "locale" / loc).mkdir(parents=True)
            (root / "locale" / "registry.toml").write_text(
                '[[locales]]\nid = "en"\nrole = "core"\n'
                '[[locales]]\nid = "la"\nrole = "core"\n'
                '[[locales]]\nid = "es"\nrole = "translated"\n',
                encoding="utf-8",
            )
            (root / "locale" / "en" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "first error"\nhelp = "fix first error"\n'
                '[diagnostics.E0002]\nmessage = "second error"\nhelp = "fix second error"\n',
                encoding="utf-8",
            )
            (root / "locale" / "la" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primus error"\nhelp = "corrige primum"\n'
                '[diagnostics.E0002]\nmessage = "secundus error"\nhelp = "corrige secundum"\n',
                encoding="utf-8",
            )
            # Translated pack `es` is missing E0002 (pending localization sweep).
            (root / "locale" / "es" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primer error"\nhelp = "corrige el error"\n',
                encoding="utf-8",
            )
            errs, pack_count, flat_count = MOD.check_all_packs(root)
            self.assertEqual(errs, [])
            self.assertEqual(pack_count, 3)
            self.assertEqual(flat_count, 2)

            strict_errs, _, _ = MOD.check_all_packs(root, strict_complete=True)
            self.assertTrue(any("[es] missing 1 flat diagnostic(s): E0002" in e for e in strict_errs))

            # Extra/retired diagnostics in translated packs still fail even without strict_complete.
            (root / "locale" / "es" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primer error"\nhelp = "corrige el error"\n'
                '[diagnostics.E9999]\nmessage = "error retirado"\nhelp = "quitar error"\n',
                encoding="utf-8",
            )
            extra_errs, _, _ = MOD.check_all_packs(root)
            self.assertTrue(any("[es] extra flat diagnostic(s) absent from en: E9999" in e for e in extra_errs))

            # Core pack `la` still fails immediately if missing E0002.
            (root / "locale" / "es" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primer error"\nhelp = "corrige el error"\n',
                encoding="utf-8",
            )
            (root / "locale" / "la" / "pack.toml").write_text(
                '[diagnostics.E0001]\nmessage = "primus error"\nhelp = "corrige primum"\n',
                encoding="utf-8",
            )
            core_errs, _, _ = MOD.check_all_packs(root)
            self.assertTrue(any("[la] missing 1 flat diagnostic(s): E0002" in e for e in core_errs))


if __name__ == "__main__":
    unittest.main()
