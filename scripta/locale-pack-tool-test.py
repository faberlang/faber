#!/usr/bin/env python3
"""Unit tests for scripta/locale-pack-tool.py."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

TOOL_PATH = Path(__file__).resolve().parent / "locale-pack-tool.py"
SPEC = importlib.util.spec_from_file_location("locale_pack_tool", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


def LLM(locale_id: str) -> str:
    """The `[llm]` section every reader pack carries (the Rust loader requires it)."""
    return (
        "\n[llm]\n"
        f'system_prompt_snippet = "Write Faber code in the {locale_id} reader locale."\n'
        f'exemplars = ["./exemplars/salve-munde.{locale_id}.fab"]\n\n'
    )


class LocalePackToolTests(unittest.TestCase):
    def test_list_mutation_stems_are_unique_and_underscore_free(self) -> None:
        root = TOOL_PATH.parent.parent
        for path in sorted((root / "locale").glob("*/pack.toml")):
            intrinsics = TOOL.load_pack(root, path.parent.name)["intrinsics"]
            for key in ("insere", "commuta"):
                with self.subTest(locale=path.parent.name, intrinsic=key):
                    canonical, aliases = TOOL.extract_spellings(intrinsics[key])
                    for spelling in [canonical, *aliases]:
                        self.assertNotIn("_", spelling)
                        for other_key, value in intrinsics.items():
                            if other_key != key:
                                other, other_aliases = TOOL.extract_spellings(value)
                                self.assertNotIn(spelling, [other, *other_aliases], other_key)

    def make_repo(self, extra_packs: dict[str, str] | None = None) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "locale").mkdir(parents=True)
        (root / "locale" / "registry.toml").write_text(
            'schema_version = 1\n'
            '[[locales]]\nid = "en"\nrole = "core"\ndetectable = true\nrender_ebnf = false\n'
            '[[locales]]\nid = "es"\nrole = "translated"\ndetectable = true\nrender_ebnf = true\n',
            encoding="utf-8",
        )
        (root / "locale" / "en").mkdir(parents=True)
        (root / "locale" / "en" / "pack.toml").write_text(
            '[pack]\nid = "en"\nschema_version = 2\n\n'
            '[keywords]\nfunctio = "fn"\nante = "exclusive"\nscan_exclusive = "exclusive"\n\n'
            '[types]\nnumerus = "int"\n\n'
            '[intrinsics]\nlongitudo = "len"\nappende = "append"\n\n' + LLM("en") +
            '[diagnostics.SEM001]\nmessage = "unknown name \'{name}\'{?hint|; try {hint}|}"\nhelp = "define {name} before use ({{literal}})"\n',
            encoding="utf-8",
        )
        for locale_id, content in (extra_packs or {}).items():
            pdir = root / "locale" / locale_id
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "pack.toml").write_text(content, encoding="utf-8")
        return root

    def test_quoted_lane_value_exception_is_narrow(self) -> None:
        root = self.make_repo()
        path = root / "locale" / "en" / "pack.toml"
        original = path.read_text(encoding="utf-8")
        path.write_text(original.replace('[keywords]\n', '[keywords]\n"hir-direct" = "hir-direct"\n'))
        pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "en", pack, set())
        self.assertFalse(any("hir-direct" in error for error in errors), errors)
        path.write_text(original.replace('[keywords]\n', '[keywords]\nother = "hir-direct"\n'))
        pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "en", pack, set())
        self.assertTrue(any("invalid identifier char" in error for error in errors), errors)

    def test_valid_pack_passes(self) -> None:
        root = self.make_repo(
            {
                "es": (
                    '[pack]\nid = "es"\nschema_version = 2\n\n'
                    '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
                    '[types]\nnumerus = "entero"\n\n'
                    '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
                    '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{name}\'{?hint|; prueba {hint}|}"\n'
                    'help = "define {name} antes de usar ({{literal}})"\n'
                )
            }
        )
        en_pack = TOOL.load_pack(root, "en")
        errors, underscores = TOOL.validate_pack(root, "es", en_pack, set(), strict_intrinsics=True)
        self.assertEqual(errors, [])
        self.assertEqual(underscores, {"keywords": 0, "types": 0, "intrinsics": 0})

    def test_placeholder_mismatch_and_mixed_script_detected_by_default(self) -> None:
        root = self.make_repo(
            {
                "ru": (
                    '[pack]\nid = "ru"\nschema_version = 2\n\n'
                    '[keywords]\n'
                    # Latin 'a' mixed into Cyrillic token
                    'functio = "функциa"\n'
                    'ante = "исключительно"\n'
                    'scan_exclusive = "исключительно"\n\n'
                    '[types]\nnumerus = "целое"\n\n'
                    '[intrinsics]\nlongitudo = "длина"\nappende = "добавить"\n\n' + LLM("ru") +
                    '[diagnostics.SEM001]\nmessage = "неизвестное имя \'{wrong}\'"\nhelp = "объявите имя до использования"\n'
                )
            }
        )
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "ru", en_pack, set())
        joined = "\n".join(errors)
        self.assertIn("mixed scripts", joined)
        self.assertIn("SEM001.message: runtime placeholder mismatch", joined)
        self.assertIn("SEM001.help: runtime placeholder mismatch", joined)

    def test_japanese_script_group_is_not_mixed(self) -> None:
        # UTS #39: Han + Hiragana + Katakana is one Japanese writing system.
        for spelling in ["返す", "もし", "文字列", "型チェック", "ひらがなカタカナ", "カタカナ漢字"]:
            with self.subTest(spelling=spelling):
                self.assertEqual(TOOL.mixed_scripts(spelling), [])

    def test_cross_system_mixes_are_still_rejected(self) -> None:
        for spelling, expected in [
            ("x返す", ["CJK", "HIRAGANA", "LATIN"]),
            ("関数x", ["CJK", "LATIN"]),
            ("aカタカナ", ["KATAKANA", "LATIN"]),
            ("a변수", ["HANGUL", "LATIN"]),
            ("aשלום", ["HEBREW", "LATIN"]),
            ("а変", ["CJK", "CYRILLIC"]),
        ]:
            with self.subTest(spelling=spelling):
                self.assertEqual(TOOL.mixed_scripts(spelling), expected)

    def test_japanese_pack_passes_script_purity_and_latin_mix_fails(self) -> None:
        def ja_pack(functio: str) -> str:
            return (
                '[pack]\nid = "ja"\nschema_version = 2\n\n'
                f'[keywords]\nfunctio = "{functio}"\nante = "排他的"\nscan_exclusive = "排他的"\n\n'
                '[types]\nnumerus = "整数"\n\n'
                '[intrinsics]\nlongitudo = "長さ"\nappende = "追加"\n\n'
                '[llm]\nsystem_prompt_snippet = "Write Faber code in the ja reader locale."\n'
                'exemplars = ["./exemplars/salve-munde.ja.fab"]\n\n'
                '[diagnostics.SEM001]\nmessage = "不明な名前 \'{name}\'{?hint|; {hint}|}"\n'
                'help = "使用前に {name} を定義してください"\n'
            )

        # `長さ` is Kanji + Hiragana: one Japanese writing system, not a mix.
        root = self.make_repo({"ja": ja_pack("関数")})
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "ja", en_pack, set())
        self.assertEqual(errors, [])

        root = self.make_repo({"ja": ja_pack("関数x")})
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "ja", en_pack, set())
        self.assertIn(
            "[keywords].functio (canonical='関数x'): mixed scripts ['CJK', 'LATIN']", errors
        )

    def test_duplicate_keyword_and_intrinsic_detected(self) -> None:
        root = self.make_repo(
            {
                "es": (
                    '[pack]\nid = "es"\nschema_version = 2\n\n'
                    '[keywords]\nfunctio = "igual"\nante = "igual"\nscan_exclusive = "exclusivo"\n\n'
                    '[types]\nnumerus = "entero"\n\n'
                    '[intrinsics]\nlongitudo = "mismo"\nappende = "mismo"\n'
                )
            }
        )
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        joined = "\n".join(errors)
        self.assertIn("[keywords] duplicate spelling", joined)
        self.assertIn("[intrinsics] duplicate spelling", joined)

    def test_find_sharing_is_pairwise_and_canonical_only(self) -> None:
        root = self.make_repo()
        path = root / "locale" / "en" / "pack.toml"
        original = path.read_text(encoding="utf-8")

        def validate(rows: str) -> list[str]:
            path.write_text(original.replace('[intrinsics]\n', '[intrinsics]\n' + rows), encoding="utf-8")
            pack = TOOL.load_pack(root, "en")
            errors, _ = TOOL.validate_pack(root, "en", pack, set())
            return [error for error in errors if "duplicate spelling" in error]

        self.assertEqual(validate('reperi = "find"\nreperta = "find"\ninventa = "find"\n'), [])
        # A permitted pair must not hide a third, unrelated collision.
        errors = validate('reperi = "find"\nreperta = "find"\napplica = "find"\n')
        self.assertTrue(any("reperta and applica" in error for error in errors), errors)
        # Sharing an alias is not the sanctioned canonical/canonical case, in either order.
        for rows in (
            'reperi = { canonical = "search", aliases = ["find"] }\nreperta = "find"\n',
            'reperta = "find"\nreperi = { canonical = "search", aliases = ["find"] }\n',
        ):
            self.assertTrue(validate(rows))

    def test_field_type_and_annotation_share_only_their_canonical_spelling(self) -> None:
        root = self.make_repo()
        path = root / "locale" / "en" / "pack.toml"
        original = path.read_text(encoding="utf-8")
        def duplicates(rows: str) -> list[str]:
            path.write_text(original.replace('[keywords]\n', '[keywords]\n' + rows), encoding="utf-8")
            pack = TOOL.load_pack(root, "en")
            errors, _ = TOOL.validate_pack(root, "en", pack, set())
            return [error for error in errors if "duplicate spelling" in error]
        self.assertEqual(duplicates('ager = "field"\nfield = "field"\n'), [])
        self.assertTrue(duplicates('ager = "field"\nfield = "field"\nnomen = "field"\n'))
        self.assertTrue(duplicates('ager = { canonical = "other", aliases = ["field"] }\nfield = "field"\n'))

    def test_find_collision_validation_through_cli(self) -> None:
        root = self.make_repo()
        path = root / "locale" / "en" / "pack.toml"
        original = path.read_text(encoding="utf-8")
        rows = 'reperta = "find"\ninventa = "find"\nreperi = "find"\n'
        path.write_text(original.replace('[intrinsics]\n', '[intrinsics]\n' + rows), encoding="utf-8")
        command = [sys.executable, str(TOOL_PATH), "validate", "en", "--root", str(root)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        path.write_text(path.read_text(encoding="utf-8").replace(
            'reperi = "find"', 'reperi = "find"\napplica = "find"'
        ), encoding="utf-8")
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("duplicate spelling 'find' on reperta and applica", result.stdout)

    def test_scaffold_creates_loadable_valid_pack(self) -> None:
        root = self.make_repo()
        created = TOOL.scaffold_locale(root, "de")
        rels = {p.relative_to(root).as_posix() for p in created}
        self.assertIn("locale/de/pack.toml", rels)
        self.assertIn("locale/de/reader-locale.md", rels)
        self.assertIn("locale/de/exemplars/salve-munde.de.fab", rels)
        self.assertIn("locale/identical-to-en/de.toml", rels)
        self.assertIn("native/norma/locale/de/pack.toml", rels)
        self.assertIn("corpus/product/reader-locale/de/faber.toml", rels)
        # Freshly scaffolded pack immediately loads and passes default validation.
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "de", en_pack, set(), strict_intrinsics=True)
        self.assertEqual(errors, [])
        # Re-running without --force creates nothing.
        self.assertEqual(TOOL.scaffold_locale(root, "de"), [])

    def test_placeholder_baseline_rejects_growth_and_stale_entries(self) -> None:
        root = self.make_repo(
            {
                "es": (
                    '[pack]\nid = "es"\nschema_version = 2\n\n'
                    '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
                    '[types]\nnumerus = "entero"\n\n'
                    '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
                    '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{name}\'"\n'
                    'help = "define {name} antes de usar"\n'
                )
            }
        )
        baseline_path = root / "locale" / "legacy-placeholder-baseline.toml"
        # Exact match for missing `hint` passes.
        baseline_path.write_text(
            '[differences.es]\n"SEM001.message" = { missing = ["hint"], extra = [] }\n',
            encoding="utf-8",
        )
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        self.assertEqual(errors, [])

        # Adding a new mismatch on the same baselined field STILL fails.
        (root / "locale" / "es" / "pack.toml").write_text(
            '[pack]\nid = "es"\nschema_version = 2\n\n'
            '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
            '[types]\nnumerus = "entero"\n\n'
            '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
            '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{wrong}\'"\n'
            'help = "define {name} antes de usar"\n',
            encoding="utf-8",
        )
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        self.assertTrue(
            any("grew beyond baseline" in e for e in errors),
            f"expected growth error, got: {errors}",
        )

        # Fixing the field while keeping the baseline entry fails as stale.
        (root / "locale" / "es" / "pack.toml").write_text(
            '[pack]\nid = "es"\nschema_version = 2\n\n'
            '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
            '[types]\nnumerus = "entero"\n\n'
            '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
            '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{name}\'{?hint|; prueba {hint}|}"\n'
            'help = "define {name} antes de usar"\n',
            encoding="utf-8",
        )
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        self.assertTrue(
            any("stale legacy placeholder baseline" in e for e in errors),
            f"expected stale error, got: {errors}",
        )

        # Referencing an absent field also fails as stale.
        baseline_path.write_text(
            '[differences.es]\n"SEM999.message" = { missing = ["x"], extra = [] }\n',
            encoding="utf-8",
        )
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        self.assertTrue(
            any("SEM999.message: stale legacy placeholder baseline" in e for e in errors),
            f"expected absent-field stale error, got: {errors}",
        )

    def test_deprecated_tables_validated(self) -> None:
        root = self.make_repo(
            {
                "es": (
                    '[pack]\nid = "es"\nschema_version = 2\n\n'
                    '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
                    '[types]\nnumerus = "entero"\n\n'
                    '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
                    '[deprecated.hyginus.keywords]\n"旧词" = "functio"\n\n'
                    '[deprecated.types]\nnum = "numerus"\n\n'
                    '[deprecated.hyginus.intrinsics]\npush = "appende"\n\n'
                    '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{name}\'{?hint|; prueba {hint}|}"\n'
                    'help = "define {name} antes de usar ({{literal}})"\n'
                )
            }
        )
        en_pack = TOOL.load_pack(root, "en")
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        self.assertEqual(errors, [])

        # Unknown edition and active collision are both rejected.
        (root / "locale" / "es" / "pack.toml").write_text(
            '[pack]\nid = "es"\nschema_version = 2\n\n'
            '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
            '[types]\nnumerus = "entero"\n\n'
            '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
            '[deprecated.unknown_ed.keywords]\nold_fn = "functio"\n\n'
            '[deprecated.hyginus.keywords]\n"función" = "functio"\n\n'
            '[diagnostics.SEM001]\nmessage = "nombre desconocido \'{name}\'{?hint|; prueba {hint}|}"\n'
            'help = "define {name} antes de usar ({{literal}})"\n',
            encoding="utf-8",
        )
        errors, _ = TOOL.validate_pack(root, "es", en_pack, set())
        joined = "\n".join(errors)
        self.assertIn("unknown edition 'unknown_ed'", joined)
        self.assertIn("collides with active [keywords] spelling", joined)

    def test_norma_library_fragment_rejects_omitted_sink_types(self) -> None:
        root = self.make_repo()
        TOOL.scaffold_locale(root, "de")
        en_pack = TOOL.load_pack(root, "en")
        # Scaffolded norma fragment passes integrity validation.
        errors, _ = TOOL.validate_pack(root, "de", en_pack, set(), strict_intrinsics=True)
        self.assertEqual(errors, [])

        # Omitting Sink/Collector type rows while declaring Sink methods must fail.
        norma_pack = root / "native" / "norma" / "locale" / "de" / "pack.toml"
        norma_pack.write_text(
            '[pack]\nid = "de"\nschema_version = 2\n\n'
            '[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "sink"\nsurface = "einspeisen"\n\n'
            '[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "sink"\nsurface = "einspeisen"\n',
            encoding="utf-8",
        )
        errors, _ = TOOL.validate_pack(root, "de", en_pack, set(), strict_intrinsics=True)
        joined = "\n".join(errors)
        self.assertIn("without declaring kind = 'type', canonical = 'Sink'", joined)
        self.assertIn("missing required norma:sink type row `Sink`", joined)
        self.assertIn("missing required norma:sink type row `Collector`", joined)


    def make_sharded_pack(self) -> tuple[Path, Path]:
        """A `locale/<id>/` directory whose diagnostics sit in two shards."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        pdir = root / "locale" / "xx"
        (pdir / "diagnostics").mkdir(parents=True)
        (pdir / "pack.toml").write_text(
            '[pack]\nid = "xx"\nschema_version = 2\n\n'
            '[diagnostics.E0001]\nmessage = "one"\nhelp = "pack help"\n',
            encoding="utf-8",
        )
        (pdir / "diagnostics" / "b.toml").write_text(
            '[diagnostics.E0003]\nmessage = "three"\n', encoding="utf-8"
        )
        (pdir / "diagnostics" / "a.toml").write_text(
            '[diagnostics.E0002]\nmessage = "two"\n', encoding="utf-8"
        )
        (pdir / "diagnostics" / "notes.md").write_text("not a shard", encoding="utf-8")
        return root, pdir

    def test_diagnostic_shards_merge_in_sorted_filename_order(self) -> None:
        root, pdir = self.make_sharded_pack()
        pack = TOOL.load_pack(root, "xx")
        # `a.toml` is read before `b.toml` regardless of the pack row's order.
        self.assertEqual(list(pack["diagnostics"]), ["E0001", "E0002", "E0003"])
        self.assertEqual(
            pack["diagnostics"]["E0001"], {"message": "one", "help": "pack help"}
        )
        self.assertEqual(pack["diagnostics"]["E0003"], {"message": "three"})

        # Only `<dir>/pack.toml` owns a shard directory.
        (pdir / "copy.toml").write_text(
            (pdir / "pack.toml").read_text(encoding="utf-8"), encoding="utf-8"
        )
        lone = TOOL.load_pack_document(pdir / "copy.toml")
        self.assertEqual(list(lone["diagnostics"]), ["E0001"])

    def test_empty_diagnostic_shard_merges_with_no_rows(self) -> None:
        root, pdir = self.make_sharded_pack()
        # An empty/comments-only shard is valid (the Rust loader accepts it)
        # and contributes no rows.
        (pdir / "diagnostics" / "c.toml").write_text(
            "# no rows yet\n", encoding="utf-8"
        )
        pack = TOOL.load_pack(root, "xx")
        self.assertEqual(list(pack["diagnostics"]), ["E0001", "E0002", "E0003"])

    def test_diagnostic_shard_repeating_a_code_is_refused(self) -> None:
        _, pdir = self.make_sharded_pack()
        shards = pdir / "diagnostics"

        # Across two shards: the later file in sorted order is named.
        (shards / "b.toml").write_text(
            '[diagnostics.E0002]\nmessage = "again"\n', encoding="utf-8"
        )
        with self.assertRaisesRegex(
            TOOL.PackShardError, r"b\.toml: repeats diagnostic code E0002"
        ):
            TOOL.load_pack_document(pdir / "pack.toml")

        # Across pack.toml and a shard.
        (shards / "b.toml").write_text(
            '[diagnostics.E0001]\nmessage = "again"\n', encoding="utf-8"
        )
        with self.assertRaisesRegex(
            TOOL.PackShardError, r"b\.toml: repeats diagnostic code E0001"
        ):
            TOOL.load_pack_document(pdir / "pack.toml")

    def test_diagnostic_shard_with_foreign_table_or_bad_toml_is_refused(self) -> None:
        _, pdir = self.make_sharded_pack()
        shards = pdir / "diagnostics"

        (shards / "a.toml").write_text(
            '[keywords]\nair = "aire"\n\n[diagnostics.E0002]\nmessage = "two"\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            TOOL.PackShardError, r"a\.toml: top-level \[keywords\] is not allowed"
        ):
            TOOL.load_pack_document(pdir / "pack.toml")

        (shards / "a.toml").write_text(
            "[diagnostics.E0002]\nmessage = 'two'\nmessage = 'twice'\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(TOOL.PackShardError, r"a\.toml: cannot read diagnostic shard"):
            TOOL.load_pack_document(pdir / "pack.toml")


def translate_rows(rows: dict) -> dict:
    """Mark every text field of `[diagnostics.*]` rows as translated.

    Placeholders are kept; single quotes become backticks, as the prose gate
    requires of translated rows (the fixture's English rows still carry them).
    """
    out: dict = {}
    for code, row in rows.items():
        translated: dict = {}
        for key, value in row.items():
            if key == "issues" and isinstance(value, dict):
                translated[key] = {name: translate_rows({"x": issue_row})["x"] for name, issue_row in value.items()}
            elif isinstance(value, str):
                translated[key] = f"[es] {value.replace(chr(39), '`')}"
            else:
                translated[key] = value
        out[code] = translated
    return out


def render_rows(rows: dict) -> str:
    lines: list[str] = []
    for code, row in rows.items():
        lines.extend(TOOL.render_toml_table(f"diagnostics.{code}", row))
        lines.append("")
    return "\n".join(lines)


SHARD_01 = "01-E0001-E0249"
SHARD_08 = "08-E1750-plus-I-W-ERR"
CANONICAL_SHARDS = (
    "01-E0001-E0249",
    "02-E0250-E0499",
    "03-E0500-E0749",
    "04-E0750-E0999",
    "05-E1000-E1249",
    "06-E1250-E1499",
    "07-E1500-E1749",
    "08-E1750-plus-I-W-ERR",
)


# A registered, fully translated pack that passes every gate in the fixtures.
ES_PACK = (
    '[pack]\nid = "es"\nschema_version = 2\n\n'
    '[keywords]\nfunctio = "función"\nante = "exclusivo"\nscan_exclusive = "exclusivo"\n\n'
    '[types]\nnumerus = "entero"\n\n'
    '[intrinsics]\nlongitudo = "longitud"\nappende = "añadir"\n\n' + LLM("es") +
    '[diagnostics.SEM001]\nmessage = "nombre desconocido `{name}`{?hint|; prueba {hint}|}"\n'
    'help = "define {name} antes de usar ({{literal}})"\n'
)


class DiagnosticShardTests(unittest.TestCase):
    """Shard partition, `extract-shard` and `validate-shard`."""

    def make_shard_repo(self) -> Path:
        """A fixture whose `en` pack owns rows in several buckets, one with `issues`."""
        root = LocalePackToolTests.make_repo(self)
        (root / "locale" / "en" / "pack.toml").write_text(
            '[pack]\nid = "en"\nschema_version = 2\n\n'
            '[keywords]\nfunctio = "fn"\nante = "exclusive"\nscan_exclusive = "exclusive"\n\n'
            '[types]\nnumerus = "int"\n\n'
            '[intrinsics]\nlongitudo = "len"\nappende = "append"\n\n' + LLM("en") +
            '[diagnostics.E0001]\nmessage = "unknown name \'{name}\'"\nhelp = "define {name} before use"\n\n'
            '[diagnostics.E0002]\nmessage = "kernel annotation is not attached to a kernel"\nhelp = "place it above a kernel"\n\n'
            '[diagnostics.E0002.issues.detached]\nmessage = "annotation `{anno}` is detached"\nhelp = "attach `{anno}`"\n\n'
            '[diagnostics.E0249]\nmessage = "edge of the first bucket"\nhelp = "first bucket"\n\n'
            '[diagnostics.E0250]\nmessage = "start of the second bucket"\nhelp = "second bucket"\n\n'
            '[diagnostics.E1750]\nmessage = "training gradient slot"\nhelp = "use a supported layout"\n\n'
            '[diagnostics.ERR001]\nmessage = "package failed"\nhelp = "see the build log"\n\n'
            '[diagnostics.W0001]\nmessage = "unused {name}"\nhelp = "remove or use {name}"\n\n'
            '[diagnostics.ERR002]\nmessage = "{detail}"\nhelp = "{reason}"\n',
            encoding="utf-8",
        )
        return root

    def en_rows(self, root: Path, shard: str) -> dict:
        en_diagnostics = TOOL.load_pack(root, "en")["diagnostics"]
        return {code: en_diagnostics[code] for code in TOOL.shard_codes({"diagnostics": en_diagnostics}, shard)}

    def write_shard(self, root: Path, shard: str, rows: dict, *, staged: bool = True) -> Path:
        path = TOOL.diagnostic_shard_path(root, "xx", shard, staged=staged)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_rows(rows), encoding="utf-8")
        return path

    def test_shards_partition_the_live_en_pack_exactly_once(self) -> None:
        root = TOOL_PATH.parent.parent
        en_codes = set(TOOL.load_pack(root, "en")["diagnostics"])
        buckets = TOOL.partition_diagnostic_codes(en_codes)
        self.assertEqual(tuple(buckets), CANONICAL_SHARDS)
        self.assertEqual(TOOL.DIAGNOSTIC_SHARDS, CANONICAL_SHARDS)
        seen = [code for codes in buckets.values() for code in codes]
        self.assertEqual(len(seen), len(set(seen)), "a code landed in two shards")
        self.assertEqual(set(seen), en_codes)
        self.assertTrue(all(buckets.values()), {name: len(rows) for name, rows in buckets.items()})
        expected = {
            "E0001": "01-E0001-E0249",
            "E0249": "01-E0001-E0249",
            "E0250": "02-E0250-E0499",
            "E1749": "07-E1500-E1749",
            "E1750": SHARD_08,
            "E9999": SHARD_08,
            "E0000": SHARD_08,
            "ERR001": SHARD_08,
            "I0001": SHARD_08,
            "W0001": SHARD_08,
            "SEM001": SHARD_08,
        }
        for code, shard in expected.items():
            self.assertEqual(TOOL.shard_for_code(code), shard, code)

    def test_extract_shard_prints_the_exact_en_slice(self) -> None:
        root = TOOL_PATH.parent.parent
        en_diagnostics = TOOL.load_pack(root, "en")["diagnostics"]
        for shard in CANONICAL_SHARDS:
            with self.subTest(shard=shard):
                text = TOOL.extract_shard_toml(root, shard)
                data = tomllib.loads(text)
                self.assertEqual(set(data), {"diagnostics"})
                codes = TOOL.shard_codes({"diagnostics": en_diagnostics}, shard)
                self.assertEqual(list(data["diagnostics"]), codes)
                self.assertEqual(data["diagnostics"], {code: en_diagnostics[code] for code in codes})
                self.assertTrue(text.startswith(f"# Diagnostic shard `{shard}`: the {len(codes)} "))

        command = [sys.executable, str(TOOL_PATH), "extract-shard", SHARD_08]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = TOOL.extract_shard_toml(root, SHARD_08)
        self.assertEqual(result.stdout, expected)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "diagnostics" / f"{SHARD_08}.toml"
            result = subprocess.run(
                [*command, "--out", str(out)], capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(out.read_text(encoding="utf-8"), expected)
            self.assertIn(f"wrote {out} ({len(tomllib.loads(expected)['diagnostics'])} codes)", result.stdout)
        result = subprocess.run(
            [sys.executable, str(TOOL_PATH), "extract-shard", "bogus"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("extract-shard: unknown shard 'bogus'", result.stderr)

    def test_validate_shard_accepts_a_complete_translation(self) -> None:
        root = self.make_shard_repo()
        for shard in CANONICAL_SHARDS:
            rows = translate_rows(self.en_rows(root, shard))
            if not rows:
                continue
            self.write_shard(root, shard, rows)
            errors, count, exempted = TOOL.validate_shard(root, "xx", shard, staged=True)
            self.assertEqual(errors, [], shard)
            self.assertEqual((count, exempted), (len(rows), 0))

        # Without --staged the same rows are read under locale/<id>/diagnostics/.
        registered = root / "locale" / "xx"
        registered.mkdir()
        shutil.move(str(root / "locale" / "staging" / "xx" / "diagnostics"), registered / "diagnostics")
        errors, count, _ = TOOL.validate_shard(root, "xx", SHARD_01)
        self.assertEqual((errors, count), ([], 3))

    def test_validate_shard_rejects_coverage_field_and_prose_defects(self) -> None:
        root = self.make_shard_repo()
        en_rows = self.en_rows(root, SHARD_01)
        label = f"locale/staging/xx/diagnostics/{SHARD_01}.toml"

        def check(rows: dict) -> list[str]:
            self.write_shard(root, SHARD_01, rows)
            errors, _, _ = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
            return errors

        # A missing code.
        rows = translate_rows(en_rows)
        del rows["E0002"]
        self.assertEqual(check(rows), [f"{label}: missing diagnostic code E0002"])
        # A code owned by another shard, and one en does not have at all.
        rows = translate_rows(en_rows)
        rows["E0250"] = translate_rows(self.en_rows(root, "02-E0250-E0499"))["E0250"]
        rows["E9998"] = {"message": "nada", "help": "nada"}
        errors = check(rows)
        self.assertEqual(
            errors,
            [
                f"{label}: E9998 is absent from locale/en/pack.toml",
                f"{label}: E0250 belongs to shard 02-E0250-E0499, not this one",
            ],
        )
        # Field coverage: a missing field, a missing issue row, an unknown field, an empty text.
        rows = translate_rows(en_rows)
        del rows["E0001"]["help"]
        del rows["E0002"]["issues"]["detached"]
        rows["E0249"]["note"] = "x"
        rows["E0249"]["message"] = "  "
        self.assertEqual(
            check(rows),
            [
                f"{label}: E0001.help: missing field present in en",
                f"{label}: E0002.issues.detached.help: missing field present in en",
                f"{label}: E0002.issues.detached.message: missing field present in en",
                f"{label}: E0249.note: unknown field (only `message`, `help`, `complexity_labels` and `issues`)",
                f"{label}: E0249.message: missing or empty",
            ],
        )
        # Exact placeholder parity on the base row and on an issue row.
        rows = translate_rows(en_rows)
        rows["E0001"]["message"] = "[es] nombre desconocido `{nombre}`"
        self.assertEqual(
            check(rows),
            [f"{label}: E0001.message: placeholder mismatch (missing=['name'], extra=['nombre'])"],
        )
        rows = translate_rows(en_rows)
        rows["E0002"]["issues"]["detached"]["help"] = "[es] adjunta `{anno}` a `{kernel}`"
        self.assertEqual(
            check(rows),
            [f"{label}: E0002.issues.detached.help: placeholder mismatch (missing=[], extra=['kernel'])"],
        )
        # Prose: unbalanced backticks, a single-quoted token outside backticks.
        rows = translate_rows(en_rows)
        rows["E0001"]["help"] = "[es] define `{name} antes del uso"
        rows["E0249"]["message"] = "[es] borde del 'primer' cubo"
        self.assertEqual(
            check(rows),
            [
                f"{label}: E0001.help: has unbalanced backticks",
                f"{label}: E0249.message: uses single quotes around 'primer' (use backticks)",
            ],
        )
        # `help` must not duplicate `message`, on the base row and on an issue row.
        rows = translate_rows(en_rows)
        rows["E0249"]["help"] = rows["E0249"]["message"]
        rows["E0002"]["issues"]["detached"]["help"] = rows["E0002"]["issues"]["detached"]["message"]
        self.assertEqual(
            check(rows),
            [
                f"{label}: E0002.issues.detached.help: duplicates message verbatim",
                f"{label}: E0249.help: duplicates message verbatim",
            ],
        )

    def test_complexity_labels_render_and_validate_as_a_list_field(self) -> None:
        row = {
            "complexity_labels": ["branches/guards", "none"],
            "message": "score {score} top {top}",
            "help": "split it",
        }
        rendered = "\n".join(TOOL.render_toml_table("diagnostics.W0046", row))
        self.assertEqual(tomllib.loads(rendered), {"diagnostics": {"W0046": row}})
        en = {"W0046": row}
        translated = {"message": "puntuación {score} principales {top}", "help": "divídelo"}
        own_ok = {"W0046": {**row, **translated, "complexity_labels": ["ramas/guardas", "ninguna"]}}
        errors, _ = TOOL.validate_diagnostic_rows(en, own_ok, {"W0046"}, label="pack")
        self.assertEqual(errors, [])
        own_short = {"W0046": {**row, **translated, "complexity_labels": ["ramas/guardas"]}}
        errors, _ = TOOL.validate_diagnostic_rows(en, own_short, {"W0046"}, label="pack")
        self.assertEqual(errors, ["pack: W0046.complexity_labels: must be a list of 2 non-empty strings"])
        own_en = {"W0046": {**row, **translated, "complexity_labels": ["ramas/guardas", "none"]}}
        errors, _ = TOOL.validate_diagnostic_rows(en, own_en, {"W0046"}, label="pack")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("W0046.complexity_labels[1]: verbatim English", errors[0])

    def test_validate_shard_refuses_foreign_tables_bad_toml_and_a_missing_file(self) -> None:
        root = self.make_shard_repo()
        path = self.write_shard(root, SHARD_01, translate_rows(self.en_rows(root, SHARD_01)))
        label = f"locale/staging/xx/diagnostics/{SHARD_01}.toml"
        path.write_text('[keywords]\nair = "aire"\n' + render_rows(translate_rows(self.en_rows(root, SHARD_01))), encoding="utf-8")
        errors, count, _ = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
        self.assertEqual(errors, [f"{label}: top-level [keywords] is not allowed; shards own [diagnostics.*] only"])
        self.assertEqual(count, 3)
        path.write_text("[diagnostics.E0001]\nmessage = 'a'\nmessage = 'b'\n", encoding="utf-8")
        errors, count, _ = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
        self.assertEqual(len(errors), 1, errors)
        self.assertTrue(errors[0].startswith(f"{label}: cannot read diagnostic shard ("), errors)
        path.unlink()
        errors, count, _ = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
        self.assertEqual(count, 0)
        self.assertEqual(
            errors,
            [f"{label}: shard file not found (start from `locale-pack-tool.py extract-shard {SHARD_01}`)"],
        )

    def test_validate_shard_rejects_verbatim_english_unless_exempted(self) -> None:
        root = self.make_shard_repo()
        label = f"locale/staging/xx/diagnostics/{SHARD_08}.toml"
        # An untranslated copy of the catch-all shard.
        self.write_shard(root, SHARD_08, self.en_rows(root, SHARD_08))
        errors, count, exempted = TOOL.validate_shard(root, "xx", SHARD_08, staged=True)
        # ERR002 is pure placeholders, so its English copy is not a leftover.
        self.assertEqual((count, exempted), (4, 0))
        self.assertEqual(
            errors,
            [
                f"{label}: E1750.help: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: E1750.message: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: ERR001.help: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: ERR001.message: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: W0001.help: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: W0001.message: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
            ],
        )

        # Exempting exactly one (code, field) clears that field alone; another pack's
        # entry does not count.
        exemptions = root / "locale" / "identical-to-en"
        exemptions.mkdir()
        (exemptions / "xx.toml").write_text(
            'entry = [\n'
            '    { pack = "xx", code = "E1750", field = "message", reason = "language-neutral" },\n'
            '    { pack = "es", code = "ERR001", field = "message", reason = "language-neutral" },\n'
            "]\n",
            encoding="utf-8",
        )
        errors, count, exempted = TOOL.validate_shard(root, "xx", SHARD_08, staged=True)
        self.assertEqual((count, exempted), (4, 1))
        self.assertFalse(any("E1750.message" in error for error in errors), errors)
        self.assertTrue(any("ERR001.message: verbatim English" in error for error in errors), errors)

        # An issue row is exempted by its `issue` key, base rows by omitting it.
        rows = translate_rows(self.en_rows(root, SHARD_01))
        rows["E0002"]["issues"]["detached"]["message"] = self.en_rows(root, SHARD_01)["E0002"]["issues"]["detached"]["message"]
        rows["E0249"]["help"] = self.en_rows(root, SHARD_01)["E0249"]["help"]
        self.write_shard(root, SHARD_01, rows)
        label = f"locale/staging/xx/diagnostics/{SHARD_01}.toml"
        errors, _, exempted = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
        self.assertEqual(exempted, 0)
        self.assertEqual(
            [error for error in errors if "verbatim English" in error],
            [
                f"{label}: E0002.issues.detached.message: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
                f"{label}: E0249.help: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml",
            ],
        )
        (exemptions / "xx.toml").write_text(
            'entry = [\n'
            '    { pack = "xx", code = "E0002", issue = "detached", field = "message", reason = "language-neutral" },\n'
            '    { pack = "xx", code = "E0249", field = "help", reason = "language-neutral" },\n'
            "]\n",
            encoding="utf-8",
        )
        errors, _, exempted = TOOL.validate_shard(root, "xx", SHARD_01, staged=True)
        self.assertEqual((errors, exempted), ([], 2))


    def test_validate_shard_cli_exit_codes(self) -> None:
        root = self.make_shard_repo()
        self.write_shard(root, SHARD_01, translate_rows(self.en_rows(root, SHARD_01)))
        command = [sys.executable, str(TOOL_PATH), "validate-shard", "xx", SHARD_01, "--root", str(root)]
        result = subprocess.run([*command, "--staged"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, f"ok    locale/staging/xx/diagnostics/{SHARD_01}.toml (3 codes)\n")
        # Without --staged only locale/<id>/diagnostics/ is consulted.
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"FAIL  locale/xx/diagnostics/{SHARD_01}.toml: 1 issue(s)", result.stdout)
        self.assertIn("shard file not found", result.stdout)
        path = TOOL.diagnostic_shard_path(root, "xx", SHARD_01, staged=True)
        path.write_text(path.read_text(encoding="utf-8").replace('[diagnostics.E0001]', '[diagnostics.E0250]'), encoding="utf-8")
        result = subprocess.run([*command, "--staged"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"FAIL  locale/staging/xx/diagnostics/{SHARD_01}.toml: 2 issue(s)", result.stdout)
        self.assertIn(f"- locale/staging/xx/diagnostics/{SHARD_01}.toml: missing diagnostic code E0001", result.stdout)
        self.assertIn("E0250 belongs to shard 02-E0250-E0499, not this one", result.stdout)
        result = subprocess.run(
            [sys.executable, str(TOOL_PATH), "validate-shard", "xx", "bogus", "--staged", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("validate-shard: unknown shard 'bogus'", result.stderr)


class StagedPackTests(unittest.TestCase):
    """`scaffold --staged`, `validate --staged [--surface-only]` and gate isolation."""

    def write_all_shards(self, root: Path, locale_id: str = "xx") -> None:
        en_diagnostics = TOOL.load_pack(root, "en")["diagnostics"]
        rows = translate_rows(en_diagnostics)
        for shard in CANONICAL_SHARDS:
            codes = TOOL.shard_codes({"diagnostics": en_diagnostics}, shard)
            if not codes:
                continue
            path = TOOL.diagnostic_shard_path(root, locale_id, shard, staged=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_rows({code: rows[code] for code in codes}), encoding="utf-8")

    def test_scaffold_staged_touches_only_the_staging_tree(self) -> None:
        root = LocalePackToolTests.make_repo(self)
        registry_before = (root / "locale" / "registry.toml").read_bytes()
        created = TOOL.scaffold_locale(root, "xx", staged=True)
        self.assertEqual(
            {path.relative_to(root).as_posix() for path in created},
            {
                "locale/staging/xx/pack.toml",
                "locale/staging/xx/reader-locale.md",
                "locale/staging/xx/exemplars/salve-munde.xx.fab",
                "locale/staging/xx/diagnostics",
            },
        )
        self.assertEqual(list((root / "locale" / "staging" / "xx" / "diagnostics").iterdir()), [])
        for untouched in ("locale/xx", "locale/identical-to-en/xx.toml", "lib", "corpus"):
            self.assertFalse((root / untouched).exists(), untouched)
        self.assertEqual((root / "locale" / "registry.toml").read_bytes(), registry_before)
        pack = TOOL.load_pack_document(root / "locale" / "staging" / "xx" / "pack.toml")
        self.assertEqual(pack["pack"], {"id": "xx", "schema_version": 2})
        self.assertEqual(pack["diagnostics"], {})
        self.assertEqual(
            pack["keywords"], {**TOOL.load_pack(root, "en")["keywords"], "conversion": "convert_kw"}
        )
        self.assertEqual(pack["llm"]["exemplars"], ["./exemplars/salve-munde.xx.fab"])
        self.assertTrue((root / "locale" / "staging" / "xx" / "exemplars" / "salve-munde.xx.fab").is_file())
        # Re-running creates nothing and does not report the directory again.
        self.assertEqual(TOOL.scaffold_locale(root, "xx", staged=True), [])
        # The registered scaffold still writes the registered tree, with its E0576 row.
        created = TOOL.scaffold_locale(root, "yy")
        self.assertIn(root / "locale" / "yy" / "pack.toml", created)
        self.assertFalse((root / "locale" / "yy" / "diagnostics").exists())
        self.assertNotIn("diagnostics", TOOL.load_pack_document(root / "locale" / "yy" / "pack.toml"))

    def test_validate_staged_surface_only_then_full(self) -> None:
        root = LocalePackToolTests.make_repo(self)
        TOOL.scaffold_locale(root, "xx", staged=True)
        en_pack = TOOL.load_pack(root, "en")
        # Surface only: nothing diagnostic is required yet.
        errors, underscores = TOOL.validate_pack(root, "xx", en_pack, set(), staged=True, surface_only=True)
        self.assertEqual(errors, [])
        # (The starter copies en\'s `scan_exclusive` keyword, hence one underscore.)
        self.assertEqual(underscores, {"keywords": 1, "types": 0, "intrinsics": 0})
        # The full staged validation demands every en code.
        errors, _ = TOOL.validate_pack(root, "xx", en_pack, set(), staged=True)
        self.assertEqual(errors, ["locale/staging/xx: missing diagnostic code SEM001"])
        # One translated shard completes it; the empty shard directory merged as nothing before.
        self.write_all_shards(root)
        self.assertEqual(TOOL.validate_pack(root, "xx", en_pack, set(), staged=True), ([], {"keywords": 1, "types": 0, "intrinsics": 0}))
        # A surface defect is caught by --surface-only too.
        pack_path = root / "locale" / "staging" / "xx" / "pack.toml"
        pack_path.write_text(
            pack_path.read_text(encoding="utf-8").replace(LLM("xx"), "\n"), encoding="utf-8"
        )
        errors, _ = TOOL.validate_pack(root, "xx", en_pack, set(), staged=True, surface_only=True)
        self.assertEqual(errors, ["[llm] is missing or empty (needs `system_prompt_snippet` and `exemplars`)"])
        # A code repeated between pack.toml and a shard is refused like the Rust loader.
        pack_path.write_text(
            pack_path.read_text(encoding="utf-8")
            + LLM("xx")
            + '[diagnostics.SEM001]\nmessage = "[es] otra vez"\nhelp = "[es] otra vez"\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(TOOL.PackShardError, r"08-E1750-plus-I-W-ERR\.toml: repeats diagnostic code SEM001"):
            TOOL.validate_pack(root, "xx", en_pack, set(), staged=True)
        # A verbatim English shard passes the shard file check only when exempted.
        shutil.rmtree(root / "locale" / "staging" / "xx" / "diagnostics")
        pack_path.write_text(
            pack_path.read_text(encoding="utf-8").split("[diagnostics.SEM001]")[0], encoding="utf-8"
        )
        en_diagnostics = en_pack["diagnostics"]
        path = TOOL.diagnostic_shard_path(root, "xx", SHARD_08, staged=True)
        path.parent.mkdir(parents=True)
        translated = translate_rows(en_diagnostics)
        translated["SEM001"]["help"] = en_diagnostics["SEM001"]["help"]
        path.write_text(render_rows(translated), encoding="utf-8")
        self.assertEqual(
            TOOL.validate_pack(root, "xx", en_pack, set(), staged=True)[0],
            [
                "locale/staging/xx: SEM001.help: verbatim English (identical to locale/en/pack.toml); "
                "translate it or exempt it in locale/identical-to-en/<id>.toml"
            ],
        )
        (root / "locale" / "identical-to-en").mkdir()
        (root / "locale" / "identical-to-en" / "xx.toml").write_text(
            'entry = [\n'
            '    { pack = "xx", code = "SEM001", field = "help", reason = "language-neutral" },\n'
            "]\n",
            encoding="utf-8",
        )
        self.assertEqual(TOOL.validate_pack(root, "xx", en_pack, set(), staged=True)[0], [])

    def test_validate_staged_cli(self) -> None:
        root = LocalePackToolTests.make_repo(self, {"es": ES_PACK})
        TOOL.scaffold_locale(root, "xx", staged=True)
        validate = [sys.executable, str(TOOL_PATH), "validate"]
        result = subprocess.run([*validate, "xx", "--staged", "--surface-only", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "ok    xx (staged) surface-only\n")
        result = subprocess.run([*validate, "xx", "--staged", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout,
            "FAIL  xx (staged): 1 issue(s)\n  - locale/staging/xx: missing diagnostic code SEM001\n",
        )
        # A staged id is not a registered one.
        result = subprocess.run([*validate, "xx", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL  xx: 1 issue(s)", result.stdout)
        self.assertIn("- locale/xx/pack.toml: not found", result.stdout)
        result = subprocess.run([*validate, "nope", "--staged", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("- locale/staging/nope/pack.toml: not found", result.stdout)
        # --all --staged walks every staged pack.
        self.write_all_shards(root)
        result = subprocess.run([*validate, "--all", "--staged", "--strict-intrinsics", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "ok    xx (staged)\n")
        # The registered set is unchanged by the staged tree.
        result = subprocess.run([*validate, "--all", "--root", str(root)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "ok    en\nok    es\n")

    def test_scaffold_staged_cli(self) -> None:
        root = LocalePackToolTests.make_repo(self)
        result = subprocess.run(
            [sys.executable, str(TOOL_PATH), "scaffold", "xx", "--staged", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [line for line in result.stdout.splitlines() if line.startswith("created ")],
            [
                "created locale/staging/xx/pack.toml",
                "created locale/staging/xx/reader-locale.md",
                "created locale/staging/xx/exemplars/salve-munde.xx.fab",
                "created locale/staging/xx/diagnostics/",
            ],
        )
        self.assertIn("extract-shard", result.stdout)
        self.assertFalse((root / "locale" / "identical-to-en" / "xx.toml").exists())

    def test_staged_tree_is_invisible_to_registered_pack_gates(self) -> None:
        root = LocalePackToolTests.make_repo(self, {"es": ES_PACK})
        # A half-finished staged pack: missing surface keys, English rows, no registry entry.
        staged = root / "locale" / "staging" / "zz"
        (staged / "diagnostics").mkdir(parents=True)
        (staged / "pack.toml").write_text('[pack]\nid = "zz"\n[keywords]\nfunctio = "fn"\n', encoding="utf-8")
        en_diagnostics = TOOL.load_pack(root, "en")["diagnostics"]
        (staged / "diagnostics" / f"{SHARD_08}.toml").write_text(
            render_rows({code: en_diagnostics[code] for code in TOOL.shard_codes({"diagnostics": en_diagnostics}, SHARD_08)}),
            encoding="utf-8",
        )
        with self.assertRaises(FileNotFoundError):
            TOOL.load_pack(root, "zz")

        gate = Path(__file__).resolve().with_name("check-locale-pack-parity")
        result = subprocess.run([sys.executable, str(gate), "--locale", str(root / "locale")], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("zz", result.stdout)

        spec = importlib.util.spec_from_file_location(
            "check_diagnostic_prose_style", Path(__file__).resolve().with_name("check-diagnostic-prose-style.py")
        )
        prose = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prose)
        self.assertEqual(prose.check_all_packs(root), ([], 2, 0))

        # `locale_schema_test::embedded_locale_registry_matches_workspace_pack_dirs`
        # lists `locale/<id>/` directories that own a `pack.toml`; `staging` owns none.
        disk_ids = sorted(path.name for path in (root / "locale").iterdir() if (path / "pack.toml").is_file())
        self.assertEqual(disk_ids, ["en", "es"])
        self.assertEqual(TOOL.load_registry_ids(root), ["en", "es"])


class DecoupledSweepWorkflowTests(unittest.TestCase):
    def make_decoupled_repo(self) -> Path:
        en_pack = """[pack]
id = "en"
schema_version = 2

[keywords]
functio = "fn"
si = "if"
flumen = "stream"

[types]
textus = "string"
rationalis = "rational"

[llm]
system_prompt_snippet = "en"
exemplars = ["./exemplars/salve-munde.en.fab"]

[intrinsics]
longitudo = "length"
prospectus_octetorum = "bytes_view"

[diagnostics.E0001]
message = "bad token"
help = "fix token"

[diagnostics.E1900]
message = "new error"
help = "fix new error"
"""
        la_pack = """[pack]
id = "la"
schema_version = 2

[keywords]
functio = "functio"
si = "si"
flumen = "flumen"

[types]
textus = "textus"
rationalis = "rationalis"

[llm]
system_prompt_snippet = "la"
exemplars = ["./exemplars/salve-munde.la.fab"]

[diagnostics.E0001]
message = "signum malum"
help = "corrige signum"

[diagnostics.E1900]
message = "error novus"
help = "corrige errorem novum"
"""
        # Translated monolithic pack `es` lags behind `en` on `flumen`, `rationalis`,
        # `prospectus_octetorum`, and `E1900`.
        es_pack = """[pack]
id = "es"
schema_version = 2

[keywords]
functio = "funcion"
si = "si"

[types]
textus = "cadena"

[llm]
system_prompt_snippet = "es"
exemplars = ["./exemplars/salve-munde.es.fab"]

[intrinsics]
longitudo = "longitud"

[diagnostics.E0001]
message = "token invalido"
help = "corrige el token"
"""
        # Translated sharded pack `he` lags on `E1900` only.
        he_pack = """[pack]
id = "he"
schema_version = 2

[keywords]
functio = "פונקציה"
si = "אם"
flumen = "זרם"

[types]
textus = "מחרוזת"
rationalis = "רציונלי"

[llm]
system_prompt_snippet = "he"
exemplars = ["./exemplars/salve-munde.he.fab"]

[intrinsics]
longitudo = "אורך"
prospectus_octetorum = "תצוגת_בתים"
"""
        he_shard_01 = """[diagnostics.E0001]
message = "אסימון שגוי"
help = "תקן את האסימון"
"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for loc, text in (("en", en_pack), ("la", la_pack), ("es", es_pack), ("he", he_pack)):
            loc_dir = root / "locale" / loc
            loc_dir.mkdir(parents=True, exist_ok=True)
            (loc_dir / "pack.toml").write_text(text, encoding="utf-8")
        registry = """schema_version = 1

[[locales]]
id = "en"
role = "core"
detectable = true
render_ebnf = true

[[locales]]
id = "es"
role = "translated"
detectable = true
render_ebnf = false

[[locales]]
id = "he"
role = "translated"
detectable = true
render_ebnf = false

[[locales]]
id = "la"
role = "core"
detectable = true
render_ebnf = false
"""
        (root / "locale" / "registry.toml").write_text(registry, encoding="utf-8")
        (root / "locale" / "he" / "diagnostics").mkdir()
        (root / "locale" / "he" / "diagnostics" / "01-E0001-E0249.toml").write_text(
            he_shard_01, encoding="utf-8"
        )
        return root

    def test_validate_defers_translated_missing_keys_until_strict_parity(self) -> None:
        root = self.make_decoupled_repo()
        # Default coding-PR validation passes even though `es` lags `en`.
        res = subprocess.run(
            [sys.executable, str(TOOL_PATH), "validate", "--all", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

        # Strict parity mode catches every missing key in `es`.
        strict = subprocess.run(
            [sys.executable, str(TOOL_PATH), "validate", "--all", "--strict-parity", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(strict.returncode, 1)
        self.assertIn("flumen", strict.stdout)
        self.assertIn("rationalis", strict.stdout)
        self.assertIn("prospectus_octetorum", strict.stdout)

        # Core pack `la` still fails immediately if missing a key even without --strict-parity.
        la_path = root / "locale" / "la" / "pack.toml"
        la_path.write_text(la_path.read_text(encoding="utf-8").replace('flumen = "flumen"\n', ""), encoding="utf-8")
        core_fail = subprocess.run(
            [sys.executable, str(TOOL_PATH), "validate", "la", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(core_fail.returncode, 1)
        self.assertIn("flumen", core_fail.stdout)

    def test_pending_reports_surface_and_diagnostics_with_shard_targets(self) -> None:
        import json

        root = self.make_decoupled_repo()
        res = subprocess.run(
            [sys.executable, str(TOOL_PATH), "pending", "--all", "--json", "--fail-if-pending", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 1, res.stderr)
        payload = json.loads(res.stdout)
        self.assertEqual(payload["schema"], "locale-pending/v1")
        self.assertEqual(payload["locales_with_pending"], 2)
        self.assertEqual(payload["total_pending"], 5)

        es = payload["locales"]["es"]
        self.assertEqual([item["key"] for item in es["keywords"]], ["flumen"])
        self.assertEqual([item["key"] for item in es["types"]], ["rationalis"])
        self.assertEqual([item["key"] for item in es["intrinsics"]], ["prospectus_octetorum"])
        self.assertEqual(len(es["diagnostics"]), 1)
        self.assertEqual(es["diagnostics"][0]["code"], "E1900")
        self.assertEqual(es["diagnostics"][0]["target_file"], "locale/es/pack.toml")

        he = payload["locales"]["he"]
        self.assertTrue(he["sharded"])
        self.assertEqual(he["diagnostics"][0]["code"], "E1900")
        self.assertEqual(he["diagnostics"][0]["target_file"], "locale/he/diagnostics/08-E1750-plus-I-W-ERR.toml")

    def test_prune_removes_orphaned_surface_and_sharded_diagnostics(self) -> None:
        root = self.make_decoupled_repo()
        # Add an orphaned keyword and retired diagnostic in `es` and a retired diagnostic in `he` shard.
        es_path = root / "locale" / "es" / "pack.toml"
        es_path.write_text(
            es_path.read_text(encoding="utf-8").replace(
                'si = "si"\n', 'si = "si"\nretired_kw = "viejo"\n'
            )
            + '\n[diagnostics.E9999]\nmessage = "viejo"\nhelp = "quitar"\n',
            encoding="utf-8",
        )
        he_shard = root / "locale" / "he" / "diagnostics" / "01-E0001-E0249.toml"
        he_shard.write_text(
            he_shard.read_text(encoding="utf-8")
            + '\n[diagnostics.E9998]\nmessage = "ישן"\nhelp = "להסיר"\n',
            encoding="utf-8",
        )

        # Dry run reports orphans without editing files.
        dry = subprocess.run(
            [sys.executable, str(TOOL_PATH), "prune", "--all", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
        self.assertIn("would prune locale/es/pack.toml", dry.stdout)
        self.assertIn("would prune locale/he/diagnostics/01-E0001-E0249.toml", dry.stdout)
        self.assertIn("E9999", es_path.read_text(encoding="utf-8"))

        # --write removes the orphaned keys and diagnostic blocks cleanly.
        apply = subprocess.run(
            [sys.executable, str(TOOL_PATH), "prune", "--all", "--write", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(apply.returncode, 0, apply.stdout + apply.stderr)
        self.assertNotIn("retired_kw", es_path.read_text(encoding="utf-8"))
        self.assertNotIn("E9999", es_path.read_text(encoding="utf-8"))
        self.assertNotIn("E9998", he_shard.read_text(encoding="utf-8"))
        # Remaining valid rows are intact and pass validate.
        val = subprocess.run(
            [sys.executable, str(TOOL_PATH), "validate", "--all", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(val.returncode, 0, val.stdout + val.stderr)


if __name__ == "__main__":
    unittest.main()
