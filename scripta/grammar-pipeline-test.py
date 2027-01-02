#!/usr/bin/env python3
"""Fixture tests for scripta/grammar-pipeline.py (GSD-1 audit + locale substitution)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("grammar-pipeline.py")
AUDIT = Path(__file__).with_name("audit-exempla-frontmatter.py")
CHECK = Path(__file__).with_name("check-grammar")
TAG_CHECK = Path(__file__).with_name("check-grammar-tags")
FINDINGS = Path(__file__).with_name("grammar-pipeline-findings.json")
DIALECT = Path(__file__).with_name("fixtures") / "grammar" / "dialect-1.fg"
GLYPH_REGION_END_RE = re.compile(r"^@[A-Za-z_][A-Za-z0-9_-]*(?:\s+|$)")
PROD_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:::=|:=)")

LAWFUL_MD = """# Grammar

```ebnf
fabFile := statement*
statement := annotation* statementCore
statementCore := returnStmt | exprStmt
returnStmt := 'redde' expression?
exprStmt := expression
expression := IDENTIFIER
annotation := '@' IDENTIFIER
```

## Keyword Reference

| Category | Faber | Meaning |
| --- | --- | --- |
| Control | `redde` | return |
| Endpoints | `casu` | case |
"""

SINFUL_MD = """# Grammar

```ebnf
fabFile       := frontmatter? program
frontmatter   := FRONTMATTER_DELIMITER NEWLINE TOML_LINES FRONTMATTER_DELIMITER NEWLINE?
program       := statement*
statement     := annotation* statementCore
statementCore := returnStmt | exprStmt
returnStmt    := 'redde' expression?
exprStmt      := expression
expression    := IDENTIFIER | NUMBER | STRING | NATURAL | WIDTH_MARKER
parameter     := 'ceteri'? IDENTIFIER ('ut' IDENTIFIER)?
importSugar   := 'omnia' | 'ex' | 'de' | 'per' | 'ab'
returnAwaitStmt := 'reddet' expression
awaitDiscardStmt := 'exspecta' expression
yieldStmt     := 'cede' expression
defaultCase   := 'ceterum' statement
```

## Keyword Reference

| Category | Faber | Meaning |
| --- | --- | --- |
| Control | `redde` | return |
| Switch | `elige` / `casu` | switch / case |
| Loop | `itera ex...fixum` | for-of |
| Async | `reddet` | await-return |
| | `exspecta` | await-discard |
| | `cede` | yield |
"""

COMMA_MD = """# Grammar

```ebnf
fabFile := list
list := item (',' item)* ','?
item := IDENTIFIER
```
"""

ZH_HANT_MD = """# Locale

```ebnf
fabFile       := frontmatter? program
frontmatter   := '+++' NEWLINE tomlBody NEWLINE '+++' NEWLINE?
program       := statement*
statement     := importDecl | varDecl | funcDecl
               | assertStmt | requiritStmt | outputStmt | adStmt | incipitStmt
blockStmt     := '{' statement* '}'
enumDecl      := IDENTIFIER '{' item (',' item)* ','? '}'
```
"""


def load_pipeline():
    spec = importlib.util.spec_from_file_location("grammar_pipeline", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_audit():
    spec = importlib.util.spec_from_file_location("audit_exempla_frontmatter", AUDIT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {AUDIT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def names(rows: list[dict], key: str = "name") -> set[str]:
    return {row[key] for row in rows}


class GrammarPipelineFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()

    def audit(self, markdown: str, *, locales: list[tuple[str, str]] | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            ebnf = Path(tmp) / "EBNF.md"
            ebnf.write_text(markdown, encoding="utf-8")
            locale_files = []
            for rel, text in locales or []:
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                locale_files.append((path, text))
            return self.pipeline.audit_markdown(
                markdown,
                ebnf_path=ebnf,
                locale_files=locale_files,
            )

    def test_lawful_fixture_has_no_orphans_or_comma_variance(self) -> None:
        payload = self.audit(LAWFUL_MD)
        self.assertEqual(payload["orphans"], [])
        self.assertEqual(payload["comma_variance"], [])
        self.assertEqual(payload["locale_drift"], [])
        self.assertNotIn("casu", names(payload["keyword_gaps"], "literal"))

    def test_orphans_include_defined_not_reachable_await_yield(self) -> None:
        payload = self.audit(SINFUL_MD)
        orphan_names = names(payload["orphans"])
        for name in self.pipeline.VERIFIED_ORPHANS:
            self.assertIn(name, orphan_names)
        by_name = {row["name"]: row for row in payload["orphans"]}
        self.assertEqual(by_name["returnAwaitStmt"]["keyword"], "reddet")
        self.assertEqual(by_name["awaitDiscardStmt"]["keyword"], "exspecta")
        self.assertEqual(by_name["yieldStmt"]["keyword"], "cede")

    def test_undefined_terminals_include_verified_eight(self) -> None:
        payload = self.audit(SINFUL_MD)
        terminals = {row["name"]: row["refs"] for row in payload["undefined_terminals"]}
        for name in self.pipeline.VERIFIED_UNDEFINED_TERMINALS:
            self.assertIn(name, terminals)
            self.assertGreater(terminals[name], 0)
        self.assertEqual(
            terminals["IDENTIFIER"] + terminals["WIDTH_MARKER"],
            terminals["IDENTIFIER"] + 1,
        )

    def test_keyword_gaps_flag_standalone_ex_not_casu(self) -> None:
        payload = self.audit(SINFUL_MD)
        gaps = names(payload["keyword_gaps"], "literal")
        for literal in self.pipeline.VERIFIED_KEYWORD_GAPS:
            self.assertIn(literal, gaps, literal)
        self.assertNotIn("casu", gaps)
        self.assertNotIn("redde", gaps)
        self.assertNotIn("itera", gaps)

    def test_iso_comments_are_not_symbols(self) -> None:
        markdown = """# g
```ebnf
start := place
place := call  (* semantic analysis requires an assignable target *)
call := IDENTIFIER
```
"""
        payload = self.audit(markdown)
        terminals = names(payload["undefined_terminals"])
        self.assertNotIn("semantic", terminals)
        self.assertNotIn("analysis", terminals)
        self.assertNotIn("assignable", terminals)
        self.assertNotIn("target", terminals)
        self.assertIn("IDENTIFIER", terminals)

    def test_comma_variance_detects_optional_comma(self) -> None:
        payload = self.audit(COMMA_MD)
        self.assertEqual(len(payload["comma_variance"]), 1)
        row = payload["comma_variance"][0]
        self.assertEqual(row["production"], "list")
        self.assertIn("','?", row["snippet"].replace(" ", ""))

    def test_locale_drift_rows_match_verified_zh_hant_shape(self) -> None:
        payload = self.audit(
            LAWFUL_MD,
            locales=[("EBNF.zh-Hant.md", ZH_HANT_MD)],
        )
        codes = {(row["code"], row["line"]) for row in payload["locale_drift"]}
        self.assertIn(("adStmt", 8), codes)
        self.assertTrue(any(code == "pre_layer_statement" for code, _ in codes))
        self.assertTrue(any(code == "divergent_frontmatter" for code, _ in codes))
        self.assertTrue(
            any(
                row["path"].endswith("EBNF.zh-Hant.md")
                and "','?" in row["snippet"].replace(" ", "")
                for row in payload["comma_variance"]
            )
        )


class GrammarPipelineLiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()
        cls.source_path = default_source_fg(cls.pipeline)
        cls.sidecar_path = cls.source_path.with_name("sidecar.en.toml")
        cls.ebnf_path = cls.pipeline.default_ebnf_path()
        cls.locale_dir = cls.pipeline.default_locale_dir()
        cls.identity_text, _ = cls.pipeline.generated_artifacts(
            cls.source_path, cls.sidecar_path
        )
        keys = cls.pipeline.keyword_spine(
            cls.source_path.read_text(encoding="utf-8"), cls.source_path
        )
        cls.locale_renders: dict[str, str] = {}
        locale_files: list[tuple[Path, str]] = []
        en_glossary = cls.pipeline.load_glossary(
            cls.source_path.with_name("glossary.en.toml"), spine=keys
        )
        for locale in cls.pipeline.LOCALES:
            glossary_path = cls.source_path.with_name(f"glossary.{locale}.toml")
            if not glossary_path.is_file():
                continue
            fallback = None if locale in cls.pipeline.CORE_EBNF_LOCALES else en_glossary
            glossary = cls.pipeline.load_glossary(glossary_path, spine=keys, fallback=fallback)
            rendered = cls.pipeline.render_with_glossary(
                cls.identity_text,
                glossary,
                keys,
                path=f"grammar/EBNF.{locale}.md",
                locale=locale,
            )
            cls.locale_renders[locale] = rendered
            locale_files.append((cls.ebnf_path.with_name(f"EBNF.{locale}.md"), rendered))
        cls.payload = cls.pipeline.audit_markdown(
            cls.identity_text,
            ebnf_path=cls.ebnf_path,
            locale_files=locale_files,
        )

    def test_no_generated_ebnf_renders_are_tracked_on_disk(self) -> None:
        self.assertFalse(self.ebnf_path.exists(), "grammar/EBNF.md is generated on demand, not tracked")
        self.assertEqual(sorted(self.locale_dir.glob("EBNF.*.md")), [])

    def test_live_sexp_ir_sections_cover_ir_only_and_dual_files(self) -> None:
        text = self.identity_text
        fab_file = next(line for line in text.splitlines() if line.startswith("fab_file ::= "))
        sections = next(line for line in text.splitlines() if line.startswith("file_section ::= "))
        self.assertIn("toml_section? file_section* sexp_ir_section file_section*", fab_file)
        self.assertIn("faber_section file_section*", fab_file)
        self.assertIn("sexp_ir_section", sections)
        self.assertIn("sexp_ir_section ::= (SEXP_HIR_MARKER | SEXP_MIR_MARKER | SEXP_KIR_MARKER | SEXP_LIR_MARKER) NEWLINE SEXP_IR_LINES", text)

    def test_live_field_map_renders_clauses_and_locale(self) -> None:
        text = self.identity_text
        production = next(line for line in text.splitlines() if line.startswith("mapa_expr ::= "))
        self.assertEqual(production, "mapa_expr ::= 'mapa' 'ex' equality ('et' equality)* labeled_apud_clause? ('sit' IDENTIFIER ('et' IDENTIFIER)*)? ('→' type_annotation)? block_stmt")
        french = self.locale_renders["fr"]
        localized = next(line for line in french.splitlines() if line.startswith("mapa_expr ::= "))
        self.assertIn("'transformer' 'de' equality", localized)
        self.assertIn("('et' equality)*", localized)
        self.assertIn("| [`mapa_expr`](#mapa-expr) | #mapa-expr | live |", text)
        self.assertIn("| [`exspecta_stmt`](#exspecta-stmt) | #exspecta-stmt | live |", text)
        self.assertIn("| [`exspecta_stmt`](#exspecta-stmt) | #exspecta-stmt | live |", french)

    def test_live_generated_grammar_has_no_orphans(self) -> None:
        self.assertEqual(self.payload["orphans"], [])

    def test_live_generated_grammar_defines_all_terminals(self) -> None:
        self.assertEqual(self.payload["undefined_terminals"], [])

    def test_live_generated_keyword_reference_has_zero_gaps(self) -> None:
        self.assertEqual(self.payload["keyword_gaps"], [])

    def test_live_canonical_comma_variance_is_zero(self) -> None:
        ebnf = self.payload["sources"]["ebnf"]
        canonical = [
            row for row in self.payload["comma_variance"] if row["path"] == ebnf
        ]
        self.assertEqual(canonical, [])

    def test_live_settled_channel_and_device_spellings_reach_the_highlight_union(self) -> None:
        # The tree-sitter vocabulary is generated from the union of the reader
        # packs, so the settled spellings must stay present in both locales.
        expected = {
            "fiet": "async",
            "fiunt": "generator",
            "exspecta": "await",
            "gregatim": "batch",
            "machina": "device",
            "idonea": "eligible",
            "sermo": "channel",
        }
        for locale in ("en", "la"):
            pack = tomllib.loads(
                (self.pipeline.RADIX / "locale" / locale / "pack.toml").read_text(
                    encoding="utf-8"
                )
            )
            keywords = {**pack.get("keywords", {}), **pack.get("types", {})}
            for latin, spelling in expected.items():
                want = spelling if locale == "en" else latin
                self.assertEqual(keywords[latin], want, f"{locale}:{latin}")
            # The five glued async spellings are retired in every locale pack.
            for latin in ("incipiet", "fient", "figendum", "variandum", "reddet"):
                self.assertNotIn(latin, keywords, f"{locale}:{latin}")

    def test_live_zh_hant_render_cannot_rot(self) -> None:
        text = self.locale_renders["zh-Hant"]
        self.assertNotIn("adStmt", text)
        self.assertIn("annotation* statement_core", text)
        zh = [
            row
            for row in self.payload["locale_drift"]
            if str(row["path"]).endswith("EBNF.zh-Hant.md")
        ]
        self.assertEqual(zh, [])
        zh_commas = [
            row
            for row in self.payload["comma_variance"]
            if str(row["path"]).endswith("EBNF.zh-Hant.md")
        ]
        self.assertEqual(zh_commas, [])

    def test_live_generated_audit_drains_the_pinned_findings(self) -> None:
        # GSD-1's sinful Markdown baseline remains a historical fixture. The
        # generated identity render is the repaired GSD-6 surface.
        self.assertEqual(self.payload["counts"]["orphans"], 0)
        self.assertEqual(self.payload["counts"]["undefined_terminals"], 0)
        self.assertEqual(self.payload["counts"]["keyword_gaps"], 0)
        canonical = self.payload["sources"]["ebnf"]
        self.assertEqual(
            [row for row in self.payload["comma_variance"] if row["path"] == canonical],
            [],
        )
        self.assertTrue(FINDINGS.is_file(), FINDINGS)


class GrammarPipelineValidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()

    def test_dialect_one_appendix_is_closed_and_reachable(self) -> None:
        self.assertTrue(DIALECT.is_file(), DIALECT)
        grammar = self.pipeline.parse_dialect(
            DIALECT.read_text(encoding="utf-8"),
            path=DIALECT.as_posix(),
        )
        payload = self.pipeline.validate_dialect(grammar)
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["start"], "grammar_file")
        self.assertEqual(payload["undefined"], [])
        self.assertEqual(payload["orphans"], [])

    def test_validate_rejects_orphan_and_undefined(self) -> None:
        text = """@start root
root ::= IDENTIFIER
orphan ::= 'x'
"""
        grammar = self.pipeline.parse_dialect(text, path="broken.fg")
        payload = self.pipeline.validate_dialect(grammar)
        self.assertFalse(payload["ok"])
        self.assertEqual(names(payload["orphans"]), {"orphan"})
        self.assertEqual(names(payload["undefined"]), {"IDENTIFIER"})

    def test_combined_render_emit_locales_runs_all(self) -> None:
        render_path = Path("rendered-ebnf.md")
        emit_path = Path("emitted-grammar.jsonl")
        locale_path = Path("rendered-locale.md")
        output = StringIO()
        with (
            patch.object(self.pipeline, "run_render", return_value=("", render_path)) as render,
            patch.object(self.pipeline, "run_emit", return_value=("", emit_path)) as emit,
            patch.object(self.pipeline, "run_render_locales", return_value=[locale_path]) as locales,
            redirect_stdout(output),
        ):
            result = self.pipeline.main(["--render", "--emit", "--render-locales"])

        self.assertEqual(result, 0)
        render.assert_called_once()
        emit.assert_called_once()
        locales.assert_called_once()
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                f"rendered {self.pipeline.display_path(render_path)}",
                f"emitted {self.pipeline.display_path(emit_path)}",
                f"rendered {self.pipeline.display_path(locale_path)}",
            ],
        )

    def test_cli_validate_exits_zero_on_dialect_one(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--validate", "--dialect", str(DIALECT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK", result.stdout)


def fixture_triple(pipeline, root: Path) -> tuple[Path, Path, Path, Path]:
    """Copy the live grammar triple into root and emit its artifacts."""
    live = default_source_fg(pipeline)
    source_path = root / "source.fg"
    sidecar_path = root / "sidecar.en.toml"
    source_path.write_text(live.read_text(encoding="utf-8"), encoding="utf-8")
    sidecar_path.write_text(
        live.with_name("sidecar.en.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "prose.en.md").write_text(
        pipeline.prose_path_for(live).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    render, jsonl = pipeline.generated_artifacts(source_path, sidecar_path)
    ebnf_path = root / "EBNF.md"
    jsonl_path = root / "grammar.jsonl"
    ebnf_path.write_text(render, encoding="utf-8")
    jsonl_path.write_text(jsonl, encoding="utf-8")
    return source_path, sidecar_path, ebnf_path, jsonl_path


def check_fixture(pipeline, paths, mutation=None):
    """Run check_triple on a fixture triple, optionally mutating source.fg."""
    source_path, sidecar_path, ebnf_path, jsonl_path = paths
    if mutation is not None:
        source_path.write_text(
            mutation(source_path.read_text(encoding="utf-8")), encoding="utf-8"
        )
    return pipeline.check_triple(source_path, sidecar_path, ebnf_path, jsonl_path)


RADICAL_ROWS = '''[[glyphs]]
glyph = "√"
codepoint = "U+221A"
unicode_name = "SQUARE ROOT"
role = "unary"
claiming_slots = ["unary_expr"]

[[glyphs]]
glyph = "∛"
codepoint = "U+221B"
unicode_name = "CUBE ROOT"
role = "unary"
claiming_slots = ["unary_expr"]

'''

RADICAL_ROWS_SWAPPED = '''[[glyphs]]
glyph = "∛"
codepoint = "U+221B"
unicode_name = "CUBE ROOT"
role = "unary"
claiming_slots = ["unary_expr"]

[[glyphs]]
glyph = "√"
codepoint = "U+221A"
unicode_name = "SQUARE ROOT"
role = "unary"
claiming_slots = ["unary_expr"]

'''


class GlyphRegistryGateTest(unittest.TestCase):
    """The @glyphs registry gate: baseline pinning, role_table and coverage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()

    def test_live_registry_parses_and_matches_the_pinned_baseline(self) -> None:
        source = default_source_fg(self.pipeline)
        registry = self.pipeline.glyph_registry(
            source.read_text(encoding="utf-8"),
            path=source.as_posix(),
        )
        self.assertEqual(self.pipeline.glyph_registry_drift(registry), [])
        grammar = self.pipeline.parse_source(
            source.read_text(encoding="utf-8"), path=source.as_posix()
        )
        self.assertEqual(
            self.pipeline.glyph_coverage_drift(grammar, registry), []
        )

    def test_reordered_and_commented_rows_pass(self) -> None:
        # Registry meaning is order-independent: swapping whole rows, or a
        # role value followed by a TOML comment, is not drift.
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(RADICAL_ROWS, RADICAL_ROWS_SWAPPED),
            )
            self.assertTrue(ok, payload)
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(
                    'role = "unary"\nclaiming_slots = ["unary_expr"]',
                    'role = "unary"  # radicals bind like unary minus\nclaiming_slots = ["unary_expr"]',
                    1,
                ),
            )
            self.assertTrue(ok, payload)

    def test_wrong_role_and_missing_row_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(
                    'glyph = "√"\ncodepoint = "U+221A"\nunicode_name = "SQUARE ROOT"\nrole = "unary"',
                    'glyph = "√"\ncodepoint = "U+221A"\nunicode_name = "SQUARE ROOT"\nrole = "comparison"',
                ),
            )
            self.assertFalse(ok)
            self.assertIn(
                "[[glyphs]] '√' role is 'comparison'; the baseline pins 'unary'",
                payload["glyph_drift"],
            )
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(
                    '[[glyphs]]\nglyph = "∜"\ncodepoint = "U+221C"\nunicode_name = "FOURTH ROOT"\nrole = "unary"\nclaiming_slots = ["unary_expr"]\n\n',
                    "",
                ),
            )
            self.assertFalse(ok)
            self.assertIn(
                "[[glyphs]] pinned glyph '∜' (U+221C, role 'unary') has no registry row",
                payload["glyph_drift"],
            )
            self.assertIn(
                "terminal glyph '∜' (U+221C) has no [[glyphs]] entry",
                payload["glyph_drift"],
            )

    def test_duplicate_rows_drift_even_without_a_role(self) -> None:
        duplicate = (
            '[[glyphs]]\nglyph = "√"\ncodepoint = "U+221A"\n'
            'unicode_name = "SQUARE ROOT"\nrole = "unary"\n'
            'claiming_slots = ["unary_expr"]\n\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(RADICAL_ROWS, RADICAL_ROWS + duplicate),
            )
            self.assertFalse(ok)
            self.assertIn("[[glyphs]] '√' is duplicated", payload["glyph_drift"][0])
        # A duplicate whose role was dropped must still be reported, not
        # silently skipped: the incomplete row drifts on its own.
        headless = (
            '[[glyphs]]\nglyph = "√"\ncodepoint = "U+221A"\n'
            'unicode_name = "SQUARE ROOT"\nclaiming_slots = ["unary_expr"]\n\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(RADICAL_ROWS, RADICAL_ROWS + headless),
            )
            self.assertFalse(ok)
            self.assertIn("has no string role", " ".join(payload["glyph_drift"]))

    def test_non_string_fields_and_extra_rows_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace('role = "unary"', 'role = 7', 1),
            )
            self.assertFalse(ok)
            self.assertIn("has no string role", " ".join(payload["glyph_drift"]))
        extra = (
            '[[glyphs]]\nglyph = "⌬"\ncodepoint = "U+232C"\n'
            'unicode_name = "TURNED WHITE FLOPPY SYMBOL"\nrole = "unary"\n'
            'claiming_slots = ["unary_expr"]\n\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(RADICAL_ROWS, RADICAL_ROWS + extra),
            )
            self.assertFalse(ok)
            self.assertIn(
                "[[glyphs]] '⌬' is not in the pinned registry baseline",
                " ".join(payload["glyph_drift"]),
            )

    def test_missing_or_non_list_glyphs_array_drifts_without_a_traceback(self) -> None:
        # Valid TOML whose top-level glyphs value is missing or not an array
        # must report drift, never raise: coverage iterates only real rows.
        source = default_source_fg(self.pipeline)
        grammar = self.pipeline.parse_source(
            source.read_text(encoding="utf-8"), path=source.as_posix()
        )
        no_glyphs = {"registry": {"role_table": ["unary"]}}
        self.assertIn(
            "[[glyphs]] rows are missing",
            self.pipeline.glyph_registry_drift(no_glyphs),
        )
        self.assertTrue(self.pipeline.glyph_coverage_drift(grammar, no_glyphs))
        non_list = {"registry": {"role_table": ["unary"]}, "glyphs": 7}
        self.assertIn(
            "[[glyphs]] rows are missing",
            self.pipeline.glyph_registry_drift(non_list),
        )
        self.assertTrue(self.pipeline.glyph_coverage_drift(grammar, non_list))
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            # Renaming every [[glyphs]] row leaves valid TOML with no
            # top-level glyphs array at all.
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace("[[glyphs]]", "[[glyphs_x]]"),
            )
            self.assertFalse(ok)
            self.assertIn("[[glyphs]] rows are missing", payload["glyph_drift"])

    def test_role_table_drifts_when_unsorted_or_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace('  "reduction_head",\n', ""),
            )
            self.assertFalse(ok)
            joined = " ".join(payload["glyph_drift"])
            self.assertIn("role 'reduction_head' is not in [registry] role_table", joined)
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace(
                    '  "access",\n  "alternate_exit",',
                    '  "alternate_exit",\n  "access",',
                ),
            )
            self.assertFalse(ok)
            self.assertIn(
                "role_table must be sorted and duplicate-free",
                " ".join(payload["glyph_drift"]),
            )

    def test_malformed_registry_reports_drift_without_a_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(
                self.pipeline,
                paths,
                lambda text: text.replace("[registry]", "[registry\nrole_table = ["),
            )
            self.assertFalse(ok)
            self.assertTrue(payload["glyph_drift"])
            self.assertIn("@glyphs", payload["glyph_drift"][0])
            source_path, sidecar_path, ebnf_path, jsonl_path = paths
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--check",
                    "--source", str(source_path),
                    "--sidecar", str(sidecar_path),
                    "--ebnf", str(ebnf_path),
                    "--jsonl", str(jsonl_path),
                    "--json",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(json.loads(result.stdout)["ok"])


class ProductionTerminalGateTest(unittest.TestCase):
    """The source-vs-JSONL terminal comparison inside check_triple."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()

    def test_unchanged_terminals_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            ok, payload = check_fixture(self.pipeline, paths)
            self.assertTrue(ok, payload)
            self.assertEqual(payload["terminal_drift"], [])

    def test_mutated_removed_and_added_terminals_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            # Mutate one checked-in terminal: byte drift fires and the
            # terminal comparison names the production and both spellings.
            def swap(text: str) -> str:
                return text.replace("'⌈' expression '⌉'", "'⌈' expression '⌋'", 1)

            ok, payload = check_fixture(self.pipeline, paths, swap)
            self.assertFalse(ok)
            self.assertTrue(
                any("rounding_expr terminals drifted" in item for item in payload["terminal_drift"]),
                payload["terminal_drift"],
            )
            # Drop one terminal: the comparison reports a removal.
            def remove(text: str) -> str:
                return text.replace(" | '∜'", "", 1)

            ok, payload = check_fixture(self.pipeline, paths, remove)
            self.assertFalse(ok)
            self.assertTrue(
                any("unary_expr terminals drifted" in item for item in payload["terminal_drift"]),
                payload["terminal_drift"],
            )

    def test_missing_and_extra_record_ids_drift_without_a_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture_triple(self.pipeline, Path(tmp))
            source_path, sidecar_path, ebnf_path, jsonl_path = paths
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            dropped = next(i for i, line in enumerate(lines) if '"id":"vel_range_tail"' in line)
            jsonl_path.write_text(
                "\n".join(lines[:dropped] + lines[dropped + 1 :]) + "\n",
                encoding="utf-8",
            )
            ok, payload = self.pipeline.check_triple(
                source_path, sidecar_path, ebnf_path, jsonl_path
            )
            self.assertFalse(ok)
            self.assertTrue(
                any(
                    "production vel_range_tail has no" in item
                    and item.endswith("grammar.jsonl record")
                    for item in payload["terminal_drift"]
                ),
                payload["terminal_drift"],
            )
            extra = json.loads(lines[dropped])
            extra["id"] = "vel_range_tail_retired"
            extra["anchor"] = self.pipeline.production_anchor(extra["id"])
            jsonl_path.write_text(
                "\n".join(lines + [json.dumps(extra, ensure_ascii=False, sort_keys=True, separators=(",", ":"))]) + "\n",
                encoding="utf-8",
            )
            ok, payload = self.pipeline.check_triple(
                source_path, sidecar_path, ebnf_path, jsonl_path
            )
            self.assertFalse(ok)
            self.assertTrue(
                any(
                    "records vel_range_tail_retired; the source has no such production" in item
                    for item in payload["terminal_drift"]
                ),
                payload["terminal_drift"],
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--check",
                    "--source", str(source_path),
                    "--sidecar", str(sidecar_path),
                    "--ebnf", str(ebnf_path),
                    "--jsonl", str(jsonl_path),
                    "--json",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("Traceback", result.stderr)


class GrammarPipelineCliTest(unittest.TestCase):
    def test_audit_md_json_roundtrip_and_advisory_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ebnf = Path(tmp) / "EBNF.md"
            ebnf.write_text(SINFUL_MD, encoding="utf-8")
            findings = Path(tmp) / "findings.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--audit-md",
                    "--ebnf",
                    str(ebnf),
                    "--json",
                    "--write-findings",
                    str(findings),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["schema"], "grammar-pipeline-audit/v1")
            self.assertTrue(findings.is_file())
            self.assertEqual(json.loads(findings.read_text(encoding="utf-8")), payload)

    def test_check_grammar_is_normative_triple_gate(self) -> None:
        result = subprocess.run(
            ["bash", str(CHECK), "--json"],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(SCRIPT.parents[1]),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"], payload)
        pipeline = load_pipeline()
        source = default_source_fg(pipeline)
        grammar = pipeline.parse_dialect(
            source.read_text(encoding="utf-8"),
            path=source.as_posix(),
        )
        self.assertEqual(payload["productions"], len(grammar.productions))

    def test_indexed_operations_prose_survives_render(self) -> None:
        pipeline = load_pipeline()
        source = default_source_fg(pipeline)
        rendered, _ = pipeline.generated_artifacts(source, source.with_name("sidecar.en.toml"))
        paragraph = next(line for line in rendered.splitlines() if line.startswith("- **Indexed operations.**"))
        self.assertIn("`src.gather(ids)` gathers rows with rank-one", paragraph)
        self.assertIn("AIR admits literal axes", paragraph)
        self.assertIn("overwrite keeps the last duplicate", paragraph)
        self.assertIn("The KIR device path lowers static-axis gather/scatter", paragraph)
        self.assertIn("legacy axis-zero `TensorScatterAdd`", paragraph)
        self.assertIn("checks IDs even for empty results", paragraph)
        self.assertIn("MIR traps on out-of-bounds gather and scatter indices", paragraph)
        self.assertIn("StableHLO/XLA clamps out-of-bounds gathers and drops out-of-bounds scatter updates", paragraph)
        self.assertIn("portable programs must use in-range indices", paragraph)
        self.assertNotIn("scatter_dispatch_unimplemented", paragraph)
        self.assertIn("tensor gather id N is out of range", paragraph)
        self.assertNotIn("not wired yet", paragraph)

    def test_gsd6_render_is_deterministic_and_each_triple_member_drifts(self) -> None:
        pipeline = load_pipeline()
        source = default_source_fg(pipeline)
        sidecar = source.with_name("sidecar.en.toml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_copy = root / "source.fg"
            sidecar_copy = root / "sidecar.en.toml"
            prose_copy = root / "prose.en.md"
            render = root / "EBNF.md"
            jsonl = root / "grammar.jsonl"
            source_copy.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            sidecar_copy.write_text(sidecar.read_text(encoding="utf-8"), encoding="utf-8")
            prose_copy.write_text(
                pipeline.prose_path_for(source).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            expected_render, expected_jsonl = pipeline.generated_artifacts(source_copy, sidecar_copy)
            self.assertEqual(expected_render, pipeline.generated_artifacts(source_copy, sidecar_copy)[0])
            self.assertEqual(expected_jsonl, pipeline.generated_artifacts(source_copy, sidecar_copy)[1])
            render.write_text(expected_render, encoding="utf-8")
            jsonl.write_text(expected_jsonl, encoding="utf-8")
            self.assertTrue(pipeline.check_triple(source_copy, sidecar_copy, render, jsonl)[0])

            source_copy.write_text(
                source.read_text(encoding="utf-8").replace("\n@grammar 2\n", "\n@grammar 3\n", 1),
                encoding="utf-8",
            )
            self.assertFalse(pipeline.check_triple(source_copy, sidecar_copy, render, jsonl)[0])
            source_copy.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

            render.write_text(expected_render + "<!-- injected render drift -->\\n", encoding="utf-8")
            self.assertFalse(pipeline.check_triple(source_copy, sidecar_copy, render, jsonl)[0])
            render.write_text(expected_render, encoding="utf-8")

            jsonl.write_text(expected_jsonl.replace('"schema":"faber-grammar/v1"', '"schema":"poisoned"', 1), encoding="utf-8")
            self.assertFalse(pipeline.check_triple(source_copy, sidecar_copy, render, jsonl)[0])


class GrammarTagSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = load_audit()
        cls.spine = cls.audit.load_grammar_spine(
            cls.audit.DEFAULT_GRAMMAR_SPINE
        )

    def test_known_grammar_tags_are_valid(self) -> None:
        issues = self.audit.validate_grammar_tags(
            {"grammar": ["fab_file", "statement"]},
            path="fixture.fab",
            grammar_ids=self.spine,
            require=True,
        )
        self.assertEqual(issues, [])

    def test_unknown_duplicate_and_missing_grammar_tags_are_rejected(self) -> None:
        unknown = self.audit.validate_grammar_tags(
            {"grammar": ["statement", "statement", "not_a_production"]},
            path="fixture.fab",
            grammar_ids=self.spine,
            require=True,
        )
        self.assertEqual(
            {issue.code for issue in unknown},
            {"duplicate-grammar-id", "unknown-grammar-id"},
        )
        missing = self.audit.validate_grammar_tags(
            {}, path="fixture.fab", grammar_ids=self.spine, require=True
        )
        self.assertEqual([issue.code for issue in missing], ["missing-grammar-tags"])

    def test_reverse_coverage_reports_missing_live_rewrite_id(self) -> None:
        records = [
            {"id": "cited_rule", "region": "rewrite", "status": "live"},
            {"id": "missing_rule", "region": "rewrite", "status": "live"},
            {"id": "IDENTIFIER", "region": "lexicon", "status": "capture-pending"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.fab"
            path.write_text(
                '+++\nterm = "fixture"\nkind = "fixture"\ngrammar = ["cited_rule"]\n+++\n',
                encoding="utf-8",
            )
            cited: set[str] = set()
            self.audit.audit_file(
                path,
                grammar_ids={"cited_rule", "missing_rule", "IDENTIFIER"},
                require_grammar=True,
                cited_grammar_ids=cited,
            )
        issues = self.audit.grammar_coverage_issues(records, cited, {})
        self.assertEqual(
            [issue.detail for issue in issues],
            ["live rewrite production has no corpus exemplum: missing_rule"],
        )
        self.assertNotIn("IDENTIFIER", " ".join(issue.detail for issue in issues))

    def test_reverse_coverage_accepts_a_waived_uncovered_id(self) -> None:
        records = [{"id": "unshowable", "region": "rewrite", "status": "live"}]
        issues = self.audit.grammar_coverage_issues(
            records, set(), {"unshowable": "No passing program can express this today."}
        )
        self.assertEqual(issues, [])

    def test_reverse_coverage_rejects_a_cited_waiver(self) -> None:
        records = [{"id": "waived", "region": "rewrite", "status": "live"}]
        issues = self.audit.grammar_coverage_issues(
            records, {"waived"}, {"waived": "temporarily unavailable"}
        )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, "cited-grammar-coverage-waiver")
        self.assertIn("waived", issues[0].detail)

    def test_single_path_does_not_run_reverse_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "fixture.fab"
            fixture.write_text(
                '+++\nterm = "fixture"\nkind = "fixture"\ngrammar = ["cited_rule"]\n+++\n',
                encoding="utf-8",
            )
            spine = root / "grammar.jsonl"
            rows = [
                {
                    "schema": "faber-grammar/v1",
                    "id": "cited_rule",
                    "region": "rewrite",
                    "status": "live",
                },
                {
                    "schema": "faber-grammar/v1",
                    "id": "elsewhere",
                    "region": "rewrite",
                    "status": "live",
                },
            ]
            spine.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            waivers = root / "waivers.toml"
            waivers.write_text("", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(AUDIT),
                    "--strict",
                    "--grammar-spine",
                    str(spine),
                    "--require-grammar",
                    "--require-coverage",
                    "--coverage-waivers",
                    str(waivers),
                    str(fixture),
                ],
                check=False,
                capture_output=True,
                text=True,
                cwd=str(SCRIPT.parents[1]),
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("elsewhere", result.stdout)

    def test_mutabilitas_slice_tag_gate_is_green(self) -> None:
        result = subprocess.run(
            ["bash", str(TAG_CHECK), "corpus/reference/concept/mutabilitas"],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(SCRIPT.parents[1]),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The gate must audit the whole slice, not a vacuous empty set. The audit
        # walks the slice recursively, so the expected count is derived from the
        # tree instead of pinning a number that rots with every exemplar added.
        slice_dir = SCRIPT.parents[1] / "corpus" / "reference" / "concept" / "mutabilitas"
        expected = len(list(slice_dir.rglob("*.fab")))
        self.assertGreater(expected, 0, f"no .fab files under {slice_dir}")
        self.assertIn(f"{expected} .fab files", result.stdout)


def default_source_fg(pipeline) -> Path:
    return pipeline.default_source_path()


def glyphs_region(text: str) -> str:
    marker = "@glyphs\n"
    start = text.find(marker)
    if start < 0:
        return ""
    region: list[str] = []
    for line in text[start + len(marker) :].splitlines(keepends=True):
        stripped = line.strip()
        if PROD_HEAD_RE.match(line):
            break
        if GLYPH_REGION_END_RE.match(stripped) and not PROD_HEAD_RE.match(stripped):
            break
        region.append(line)
    return "".join(region)


def canonical_sins_from_pin(pinned: dict) -> dict:
    ebnf = pinned["sources"]["ebnf"]
    return {
        "orphans": [
            {"name": row["name"], "keyword": row["keyword"]}
            for row in pinned["orphans"]
        ],
        "undefined_terminals": pinned["undefined_terminals"],
        "keyword_gaps": pinned["keyword_gaps"],
        "comma_variance": [
            row for row in pinned["comma_variance"] if row["path"] == ebnf
        ],
    }


JOINED_STATEMENT_PRODUCTIONS = ("redde_stmt", "exspecta_stmt", "cede_stmt")
JOINED_BINDING_PRODUCTION = "sit_decl"


def canonical_sins_from_source(pipeline, grammar, text: str) -> dict:
    covered = pipeline.parse_keyword_table(text)
    return {
        "orphans": [
            {
                "name": prod.name,
                "keyword": pipeline.first_latin_literal(prod.rhs),
            }
            for prod in pipeline.orphan_productions(grammar)
        ],
        "undefined_terminals": [
            {"name": name, "refs": refs}
            for name, refs in pipeline.undefined_terminals(grammar)
        ],
        "keyword_gaps": [
            {"literal": literal, "refs": refs}
            for literal, refs in pipeline.keyword_gaps(grammar, covered)
        ],
        "comma_variance": pipeline.comma_variance_rows(text, path="source.fg"),
    }


def lexicon_region(text: str) -> str:
    marker = "@lexicon\n"
    start = text.find(marker)
    if start < 0:
        return ""
    region: list[str] = []
    for line in text[start + len(marker) :].splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("@status"):
            region.append(line)
            continue
        if GLYPH_REGION_END_RE.match(stripped) and not PROD_HEAD_RE.match(stripped):
            break
        region.append(line)
    return "".join(region)


def capture_pending_terminals(text: str) -> list[str]:
    names: list[str] = []
    pending = False
    for raw in lexicon_region(text).splitlines():
        stripped = raw.strip()
        if stripped.startswith("@status") and "capture-pending" in stripped:
            pending = True
            continue
        if not stripped or stripped.startswith("#"):
            continue
        match = PROD_HEAD_RE.match(stripped)
        if match and pending:
            names.append(match.group(1))
        pending = False
    return names


SOURCE_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:::=|:=)")
NONTERMINAL_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


def source_production_names(text: str) -> list[str]:
    """Read the rewrite production IDs that form the canonical name spine."""
    names: list[str] = []
    in_rewrite = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped == "@rewrite":
            in_rewrite = True
            continue
        if not in_rewrite:
            continue
        head = SOURCE_HEAD_RE.match(raw)
        if head:
            names.append(head.group(1))
    return names


class GrammarPipelineSourceFgTest(unittest.TestCase):
    """GSD-5: source.fg ID spine laws and GSD-4 repairs remain valid."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()
        cls.source_path = default_source_fg(cls.pipeline)
        if not cls.source_path.is_file():
            raise AssertionError(f"missing transcribed grammar {cls.source_path}")
        cls.source_text = cls.source_path.read_text(encoding="utf-8")
        cls.ebnf_path = cls.pipeline.default_ebnf_path()
        cls.ebnf_text, _ = cls.pipeline.generated_artifacts(
            cls.source_path, cls.source_path.with_name("sidecar.en.toml")
        )
        cls.grammar = cls.pipeline.parse_dialect(
            cls.source_text,
            path=cls.source_path.as_posix(),
        )
        cls.source_production_names = source_production_names(cls.source_text)
        cls.pinned = json.loads(FINDINGS.read_text(encoding="utf-8"))

    def test_scan_operators_and_literal_order_are_rendered(self) -> None:
        records = [json.loads(line) for line in self.pipeline.default_jsonl_path().read_text(encoding="utf-8").splitlines()]
        productions = {record["id"]: record["rhs"] for record in records}
        for word in ("prima", "argmaxima", "argminima", "summa"):
            self.assertIn(f"'{word}'", productions["scan_op"])
        self.assertEqual(
            productions["scan_order_clause"],
            "'scan_order' ('ascendens' | 'descendens')",
        )
        self.assertIn(productions["scan_op"], self.ebnf_text)

    def test_id_spine_laws_use_canonical_names(self) -> None:
        all_names = [production.name for production in self.grammar.productions]
        self.assertEqual(len(all_names), len(set(all_names)))
        nonterminals = set(self.source_production_names)
        terminals = set(all_names) - nonterminals
        self.assertTrue(all(NONTERMINAL_NAME_RE.fullmatch(name) for name in nonterminals))
        self.assertTrue(all(self.pipeline.TERMINAL_NAME_RE.fullmatch(name) for name in terminals))
        self.assertTrue(nonterminals.isdisjoint(terminals))

        markdown = self.pipeline.parse_markdown_grammar(
            self.ebnf_text, path=self.ebnf_path.as_posix()
        )
        markdown_names = {production.name for production in markdown.productions}
        # The identity render now exposes the canonical snake_case spine.
        self.assertEqual(markdown_names, set(all_names))

    def test_jsonl_schema_has_no_retired_field(self) -> None:
        source = """@start root
@grammar 2
@rewrite
root := IDENTIFIER
@lexicon
@status capture-pending
IDENTIFIER :=
"""
        records = self.pipeline.jsonl_records(
            source, Path("fixture/source.fg"), "", ""
        )
        self.assertTrue(records)
        self.assertTrue(all("formerly" not in record for record in records))
        self.assertNotIn('"formerly"', self.pipeline.dumps_jsonl(records))

    def test_retired_formerly_annotation_is_rejected_by_emitters(self) -> None:
        source = """@start root
@grammar 2
@rewrite
@formerly old_root
root := IDENTIFIER
@lexicon
@status capture-pending
IDENTIFIER :=
"""
        with self.assertRaisesRegex(ValueError, r"retired @formerly annotation"):
            self.pipeline.jsonl_records(source, Path("fixture/source.fg"), "", "")
        with self.assertRaisesRegex(ValueError, r"retired @formerly annotation"):
            self.pipeline.render_identity(source, Path("fixture/source.fg"), "", "")

    def test_source_fg_parses_in_dialect_mode(self) -> None:
        self.assertEqual(self.grammar.start, "fab_file")
        self.assertEqual(self.grammar.grammar_n, 2)
        self.assertGreater(len(self.grammar.productions), 0)
        payload = self.pipeline.validate_dialect(self.grammar)
        self.assertEqual(payload["start"], "fab_file")
        self.assertEqual(payload["grammar"], 2)
        self.assertEqual(payload["productions"], len(self.grammar.productions))
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["orphans"], [])
        self.assertEqual(payload["undefined"], [])

    def test_every_ebnf_production_still_present(self) -> None:
        markdown = self.pipeline.parse_markdown_grammar(
            self.ebnf_text, path=self.ebnf_path.as_posix()
        )
        md_names = [prod.name for prod in markdown.productions]
        fg_by_name = self.grammar.by_name
        source_names = set(md_names)
        self.assertEqual(source_names, set(fg_by_name))
        for md_prod in markdown.productions:
            fg_prod = fg_by_name[md_prod.name]
            self.assertEqual(
                " ".join(fg_prod.rhs.split()),
                " ".join(md_prod.rhs.split()),
                md_prod.name,
            )

    def test_joined_productions_are_reachable_from_start(self) -> None:
        reachable = self.pipeline.reachable_names(self.grammar)
        for name in JOINED_STATEMENT_PRODUCTIONS:
            self.assertIn(name, reachable, name)
        self.assertIn(JOINED_BINDING_PRODUCTION, reachable)
        core = self.grammar.by_name["statement_core"].rhs
        for name in JOINED_STATEMENT_PRODUCTIONS:
            self.assertIn(name, core, name)
        self.assertIn(
            JOINED_BINDING_PRODUCTION,
            self.grammar.by_name["binding_decl"].rhs,
        )

    def test_settled_async_and_device_productions_are_pinned(self) -> None:
        # The tree-sitter grammar is generated from this source. Pin the
        # settled async/device spellings and distinct postures so a
        # source edit cannot silently drop or reverse them.
        expected = {
            "redde_stmt": "'redde' ('filum' expression? | 'exspecta' expression | expression?)",
            "exspecta_stmt": "'exspecta' expression",
            "cede_stmt": "'cede' ('exspecta' expression | expression)",
            "incipit_stmt": "'incipit' entry_header block_stmt",
            "callable_posture": "'fiet' | 'fiunt' | 'flumen'",
            "entry_header": "('argumenta' IDENTIFIER)? 'fiet'? ('exitus' expression)?",
            "fac_modifier": "'omnia' | 'gregatim' | 'machina' | 'idonea' | 'purus' | 'immutata' | 'generis'",
            "ad_handler_decl": "annotation* ad_annotation annotation* functio_decl",
        }
        for name, rhs in expected.items():
            production = self.grammar.by_name[name]
            self.assertEqual(" ".join(production.rhs.split()), rhs, name)
        for retired in ("figendum_decl", "reddet_stmt", "incipiet_stmt"):
            self.assertNotIn(retired, self.grammar.by_name, retired)

        # An await form takes an expression, and a call is an expression: an
        # awaited argument may itself contain an awaited call (nested await).
        reachable = self.pipeline.reachable_names(self.grammar)
        for name in ("expression", "call_expr", "argument_list", "argument"):
            self.assertIn(name, reachable, name)
        for name in ("sit_decl", "varia_decl", "redde_stmt", "exspecta_stmt"):
            self.assertIn("expression", self.grammar.by_name[name].rhs, name)

        records = {
            record["id"]: record
            for record in (
                json.loads(line)
                for line in self.source_path.with_name("grammar.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            )
        }
        for name, keywords in {
            "redde_stmt": {"filum", "redde", "exspecta"},
            "exspecta_stmt": {"exspecta"},
            "callable_posture": {"fiet", "fiunt", "flumen"},
            "fac_modifier": {"gregatim", "idonea", "machina", "omnia", "purus", "immutata", "generis"},
            "incipit_stmt": {"incipit"},
        }.items():
            self.assertEqual(set(records[name]["keywords"]), keywords, name)

    def test_settled_size_lift_forms_are_pinned(self) -> None:
        # The tree-sitter grammar is generated from this source. The size-law
        # exemplar writes the run-time witness declaration and the inline
        # parenthesized lift; pin both productions so a source edit cannot drop
        # them and leave the grammar consumer behind the compiler.
        sit = " ".join(self.grammar.by_name["sit_decl"].rhs.split())
        self.assertIn("'sit' 'magnitudo' name_slot '←' expression", sit)
        spelled = " ".join(self.grammar.by_name["spelled_lift"].rhs.split())
        self.assertEqual(spelled, "'magnitudo' lift_extent")
        lift = " ".join(self.grammar.by_name["lift_extent"].rhs.split())
        self.assertIn("'(' figura ')'", lift)

    def test_lexicon_defines_every_referenced_terminal_capture_pending(self) -> None:
        pending = capture_pending_terminals(self.source_text)
        self.assertEqual(len(pending), len(set(pending)))
        referenced = {
            name
            for name, _ in self.pipeline.reference_counts(self.grammar).items()
            if self.pipeline.TERMINAL_NAME_RE.fullmatch(name)
        }
        self.assertEqual(set(pending), referenced)
        for name in self.pipeline.VERIFIED_UNDEFINED_TERMINALS:
            self.assertIn(name, pending)
        for name in pending:
            self.assertIn(name, self.grammar.by_name)
            self.assertEqual(self.grammar.by_name[name].rhs.strip(), "")

    def test_keyword_table_gaps_are_pinned(self) -> None:
        # Current truth: apud/filum and the ordered directive are claimed only
        # by context and carry no Keyword Reference rows in source.fg.
        covered = self.pipeline.parse_keyword_table(self.source_text)
        literals = set(self.pipeline.keyword_literals(self.grammar))
        self.assertTrue(literals)
        self.assertEqual(
            self.pipeline.keyword_gaps(self.grammar, covered),
            [("apud", 2), ("filum", 2), ("ordered", 1)],
        )

    def test_source_fg_findings_are_empty(self) -> None:
        found = canonical_sins_from_source(
            self.pipeline, self.grammar, self.source_text
        )
        self.assertEqual(found["orphans"], [])
        self.assertEqual(found["undefined_terminals"], [])
        self.assertEqual(
            found["keyword_gaps"],
            [
                {"literal": "apud", "refs": 2},
                {"literal": "filum", "refs": 2},
                {"literal": "ordered", "refs": 1},
            ],
        )
        self.assertEqual(found["comma_variance"], [])
        pinned = canonical_sins_from_pin(self.pinned)
        self.assertGreater(len(pinned["orphans"]), 0)
        self.assertGreater(len(pinned["undefined_terminals"]), 0)
        self.assertGreater(len(pinned["keyword_gaps"]), 0)

    def test_glyphs_region_matches_folded_gsd2_toml(self) -> None:
        region = glyphs_region(self.source_text)
        self.assertTrue(region.startswith("# GSD-2 glyph/glossary registry.\n"))
        self.assertIn("[registry]", region)
        self.assertIn("[[glyphs]]", region)
        standalone = self.source_path.with_name("glyphs.toml")
        self.assertFalse(
            standalone.is_file(),
            "GSD-2 glyphs.toml must be folded into @glyphs and deleted",
        )

    def test_cli_validate_parses_source_fg(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--validate",
                "--dialect",
                str(self.source_path),
                "--json",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["start"], "fab_file")
        self.assertEqual(payload["grammar"], 2)
        self.assertEqual(payload["productions"], len(self.grammar.productions))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["orphans"], [])
        self.assertEqual(payload["undefined"], [])


LOCALE_DOC = """# Spec

Intro dum stays Latin because it is prose.

```ebnf
# [001] dum_stmt
dum_stmt ::= 'dum' expression '←'
```

Inline `dum` and `fixum` mentions, plus `dum_stmt` the production id.

```fab
fixum _ out ← "§{dum} once"(dum: "x")
'dum'
```

About the mechanism: §{dum} in prose is inert.
"""


class GrammarPipelineLocaleSubstitutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_pipeline()

    def test_markdown_roundtrip_preserves_live_identity(self) -> None:
        source = default_source_fg(self.pipeline)
        ebnf, _ = self.pipeline.generated_artifacts(
            source, source.with_name("sidecar.en.toml")
        )
        rebuilt = "".join(
            prefix + inner + suffix
            for _kind, prefix, inner, suffix in self.pipeline.iter_markdown_parts(ebnf)
        )
        self.assertEqual(rebuilt, ebnf)

    def test_region_scoping_and_identity_pack(self) -> None:
        keys = {"dum", "fixum"}
        identity = self.pipeline.render_with_glossary(
            LOCALE_DOC, self.pipeline.identity_glossary(keys), keys, path="fixture.md"
        )
        self.assertEqual(identity, LOCALE_DOC)

        rendered = self.pipeline.render_with_glossary(
            LOCALE_DOC, {"dum": "當", "fixum": "定值"}, keys, path="fixture.md"
        )
        self.assertIn("dum_stmt ::= '當' expression '←'", rendered)
        self.assertIn("Inline `當` and `定值` mentions, plus `dum_stmt` the production id.", rendered)
        self.assertIn('fixum _ out ← "§{dum} once"(dum: "x")', rendered)
        self.assertIn("'dum'", rendered)
        self.assertIn("About the mechanism: §{dum} in prose is inert.", rendered)
        self.assertIn("Intro dum stays Latin because it is prose.", rendered)
        ebnf_inner = next(
            inner
            for kind, _p, inner, _s in self.pipeline.iter_markdown_parts(rendered)
            if kind == "ebnf"
        )
        self.assertNotIn("§{", ebnf_inner)
        inline_text = "".join(
            inner
            for kind, _p, inner, _s in self.pipeline.iter_markdown_parts(rendered)
            if kind == "inline"
        )
        self.assertNotIn("§{", inline_text)

    def test_reserved_closure_keyword_stays_in_spine_and_audit_not_grammar(self) -> None:
        pipeline = self.pipeline
        source = default_source_fg(pipeline)
        text = source.read_text(encoding="utf-8")
        grammar = pipeline.canonical_source_grammar(text, source)
        self.assertNotIn("clausura", pipeline.keyword_literals(grammar))
        self.assertIn("clausura", pipeline.keyword_spine(text, source))
        path = Path(__file__).with_name("audit-ebnf-vocabulary.py")
        spec = importlib.util.spec_from_file_location("audit_reserved_keyword", path)
        assert spec and spec.loader
        audit = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = audit
        spec.loader.exec_module(audit)
        self.assertIn("clausura", audit.parse_ebnf_literals(text))
        self.assertNotIn("clausura", audit.parse_ebnf_literals(text.replace("# @reserved-keyword clausura", "# formerly clausura")))

    def test_filum_directive_words_stay_invariant_in_every_locale(self) -> None:
        pipeline = self.pipeline
        source = default_source_fg(pipeline)
        identity, _ = pipeline.generated_artifacts(source, source.with_name("sidecar.en.toml"))
        keys = pipeline.keyword_spine(source.read_text(encoding="utf-8"), source)
        en_glossary = pipeline.load_glossary(source.with_name("glossary.en.toml"), spine=keys)
        for locale in pipeline.LOCALES:
            glossary_path = source.with_name(f"glossary.{locale}.toml")
            if not glossary_path.is_file():
                continue
            with self.subTest(locale=locale):
                fallback = None if locale in pipeline.CORE_EBNF_LOCALES else en_glossary
                glossary = pipeline.load_glossary(glossary_path, spine=keys, fallback=fallback)
                text = pipeline.render_with_glossary(identity, glossary, keys, locale=locale)
                clause = next(line for line in text.splitlines() if line.startswith("filum_clause ::= "))
                self.assertRegex(clause, r"^filum_clause ::= '[^']+' \('lane' \| 'group' \| 'ordered'\)$")
                self.assertNotIn("'filum'", clause)

    def test_filum_group_vocabulary_audit_and_unknown_neighbor(self) -> None:
        path = Path(__file__).with_name("audit-ebnf-vocabulary.py")
        spec = importlib.util.spec_from_file_location("audit_ebnf_vocabulary", path)
        assert spec and spec.loader
        audit = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = audit
        spec.loader.exec_module(audit)
        grammar = audit.EBNF.read_text(encoding="utf-8")
        self.assertIn("filum_clause := 'filum' ('lane' | 'group' | 'ordered')", grammar)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "source.fg"
            for suffix, expected in (("", 0), ("\nprobe := 'unregisteredprobe'\n", 1)):
                fixture.write_text(grammar + suffix, encoding="utf-8")
                output = StringIO()
                with patch.object(audit, "EBNF", fixture), patch.object(sys, "argv", ["audit", "--strict"]), redirect_stdout(output):
                    self.assertEqual(audit.main(), expected)
                if suffix:
                    self.assertIn("  - unregisteredprobe", output.getvalue())

    def test_runtime_diagnostic_inline_span_is_locale_invariant(self) -> None:
        fixture = "Diagnostic `tensor copy into shape mismatch`; keyword `copy`."
        rendered = self.pipeline.render_with_glossary(
            fixture, {"copy": "拷贝"}, {"copy"}, path="fixture.md"
        )
        self.assertIn("`tensor copy into shape mismatch`", rendered)
        self.assertIn("keyword `拷贝`", rendered)

    def test_unknown_key_is_a_render_error(self) -> None:
        keys = {"dum"}
        with self.assertRaises(self.pipeline.SubstitutionError) as apply_error:
            self.pipeline.render_with_glossary(
                LOCALE_DOC, {}, keys, path="fixture.md"
            )
        self.assertIn("unknown glossary key 'dum'", str(apply_error.exception))

    def test_glossary_spine_rejects_extra_and_missing_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "glossary.zh-Hant.toml"
            path.write_text(
                self.pipeline.dumps_glossary("zh-Hant", {"dum": "當", "ghost": "x"}),
                encoding="utf-8",
            )
            with self.assertRaises(self.pipeline.SubstitutionError) as extra:
                self.pipeline.load_glossary(path, spine={"dum", "fixum"})
            self.assertIn("ghost", str(extra.exception))
            self.assertIn("fixum", str(extra.exception))

    def test_zero_residual_rejects_stray_marker_in_ebnf(self) -> None:
        doc = "```ebnf\nx ::= '§{not a label}'\n```\n"
        with self.assertRaises(self.pipeline.SubstitutionError) as raised:
            self.pipeline.apply_glossary(doc, {}, path="stray.md")
        self.assertIn("zero-residual", str(raised.exception))

    def test_live_identity_pack_and_zh_hant_cannot_rot(self) -> None:
        pipeline = self.pipeline
        source = default_source_fg(pipeline)
        sidecar = source.with_name("sidecar.en.toml")
        identity, _jsonl = pipeline.generated_artifacts(source, sidecar)
        keys = pipeline.keyword_spine(
            source.read_text(encoding="utf-8"), source
        )
        roundtrip = pipeline.render_with_glossary(
            identity, pipeline.identity_glossary(keys), keys, path="EBNF.md"
        )
        self.assertEqual(roundtrip, identity)

        glossary_path = source.with_name("glossary.zh-Hant.toml")
        self.assertTrue(glossary_path.is_file(), glossary_path)
        en_glossary = pipeline.load_glossary(source.with_name("glossary.en.toml"), spine=keys)
        glossary = pipeline.load_glossary(glossary_path, spine=keys, fallback=en_glossary)
        rendered = pipeline.render_with_glossary(
            identity, glossary, keys, path="EBNF.zh-Hant.md", locale="zh-Hant"
        )
        self.assertIn("glossary.zh-Hant.toml", rendered)
        self.assertNotIn("adStmt", rendered)
        self.assertIn("statement_core", rendered)
        self.assertIn("annotation*", rendered)
        ebnf_inner = next(
            inner
            for kind, _p, inner, _s in pipeline.iter_markdown_parts(rendered)
            if kind == "ebnf"
        )
        self.assertNotIn("§{", ebnf_inner)

    def test_each_live_glossary_unknown_key_is_fatal(self) -> None:
        pipeline = self.pipeline
        source = default_source_fg(pipeline)
        keys = pipeline.keyword_spine(source.read_text(encoding="utf-8"), source)
        en_glossary = pipeline.load_glossary(source.with_name("glossary.en.toml"), spine=keys)
        for locale in pipeline.LOCALES:
            path = source.with_name(f"glossary.{locale}.toml")
            self.assertTrue(path.is_file(), path)
            fallback = None if locale in pipeline.CORE_EBNF_LOCALES else en_glossary
            mapping = pipeline.load_glossary(path, spine=keys, fallback=fallback)
            poisoned = dict(mapping)
            poisoned["not_a_keyword"] = "x"
            with tempfile.TemporaryDirectory() as tmp:
                poison_path = Path(tmp) / f"glossary.{locale}.toml"
                poison_path.write_text(
                    pipeline.dumps_glossary(locale, poisoned),
                    encoding="utf-8",
                )
                with self.assertRaises(pipeline.SubstitutionError) as raised:
                    pipeline.load_glossary(poison_path, spine=keys, fallback=fallback)
                self.assertIn("not_a_keyword", str(raised.exception))

    def test_localized_inline_schema_and_constant(self) -> None:
        pipeline = self.pipeline
        source = default_source_fg(pipeline)
        identity, _ = pipeline.generated_artifacts(source, source.with_name("sidecar.en.toml"))
        keys = pipeline.keyword_spine(source.read_text(encoding="utf-8"), source)
        self.assertIn("`schema S { columna signatus id }`", identity)
        self.assertIn("`fixum signatus LIMES = 4096`", identity)
        en_glossary = pipeline.load_glossary(source.with_name("glossary.en.toml"), spine=keys)
        for locale, schema, constant in (
            ("en", "schema S { column signed id }", "const signed LIMES = 4096"),
            ("he", "סכמה S { עמודה עם_סימן id }", "קבוע עם_סימן LIMES = 4096"),
        ):
            with self.subTest(locale=locale):
                fallback = None if locale in pipeline.CORE_EBNF_LOCALES else en_glossary
                glossary = pipeline.load_glossary(
                    source.with_name(f"glossary.{locale}.toml"), spine=keys, fallback=fallback
                )
                rendered = pipeline.render_with_glossary(identity, glossary, keys, locale=locale)
                self.assertIn(f"`{schema}`", rendered)
                self.assertIn(f"`{constant}`", rendered)
        fixture = "`columna signatus id` `columna T signatus` la `columna signatus id`\n```fab\ncolumna signatus id\n```\n"
        glossary = pipeline.load_glossary(source.with_name("glossary.en.toml"), spine=keys)
        rendered = pipeline.render_with_glossary(fixture, glossary, keys, locale=None)
        self.assertIn("`column signed id`", rendered)
        marked = pipeline.mark_template(fixture, keys, frozenset({"signatus"}))
        self.assertIn("`§{columna} §{signatus} id`", marked)
        self.assertIn("`§{columna} T §{signatus}`", marked)
        self.assertIn("la `columna signatus id`", marked)
        self.assertIn("```fab\ncolumna signatus id\n```", marked)

    def test_en_locale_renders_english_keyword_terminals(self) -> None:
        pipeline = self.pipeline
        self.assertIn("en", pipeline.LOCALES)
        self.assertNotIn("la", pipeline.LOCALES, "la stays the canonical EBNF.md")
        source = default_source_fg(pipeline)
        sidecar = source.with_name("sidecar.en.toml")
        identity, _jsonl = pipeline.generated_artifacts(source, sidecar)
        keys = pipeline.keyword_spine(source.read_text(encoding="utf-8"), source)
        glossary_path = source.with_name("glossary.en.toml")
        glossary = pipeline.load_glossary(glossary_path, spine=keys)

        # Every glossary spelling is the `en` pack's own keyword or type surface.
        pack = tomllib.loads(
            (pipeline.RADIX / "locale" / "en" / "pack.toml").read_text(encoding="utf-8")
        )
        for key, spelling in glossary.items():
            surfaces = [
                value["canonical"] if isinstance(value, dict) else value
                for table in ("keywords", "types")
                for name, value in pack.get(table, {}).items()
                if name == key
            ]
            self.assertTrue(
                spelling in surfaces or spelling == key,
                f"glossary {key} = {spelling!r} is not an en pack surface",
            )

        rendered = pipeline.render_with_glossary(
            identity, glossary, keys, path="EBNF.en.md", locale="en"
        )
        self.assertIn("glossary.en.toml", rendered)
        fence = next(
            inner
            for kind, _p, inner, _s in pipeline.iter_markdown_parts(rendered)
            if kind == "ebnf"
        )
        terminals = set(pipeline.rhs_literals(fence))
        self.assertIn("fn", terminals)
        self.assertIn("let", terminals)
        self.assertIn("if", terminals)
        self.assertNotIn("functio", terminals)
        self.assertNotIn("sit", terminals)
        self.assertNotIn("si", terminals)
        for latin in ("functio", "sit", "si", "redde", "fixum", "itera"):
            self.assertNotIn(f"'{latin}'", fence)
        clause = next(
            line for line in fence.splitlines() if line.startswith("filum_clause ::= ")
        )
        self.assertEqual(clause, "filum_clause ::= 'thread' ('lane' | 'group' | 'ordered')")


if __name__ == "__main__":
    unittest.main()
