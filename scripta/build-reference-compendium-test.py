#!/usr/bin/env python3
"""Fixture tests for the pure conversion logic in build-reference-compendium.py.

No faber binary, no TeX, no fonts: Markdown to LaTeX, escaping, grammar rows,
cross-links and document assembly over small in-memory inputs.
"""

from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("build-reference-compendium.py")
SPEC = importlib.util.spec_from_file_location("build_reference_compendium", SCRIPT)
book = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = book
SPEC.loader.exec_module(book)


def sample_export() -> dict:
    return {
        "version": "9.9.9",
        "locale": "en",
        "entries": [
            {
                "slug": "angle-open",
                "term": "<",
                "kind": "keyword",
                "category": "type",
                "canonical": True,
                "summary": "Declares a type alias.",
                "syntax": "type <name> = <type>",
                "grammar": ["typus_decl"],
                "grammar_rules": [{"id": "typus_decl", "region": "rewrite", "rhs": "'type' IDENTIFIER '=' type_annotation"}],
                "related": ["await", "ghost"],
                "explain_latex": "\\subsection*{Model}\nAn alias.\n\\[ a = b \\]\n",
                "body": "```fab\ntype N = int\n```\n",
            },
            {
                "slug": "await",
                "term": "await",
                "kind": "keyword",
                "category": "async",
                "canonical": True,
                "summary": "Waits.",
                "syntax": "await x",
                "grammar": [],
                "aliases": ["wait"],
                "body": "=====\nawait - header\n=====\n\n```fab\nmain {\n}\n```\n",
            },
            {
                "slug": "plus",
                "term": "+",
                "kind": "operator",
                "category": "arithmetic",
                "canonical": True,
                "summary": "Adds.",
                "syntax": "a + b",
                "grammar": [],
                "related": ["wait"],
                "body": "```fab\nmain {\n}\n```\n",
            },
        ],
        "redirects": [
            {"term": "old", "canonical_term": "await", "canonical_slug": "await", "summary": "Legacy spelling."}
        ],
        "grammar": [
            {"id": "typus_decl", "region": "rewrite", "rhs": "'type' IDENTIFIER '=' type_annotation"},
            {"id": "type_annotation", "region": "rewrite", "rhs": "IDENTIFIER"},
            {"id": "IDENTIFIER", "region": "lexicon", "rhs": ""},
        ],
    }


class EscapingTest(unittest.TestCase):
    def test_tex_specials_are_escaped_in_prose(self):
        self.assertEqual(book.escape_text("a & b % c # d _ e"), r"a \& b \% c \# d \_ e")
        self.assertEqual(book.escape_text("{x}"), r"\{x\}")
        self.assertEqual(book.escape_text("a~b^c"), r"a\textasciitilde{}b\textasciicircum{}c")
        self.assertIn(r"\textbackslash{}", book.escape_text("a\\b"))

    def test_smart_quotes(self):
        self.assertEqual(book.escape_text('say "hi" now'), "say \u201chi\u201d now")
        self.assertEqual(book.escape_text("it's"), "it\u2019s")

    def test_faber_glyphs_in_prose_use_the_monospace_face(self):
        self.assertEqual(book.escape_text("a \u21e5 b"), "a \\texttt{\u21e5} b")
        self.assertEqual(book.escape_text("\u2192\u21e5"), "\\texttt{\u2192\u21e5}")
        self.assertEqual(book.escape_text("caf\u00e9 \u00a7"), "caf\u00e9 \u00a7")

    def test_code_escape_keeps_text_literal(self):
        self.assertEqual(book.escape_code('a_b "c"'), r'a\_b "c"')

    def test_labels_are_sanitized(self):
        self.assertEqual(book.sanitize_label("a b/c#d"), "a_b_c_d")

    def test_unsupported_glyph_becomes_visible_marker(self):
        saved = book.MONO_COVERAGE
        book.MONO_COVERAGE = {ord("\u2192")}
        try:
            self.assertEqual(book.drawable("\u2192 \U0001f600"), "\u2192 <U+1F600>")
        finally:
            book.MONO_COVERAGE = saved


class InlineTest(unittest.TestCase):
    def test_code_span(self):
        self.assertEqual(book.inline_to_tex("use `a_b` here"), r"use \texttt{a\_b} here")
        self.assertEqual(book.inline_to_tex("``a ` b``"), r"\texttt{a ` b}")

    def test_math_passes_through_untouched(self):
        self.assertEqual(book.inline_to_tex(r"for $x_1 \le y$ ok"), r"for $x_1 \le y$ ok")
        self.assertEqual(
            book.inline_to_tex(r"$\texttt{via floor} \mapsto \lfloor x \rfloor$"),
            r"$\texttt{via floor} \mapsto \lfloor x \rfloor$",
        )

    def test_display_math(self):
        out = book.inline_to_tex(r"$$a \;/\; b = c.$$")
        self.assertIn(r"\begin{fitmath}a \;/\; b = c.\end{fitmath}", out)

    def test_escaped_dollar_and_lone_dollar_are_text(self):
        self.assertEqual(book.inline_to_tex(r"cost \$5 and $ 6"), r"cost \$5 and \$ 6")

    def test_emphasis(self):
        self.assertEqual(book.inline_to_tex("**bold** and *it* and _it2_"), r"\textbf{bold} and \emph{it} and \emph{it2}")
        self.assertEqual(book.inline_to_tex("snake_case_name"), r"snake\_case\_name")
        self.assertEqual(book.inline_to_tex("a * b"), "a * b")

    def test_links(self):
        self.assertEqual(
            book.inline_to_tex("[site](https://example.org/a#b)"),
            r"\href{https://example.org/a\#b}{site}",
        )
        self.assertEqual(book.inline_to_tex("<https://example.org>"), r"\url{https://example.org}")

    def test_code_inside_emphasis(self):
        self.assertEqual(book.inline_to_tex("**use `x`**"), r"\textbf{use \texttt{x}}")


class BlockTest(unittest.TestCase):
    def test_headings_map_to_chapter_section_subsection(self):
        out = book.markdown_to_tex("# One\n\n## Two\n\n### Three\n")
        self.assertIn("\\chapter{One}", out)
        self.assertIn("\\section{Two}", out)
        self.assertIn("\\subsection{Three}", out)

    def test_heading_with_code_gets_a_pdf_string(self):
        out = book.heading_to_tex(2, "The `trap` form")
        self.assertIn(r"\texorpdfstring{The \texttt{trap} form}{The trap form}", out)

    def test_paragraphs_join_lines(self):
        out = book.markdown_to_tex("one\ntwo\n\nthree\n")
        self.assertIn("one two", out)
        self.assertIn("three", out)

    def test_bullet_and_numbered_lists(self):
        out = book.markdown_to_tex("- a\n- b `c`\n\n1. x\n2. y\n")
        self.assertIn("\\begin{itemize}", out)
        self.assertIn("\\item b \\texttt{c}", out)
        self.assertIn("\\begin{enumerate}", out)
        self.assertEqual(out.count("\\item"), 4)

    def test_nested_list(self):
        out = book.markdown_to_tex("- a\n  - b\n  - c\n- d\n")
        self.assertEqual(out.count("\\begin{itemize}"), 2)
        self.assertEqual(out.count("\\item"), 4)

    def test_list_item_continuation_line(self):
        out = book.markdown_to_tex("- first line\n  second line\n- next\n")
        self.assertIn("first line second line", out)

    def test_blockquote(self):
        out = book.markdown_to_tex("> quoted `x`\n> more\n")
        self.assertIn("\\begin{quote}", out)
        self.assertIn("quoted \\texttt{x} more", out)

    def test_pipe_table(self):
        md = "| Form | Syntax |\n| --- | --- |\n| Propagate | `a | b` |\n| Fallback | $R$ |\n"
        out = book.markdown_to_tex(md)
        self.assertIn("\\begin{longtable}", out)
        self.assertIn("\\textbf{Form} & \\textbf{Syntax}", out)
        self.assertIn("Propagate & \\texttt{a | b}", out)
        self.assertIn("Fallback & $R$", out)

    def test_table_cell_split_respects_code_and_math(self):
        self.assertEqual(book.split_table_row("| a | `x|y` | $|z|$ |"), ["a", "`x|y`", "$|z|$"])
        self.assertEqual(book.split_table_row(r"| a \| b | c |"), ["a | b", "c"])

    def test_fab_fence_is_a_verbatim_codebox(self):
        out = book.markdown_to_tex('```fab\nmain {\n\tprint "\\n"\n}\n```\n')
        self.assertIn("\\begin{codebox}\n\\begin{Verbatim}", out)
        self.assertIn('    print "\\n"', out)
        self.assertNotIn("title=", out)

    def test_fence_info_strings_become_captions(self):
        reject = book.markdown_to_tex("```fab reject=E0288\nx\n```\n")
        self.assertIn("[title={rejected with E0288}]", reject)
        named = book.markdown_to_tex("```fab file=src/main.fab\nx\n```\n")
        self.assertIn("[title={src/main.fab}]", named)
        toml = book.markdown_to_tex("```toml\nx = 1\n```\n")
        self.assertIn("[title={toml}]", toml)

    def test_fence_content_is_not_markdown(self):
        out = book.markdown_to_tex("```fab\n# not a heading\n| not | table |\n```\n")
        self.assertNotIn("\\chapter", out)
        self.assertNotIn("longtable", out)
        self.assertIn("# not a heading", out)


class GrammarTest(unittest.TestCase):
    IDS = {"typus_decl", "type_annotation"}

    def test_production_row_has_three_aligned_columns(self):
        rule = {"id": "typus_decl", "region": "rewrite", "rhs": "'type' IDENTIFIER type_annotation"}
        row = book.production_row(rule, self.IDS, anchor=True)
        self.assertIn(r"\gramlabel{grammar:typus_decl}", row)
        self.assertEqual(row.count(" & "), 2)
        self.assertIn(r"\texttt{::=}", row)
        self.assertIn(r"\hyperref[grammar:type_annotation]{type\_annotation}", row)
        self.assertNotIn("hyperref[grammar:IDENTIFIER]", row)
        self.assertIn("'type'", row)

    def test_entry_row_links_its_own_name_to_the_appendix(self):
        rule = {"id": "typus_decl", "region": "rewrite", "rhs": "x"}
        row = book.production_row(rule, self.IDS, anchor=False)
        self.assertTrue(row.startswith(r"\texttt{\hyperref[grammar:typus_decl]{typus\_decl}}"))

    def test_lexical_token_without_rhs(self):
        row = book.production_row({"id": "NUMBER", "region": "lexicon", "rhs": ""}, set(), anchor=True)
        self.assertIn("lexical token", row)

    def test_quoted_literals_are_not_linked_even_when_they_spell_a_production(self):
        out = book.rhs_to_tex("'typus_decl' typus_decl", self.IDS)
        self.assertEqual(out.count("hyperref"), 1)

    def test_appendix_uses_a_tabularx_family_grid_per_region(self):
        out = book.grammar_appendix(sample_export()["grammar"])
        self.assertIn("\\part{Formal Grammar}", out)
        self.assertIn("\\section{Syntactic Productions}", out)
        self.assertIn("\\section{Lexical Tokens}", out)
        self.assertIn(book.GRAMMAR_COLUMNS, out)
        self.assertEqual(out.count("\\begin{xltabular}"), 2)


class ReferenceTest(unittest.TestCase):
    def test_related_resolves_by_term_slug_alias_and_leaves_unknowns_plain(self):
        index = book.Index(sample_export())
        self.assertIn(r"\hyperref[entry:await]", book.entry_link(index, "await"))
        self.assertIn(r"\hyperref[entry:angle-open]", book.entry_link(index, "angle-open"))
        self.assertIn(r"\hyperref[entry:await]", book.entry_link(index, "wait"))
        self.assertIn(r"\hyperref[entry:await]", book.entry_link(index, "old"))
        self.assertEqual(book.entry_link(index, "ghost"), r"\texttt{ghost}")

    def test_entry_renders_every_field(self):
        export = sample_export()
        tex = book.entry_to_tex(export["entries"][0], book.Index(export))
        self.assertIn("\\label{entry:angle-open}", tex)
        self.assertIn("\\texttt{<}", tex)
        self.assertIn("keyword \u00b7 type", tex)
        self.assertIn("Declares a type alias.", tex)
        self.assertIn("\\entryline{Syntax}{\\texttt{type <name> = <type>}}", tex)
        self.assertIn("\\hyperref[grammar:typus_decl]", tex)
        self.assertIn("\\entrysub{Model}", tex)
        self.assertNotIn("\\subsection*{Model}", tex)
        self.assertIn("\\begin{fitmath} a = b \\end{fitmath}", tex)
        self.assertIn("\\begin{codebox}", tex)
        self.assertIn("\\entryline{Related}", tex)
        self.assertIn("\\texttt{ghost}", tex)

    def test_entry_without_latex_or_rules_shows_summary_only(self):
        export = sample_export()
        tex = book.entry_to_tex(export["entries"][1], book.Index(export))
        self.assertIn("Waits.", tex)
        self.assertNotIn("Explanation", tex)
        self.assertNotIn("Grammar", tex)
        self.assertIn("\\entryline{Also}{\\texttt{wait}}", tex)

    def test_corpus_banner_preamble_is_dropped(self):
        body = "=====\nawait - header\nEXPECTED OUTPUT: none\n=====\n\n```fab\nmain {\n}\n```\n"
        out = book.example_to_tex(body)
        self.assertNotIn("EXPECTED", out)
        self.assertIn("\\begin{Verbatim}", out)

    def test_prose_preamble_is_kept(self):
        out = book.example_to_tex("It is a request.\n\n```fab\nmain {\n}\n```\n")
        self.assertIn("It is a request.", out)

    def test_grouping_by_kind_then_category_and_order(self):
        tex = book.construct_reference(sample_export())
        self.assertLess(tex.index("\\chapter{Keywords}"), tex.index("\\chapter{Operators}"))
        self.assertLess(tex.index("\\section{Async}"), tex.index("\\section{Type}"))
        self.assertLess(tex.index("\\chapter{Operators}"), tex.index("\\chapter{Legacy Spellings}"))
        self.assertIn("\\section{Arithmetic}", tex)

    def test_every_entry_opens_a_page(self):
        export = sample_export()
        export["entries"].append(dict(export["entries"][1], slug="awaits", term="awaits"))
        tex = book.construct_reference(export)
        # The first category of a chapter follows the chapter's own page break.
        self.assertIn("\\chapter{Keywords}\n\n\\section{Async}", tex)
        # A later category heading shares the page of its first entry.
        self.assertIn("\\clearpage\n\\section{Type}", tex)
        # A second entry in the same category starts a new page.
        self.assertIn("\\clearpage\n\\phantomsection\\label{" + book.entry_label("awaits") + "}", tex)
        self.assertNotIn("\\needspace", tex)

    def test_unknown_kind_follows_known_kinds(self):
        export = sample_export()
        export["entries"].append(dict(export["entries"][2], slug="zz", term="zz", kind="zebra", category="stripes"))
        tex = book.construct_reference(export)
        self.assertLess(tex.index("\\chapter{Operators}"), tex.index("\\chapter{Zebras}"))


class DocumentTest(unittest.TestCase):
    def test_version_parsing(self):
        self.assertEqual(book.parse_version("faber 1.34.0\n"), "1.34.0")
        self.assertEqual(book.parse_version("2.0.0-rc.1"), "2.0.0-rc.1")
        with self.assertRaises(ValueError):
            book.parse_version("  \n")

    def test_document_carries_version_locale_date_and_all_parts_in_order(self):
        chapters = ["# First\n\nBody one.\n", "# Second\n\nBody two.\n"]
        tex = book.build_document("1.2.3", "en", "2026-01-02", "/fonts", chapters, sample_export())
        self.assertNotIn("@@", tex)
        self.assertIn("Faber 1.2.3", tex)
        self.assertIn("Generated 2026-01-02", tex)
        self.assertIn("Path = /fonts/,", tex)
        self.assertEqual(tex.count("\\fancyhead[R]"), 2)
        self.assertIn("\\tableofcontents", tex)
        positions = [
            tex.index("\\part{Language Guide}"),
            tex.index("\\chapter{First}"),
            tex.index("\\chapter{Second}"),
            tex.index("\\part{Construct Reference}"),
            tex.index("\\part{Formal Grammar}"),
        ]
        self.assertEqual(positions, sorted(positions))


class FontCoverageTest(unittest.TestCase):
    def test_cmap_format_12_and_4_are_read(self):
        def font(subtable: bytes) -> bytes:
            header = struct.pack(">IHHHH", 0x00010000, 1, 0, 0, 0)
            record = struct.pack(">4sIII", b"cmap", 0, 12 + 16, len(subtable) + 12)
            cmap = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 10, 12) + subtable
            return header + record + cmap

        format12 = struct.pack(">HHIII", 12, 0, 28, 0, 1) + struct.pack(">III", 0x41, 0x43, 1)
        format4 = (
            struct.pack(">HHHHHHH", 4, 32, 0, 4, 4, 1, 0)
            + struct.pack(">2H", 0x45, 0xFFFF)
            + struct.pack(">H", 0)
            + struct.pack(">2H", 0x44, 0xFFFF)
            + struct.pack(">2h", 0, 1)
            + struct.pack(">2H", 0, 0)
        )
        with tempfile.TemporaryDirectory() as directory:
            path12 = Path(directory) / "a.ttf"
            path12.write_bytes(font(format12))
            self.assertEqual(book.read_font_coverage(path12), {0x41, 0x42, 0x43})
            path4 = Path(directory) / "b.ttf"
            path4.write_bytes(font(format4))
            self.assertTrue({0x44, 0x45} <= book.read_font_coverage(path4))


if __name__ == "__main__":
    unittest.main()
