#!/usr/bin/env python3
"""Unit tests for the Earley core in scripta/grammar-earley.py (stage 5 "grammar")."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("grammar_earley", Path(__file__).with_name("grammar-earley.py"))
GE = importlib.util.module_from_spec(SPEC)
sys.modules["grammar_earley"] = GE
SPEC.loader.exec_module(GE)


def parser(productions: dict[str, str], start: str | None = None):
    return GE.Earley(GE.ebnf_to_bnf(productions), start or next(iter(productions)))


def lits(*words: str, nl: tuple[int, ...] = (0,)):
    """Tokens that match exactly their literal; `nl` = indices with a line break before."""
    return [frozenset({f"'{w}'"}) for w in words], [i in nl for i in range(len(words))]


def verdict(p, *words: str, nl: tuple[int, ...] = (0,)):
    chart = p.recognize(*lits(*words, nl=nl))
    return chart.accepted, (p.count(chart) if chart.accepted else (0, None))


class EbnfTest(unittest.TestCase):
    def test_groups_repeats_and_options_desugar(self):
        p = parser({"s": "'a' ('b' | 'c')* 'd'? 'e'+"})
        self.assertTrue(verdict(p, "a", "e")[0])
        self.assertTrue(verdict(p, "a", "b", "c", "b", "d", "e", "e")[0])
        self.assertFalse(verdict(p, "a", "d")[0])
        self.assertFalse(verdict(p, "a", "e", "d")[0])

    def test_unbalanced_group_is_an_error(self):
        with self.assertRaises(ValueError):
            GE.ebnf_to_bnf({"s": "('a' 'b'"})


class ShapedArrowGrammarTest(unittest.TestCase):
    def test_shaped_arrows_follow_conversion_slots(self):
        source = GE.RADIX / "grammar" / "sources" / "source.fg"
        grammar = GE.load_pipeline().parse_source(source.read_text(encoding="utf-8"), path=str(source))
        rules = {p.name: p.rhs for p in grammar.productions if p.region == "rewrite"}
        cast = parser({"cast_expr": rules["cast_expr"], "gradient_expr": "'value'",
                       "type_annotation": "'type'", "conversio_expr": "'↦' 'type'",
                       "via_clause": "'via' 'hint'", "inline_default": "'⊥' 'default'"})
        self.assertTrue(verdict(cast, "value", "↠", "type", "via", "hint", "⊥", "default")[0])
        self.assertFalse(verdict(cast, "value", "↠", "0", "‥", "10")[0])
        assignment = parser({"assignment": rules["assignment"], "transfer": "'place'",
                             "via_clause": "'via' 'hint'", "inline_default": "'⊥' 'default'"})
        self.assertTrue(verdict(assignment, "place", "↞", "place", "↞", "place", "via", "hint")[0])
        self.assertTrue(verdict(assignment, "place", "↤", "place", "⊥", "default")[0])
        decl = parser({"varia_decl": rules["varia_decl"], "type_annotation": "'type'",
                       "IDENTIFIER": "'name'", "assignment": "'value'",
                       "expression": "'value'", "value_marker": "'copy'",
                       "via_clause": "'via' 'hint'", "inline_default": "'⊥' 'default'"})
        self.assertTrue(verdict(decl, "varia", "type", "name", "↞", "value", "via", "hint", "⊥", "default")[0])
        self.assertTrue(verdict(decl, "varia", "type", "name", "↤", "value", "via", "hint")[0])


class ImaginaryPostfixGrammarTest(unittest.TestCase):
    def test_imaginary_and_transpose_are_postfix_suffixes(self):
        source = GE.RADIX / "grammar" / "sources" / "source.fg"
        grammar = GE.load_pipeline().parse_source(source.read_text(encoding="utf-8"), path=str(source))
        rules = {p.name: p.rhs for p in grammar.productions if p.region == "rewrite"}
        productions = {name: rules[name] for name in ("call_expr", "imaginary_suffix", "transpose_suffix")}
        productions.update({"primary": "'value'", "call_suffix": "'call'", "member_suffix": "'member'",
                            "optional_suffix": "'optional'", "non_null_suffix": "'non_null'"})
        p = parser(productions, "call_expr")
        self.assertTrue(verdict(p, "value", "ⅈ", "ⅈ")[0])
        self.assertTrue(verdict(p, "value", "⊺", "ⅈ")[0])
        self.assertFalse(verdict(p, "ⅈ", "value")[0])
        self.assertEqual(GE.KIND_LITERALS["Imaginary"], "ⅈ")


class RecognizerTest(unittest.TestCase):
    ARITH = {
        "expr": "term (('+' | '-') term)*",
        "term": "atom ('*' atom)*",
        "atom": "'n' | '(' expr ')'",
    }

    def test_accepts_and_rejects(self):
        p = parser(self.ARITH)
        self.assertEqual(verdict(p, "n", "+", "n", "*", "(", "n", "-", "n", ")"), (True, (1, None)))
        self.assertFalse(verdict(p, "n", "+")[0])
        self.assertFalse(verdict(p, "(", "n")[0])

    def test_rejection_reports_the_furthest_set(self):
        p = parser(self.ARITH)
        chart = p.recognize(*lits("n", "+", "+", "n"))
        self.assertFalse(chart.accepted)
        self.assertEqual(chart.reached, 2)  # the second '+' cannot be scanned

    def test_empty_input_and_nullable_start(self):
        p = parser({"prog": "stmt*", "stmt": "'x'"})
        self.assertEqual(verdict(p), (True, (1, None)))
        self.assertTrue(verdict(p, "x", "x")[0])

    def test_nullable_middle_symbols(self):
        p = parser({"s": "'a' opt opt 'b'", "opt": "'c'?"})
        self.assertTrue(verdict(p, "a", "b")[0])
        self.assertTrue(verdict(p, "a", "c", "b")[0])


class AmbiguityTest(unittest.TestCase):
    def test_ambiguous_grammar_counts_two_parses_and_names_the_node(self):
        p = parser({"e": "e '+' e | 'n'"})
        accepted, (count, node) = verdict(p, "n", "+", "n", "+", "n")
        self.assertTrue(accepted)
        self.assertEqual(count, 2)
        self.assertEqual(node, ("e", 0, 5))

    def test_single_operator_is_unambiguous(self):
        p = parser({"e": "e '+' e | 'n'"})
        self.assertEqual(verdict(p, "n", "+", "n"), (True, (1, None)))

    def test_narrowest_ambiguous_node_is_reported(self):
        p = parser({"s": "'x' e 'y'", "e": "e '+' e | 'n'"})
        _, (count, node) = verdict(p, "x", "n", "+", "n", "+", "n", "y")
        self.assertEqual(count, 2)
        self.assertEqual(node, ("e", 1, 6))

    def test_statement_juxtaposition_ambiguity(self):
        # `a -b` is one subtraction or two statements when nothing separates them.
        p = parser({"prog": "expr*", "expr": "expr '-' 'a' | '-' 'a' | 'a'"})
        self.assertEqual(verdict(p, "a", "-", "a")[1][0], 2)


class ZeroWidthTest(unittest.TestCase):
    def test_newline_is_a_test_on_the_next_token(self):
        p = parser({"s": "'a' NEWLINE 'b'"})
        self.assertTrue(verdict(p, "a", "b", nl=(0, 1))[0])
        self.assertFalse(verdict(p, "a", "b", nl=(0,))[0])

    def test_newline_matches_end_of_input(self):
        p = parser({"s": "'a' NEWLINE"})
        self.assertTrue(verdict(p, "a")[0])

    def test_no_newline(self):
        p = parser({"s": "'a' NO_NEWLINE 'b'"})
        self.assertTrue(verdict(p, "a", "b", nl=(0,))[0])
        self.assertFalse(verdict(p, "a", "b", nl=(0, 1))[0])

    def test_non_newline_token_wildcard_stops_at_line_break(self):
        p = parser({"s": "ann 'z'", "ann": "'@' NON_NEWLINE_TOKEN* NEWLINE"})
        self.assertTrue(verdict(p, "@", "q", "r", "z", nl=(0, 3))[0])
        self.assertFalse(verdict(p, "@", "q", "r", "z", nl=(0,))[0])


class TokenStreamTest(unittest.TestCase):
    def test_list_bits_sugar_does_not_extend_other_width_classes(self):
        for marker in ("b8", "b16", "b32", "b64"):
            matches = {
                name for name, pattern in GE.WIDTH_CLASSES
                if pattern.fullmatch("l" + marker)
            }
            self.assertEqual(matches, {"LISTA_WIDTH_SUGAR"})
            for prefix in ("t", "s", "v", "m"):
                self.assertFalse(any(
                    pattern.fullmatch(prefix + marker)
                    for _, pattern in GE.WIDTH_CLASSES
                ))
        for unknown in ("lb7", "lb128", "lB8", "llb8"):
            self.assertFalse(any(
                pattern.fullmatch(unknown) for _, pattern in GE.WIDTH_CLASSES
            ))

    def test_lex_payload_maps_to_terminal_sets(self):
        raw = b"si x \xe2\x89\xa2 \xe2\x88\x9e\n"  # si x ≢ ∞
        lexed = {
            "body_byte_offset": 0,
            "tokens": [
                {"kind": "Ident(Symbol(0))", "span": [0, 2], "text": "si", "keyword": "si"},
                {"kind": "Ident(Symbol(1))", "span": [3, 4], "text": "x"},
                {"kind": "BangEq", "span": [5, 8]},
                {"kind": "Float(inf)", "span": [9, 12]},
                {"kind": "Newline", "span": [12, 13]},
                {"kind": "Eof", "span": [13, 13]},
            ],
        }
        terms, nl, spans = GE.token_stream(lexed, raw, {"'si'", "'≢'", "'∞'"})
        self.assertEqual(len(terms), 4)
        self.assertIn("'si'", terms[0])
        self.assertIn("IDENTIFIER", terms[0])
        self.assertNotIn("'si'", terms[1])
        self.assertEqual({t for t in terms[2] if t.startswith("'")}, {"'≢'"})
        self.assertEqual(terms[3], frozenset({"NUMBER", "'∞'"}))
        self.assertEqual(nl, [True, False, False, False])
        self.assertEqual(spans[2], (5, 8))


    def test_regex_literal_maps_the_type_word_and_the_raw_body(self):
        raw = b"regex /ab/ regex\n"
        lexed = {
            "body_byte_offset": 0,
            "tokens": [
                {"kind": "Ident(Symbol(0))", "span": [0, 5], "text": "regex"},
                {"kind": "RegexString(Symbol(1))", "span": [6, 10]},
                {"kind": "Ident(Symbol(0))", "span": [11, 16], "text": "regex"},
                {"kind": "Newline", "span": [16, 17]},
            ],
        }
        terms, _, _ = GE.token_stream(lexed, raw, set())
        self.assertIn("REGEX_TYPE_WORD", terms[0])
        self.assertEqual(terms[1], frozenset({"REGEX_BODY"}))
        # a `regex` word not followed by a body is an ordinary identifier
        self.assertNotIn("REGEX_TYPE_WORD", terms[2])
        self.assertIn("IDENTIFIER", terms[2])

    def test_big_integer_is_a_number_never_a_natural(self):
        raw = b"18446744073709551616 7\n"
        lexed = {
            "body_byte_offset": 0,
            "tokens": [
                {"kind": "BigInteger(Symbol(0))", "span": [0, 20]},
                {"kind": "Integer(7)", "span": [21, 22]},
                {"kind": "Newline", "span": [22, 23]},
            ],
        }
        terms, _, _ = GE.token_stream(lexed, raw, set())
        self.assertEqual(terms[0], frozenset({"NUMBER"}))
        self.assertEqual(terms[1], frozenset({"NUMBER", "NATURAL"}))

    def test_small_number_marks_every_number_but_a_big_integer(self):
        lexed = {
            "tokens": [
                {"kind": "BigInteger(Symbol(0))"},
                {"kind": "Newline"},
                {"kind": "Integer(7)"},
                {"kind": "Float(2.5)"},
                {"kind": "Ident(Symbol(1))"},
                {"kind": "Eof"},
            ],
        }
        terms = [frozenset({"NUMBER"}), frozenset({"NUMBER", "NATURAL"}), frozenset({"NUMBER"}), frozenset({"IDENTIFIER"})]
        marked = GE.mark_small_numbers(terms, lexed)
        self.assertEqual(marked[0], frozenset({"NUMBER"}))
        self.assertEqual(marked[1], frozenset({"NUMBER", "NATURAL", "SMALL_NUMBER"}))
        self.assertEqual(marked[2], frozenset({"NUMBER", "SMALL_NUMBER"}))
        self.assertEqual(marked[3], frozenset({"IDENTIFIER"}))

    def test_big_integer_is_barred_from_enum_member_and_json_number(self):
        # The productions as `source.fg` spells them: NUMBER in every position.
        productions = GE.restrict_big_integer(
            {
                "enum_member": "IDENTIFIER ('=' ('-'? NUMBER | STRING))?",
                "json_number": "NUMBER",
                "literal": "NUMBER | STRING",
                "negated_number": "'-' NUMBER",
            }
        )
        self.assertEqual(productions["enum_member"], "IDENTIFIER ('=' ('-'? SMALL_NUMBER | STRING))?")
        self.assertEqual(productions["json_number"], "SMALL_NUMBER")
        self.assertEqual(productions["literal"], "NUMBER | STRING")
        self.assertEqual(productions["negated_number"], "'-' NUMBER")
        big, small = frozenset({"NUMBER"}), frozenset({"NUMBER", "SMALL_NUMBER"})
        ident = frozenset({"IDENTIFIER"})
        eq = frozenset({"'='"})

        def accepts(start: str, *terms: frozenset[str]) -> bool:
            p = GE.Earley(GE.ebnf_to_bnf(productions), start)
            return p.recognize(list(terms), [False] * len(terms)).accepted

        self.assertTrue(accepts("literal", big))
        self.assertTrue(accepts("literal", small))
        self.assertFalse(accepts("json_number", big))
        self.assertTrue(accepts("json_number", small))
        self.assertFalse(accepts("enum_member", ident, eq, big))
        self.assertTrue(accepts("enum_member", ident, eq, small))


class EnumBigValueExpectedOverAcceptanceTest(unittest.TestCase):
    """ear-enum: the named, expected Earley over-acceptance of `ordo E { a = <big> }`.

    The real parser rejects a BigInteger enum member value, and `enum_member` here
    rejects it too (`restrict_big_integer`). The whole program is still accepted
    because `source.fg` has no reserved-word and no statement-separator rule: `ordo`
    reads as an IDENTIFIER expression statement and `E { a = <big> }` as a second
    statement (a genus literal, where a BigInteger is a legal expression literal).
    The grammar cannot spell the real parser's rule honestly (it is the sibling
    `source.fg`, D8.8, and the looseness is the documented keyword-as-identifier
    class in `grammar-earley-baseline.toml`), so the over-acceptance is expected.
    This pin fails if it is ever tightened (then drop the baseline header note) and
    proves the identifier reading is the only path."""

    def test_only_the_keyword_as_identifier_reading_accepts_a_big_enum_value(self):
        source = GE.RADIX / "grammar" / "sources" / "source.fg"
        if not source.is_file():
            self.skipTest(f"{source} not present")
        earley, _ = GE.load_grammar(source)
        ident, big = frozenset({"IDENTIFIER"}), frozenset({"NUMBER"})  # no SMALL_NUMBER: a BigInteger token

        def literal(word: str) -> frozenset[str]:
            return frozenset({f"'{word}'"})

        def accepts(first: frozenset[str]) -> bool:
            terms = [first, ident, literal("{"), ident, literal("="), big, literal("}")]
            return earley.recognize(terms, [True] + [False] * (len(terms) - 1)).accepted

        self.assertTrue(accepts(frozenset({"IDENTIFIER", "'ordo'"})))  # the real lexer's token for `ordo`
        self.assertFalse(accepts(literal("ordo")))  # `ordo` as the keyword only: enum_member bars the BigInteger


SPANS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
RAW = b"a b c d e f"


class FuzzDeterminismTest(unittest.TestCase):
    """Fuzz samples are a function of (seed, path, draw) alone, and fuzz is never gated."""

    def setUp(self):
        self._evaluate = GE.evaluate
        GE.evaluate = lambda raw, want_count=True: {"lexed": True, "earley": True, "parser": True, "tokens": 6, "spans": SPANS}

    def tearDown(self):
        GE.evaluate = self._evaluate

    def descs(self, name: str, draws: int = 8, seed: int = 8808) -> list[str]:
        return [row["name"].split(" ", 1)[1] for row in GE.task_fuzz((seed, name, RAW, draws))]  # drop the path

    def test_same_path_same_samples(self):
        self.assertEqual(self.descs("radix/corpus/a.fab"), self.descs("radix/corpus/a.fab"))

    def test_samples_do_not_depend_on_other_files(self):
        alone = self.descs("radix/corpus/a.fab")
        GE.task_fuzz((8808, "radix/corpus/zzz-new.fab", RAW, 8))  # adding another file draws from its own stream
        self.assertEqual(alone, self.descs("radix/corpus/a.fab"))

    def test_different_path_or_seed_changes_samples(self):
        base = self.descs("radix/corpus/a.fab")
        self.assertNotEqual(base, self.descs("radix/corpus/b.fab"))
        self.assertNotEqual(base, self.descs("radix/corpus/a.fab", seed=1))

    def test_rng_streams_are_keyed_on_path_and_draw(self):
        first = [GE.fuzz_rng(1, "x.fab", k).random() for k in range(3)]
        self.assertEqual(first, [GE.fuzz_rng(1, "x.fab", k).random() for k in range(3)])
        self.assertEqual(len(set(first)), 3)
        self.assertNotEqual(GE.fuzz_rng(1, "x.fab", 0).random(), GE.fuzz_rng(1, "y.fab", 0).random())

    def test_unmutable_or_disagreeing_base_is_skipped(self):
        GE.evaluate = lambda raw, want_count=True: {"lexed": True, "earley": True, "parser": False, "spans": SPANS}
        self.assertEqual(GE.task_fuzz((8808, "x.fab", RAW, 3)), [{"family": "fuzz", "name": "x.fab", "skipped": True}])


class GateTest(unittest.TestCase):
    def row(self, family, earley, parser, **extra):
        return {"family": family, "name": "n", "lexed": True, "earley": earley, "parser": parser,
                "parser_shape": "p ▸ q", "earley_shape": "e ▸ f", **extra}

    def test_fuzz_disagreement_is_never_a_baseline_key(self):
        self.assertIsNone(GE.disagreement(self.row("fuzz", True, False, op="swap")))
        self.assertIsNone(GE.disagreement(self.row("fuzz", False, True, op="swap")))

    def test_corpus_and_gen_disagreements_still_gate(self):
        self.assertEqual(GE.disagreement(self.row("corpus", True, False)), ("corpus:n", "parser-rejects"))
        self.assertEqual(GE.disagreement(self.row("gen", True, False)), ("gen:parser-rejects:p ▸ q", "parser-rejects"))
        self.assertIsNone(GE.disagreement(self.row("gen", False, True)))  # tool noise, counted separately
        self.assertIsNone(GE.disagreement(self.row("corpus", True, True)))

    def test_fuzz_families_group_by_direction_and_shape(self):
        rows = [
            self.row("fuzz", True, False, op="swap", name="a swap@1:x"),
            self.row("fuzz", True, False, op="delete", name="b delete@2:y"),
            self.row("fuzz", False, True, op="insert", name="c insert@3:z"),
            self.row("fuzz", True, True, op="insert", name="d insert@4:w"),
            self.row("corpus", True, False),
        ]
        families = GE.fuzz_families(rows)
        self.assertEqual(families[("parser-rejects", "p ▸ q")], ["a swap@1:x", "b delete@2:y"])
        self.assertEqual(families[("grammar-rejects", "e ▸ f")], ["c insert@3:z"])
        self.assertEqual(len(families), 2)

    def test_unclassified_entries_are_named(self):
        found = {"corpus:a": {}, "corpus:b": {}, "corpus:c": {}}
        baseline = {"corpus:a": {"class": "unclassified"}, "corpus:b": {"class": "parser-wrong"}}
        self.assertEqual(GE.unclassified_keys(found, baseline), ["corpus:a"])

    def test_deliberately_stale_corpus_entry_is_named_and_fails_the_gate(self):
        # corpus: stale when its file is gone (no run row can carry its key) or
        # the two parsers now agree. The gate must fail and name the entry.
        baseline = {"corpus:alive.fab": {"class": "grammar-wrong"}, "corpus:gone.fab": {"class": "grammar-wrong"}}
        found = {"corpus:alive.fab": {"direction": "parser-rejects", "note": "n"}}
        stale = GE.stale_baseline_keys(baseline, found, default_budget=True)
        self.assertEqual(stale, ["corpus:gone.fab"])
        code, line = GE.gate_verdict([], [], stale)
        self.assertEqual(code, 1)
        self.assertIn("no longer reproduce", line)

    def test_stale_main_run_exits_1_and_names_the_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.toml"
            baseline.write_text(
                "[[disagreement]]\n"
                "key = \"corpus:corpus/no-such-directory/gone-forever.fab\"\n"
                "direction = \"parser-rejects\"\n"
                "class = \"grammar-wrong\"\n"
                "note = \"synthetic stale entry\"\n",
                encoding="utf-8",
            )
            faber = Path(tmp) / "faber"
            faber.write_bytes(b"")
            original = GE.run_all
            GE.run_all = lambda *args, **kwargs: []  # the stale entry's file is gone: no rows at all
            try:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = GE.main(["--faber", str(faber), "--baseline", str(baseline)])
            finally:
                GE.run_all = original
        self.assertEqual(code, 1)
        self.assertIn("STALE", stdout.getvalue())
        self.assertIn("corpus:corpus/no-such-directory/gone-forever.fab", stdout.getvalue())

    def test_gen_keys_are_stale_only_after_a_default_seed_and_budget(self):
        # A gen key depends on the generated budget: a non-default seed/gen (or a
        # soak, which randomizes both) must never gate gen staleness.
        gen_key = "gen:parser-rejects:'}' ▸ '@'"
        baseline = {gen_key: {"class": "grammar-wrong"}, "corpus:gone.fab": {"class": "grammar-wrong"}}
        self.assertEqual(GE.stale_baseline_keys(baseline, {}, default_budget=False), ["corpus:gone.fab"])
        self.assertTrue(GE.default_budget_run(False, GE.DEFAULT_SEED, GE.DEFAULT_GEN))
        self.assertFalse(GE.default_budget_run(True, GE.DEFAULT_SEED, GE.DEFAULT_GEN))
        self.assertFalse(GE.default_budget_run(False, GE.DEFAULT_SEED + 1, GE.DEFAULT_GEN))
        self.assertFalse(GE.default_budget_run(False, GE.DEFAULT_SEED, GE.DEFAULT_GEN - 1))

    def test_a_default_run_names_stale_corpus_and_gen_keys_alike(self):
        gen_key = "gen:parser-rejects:'}' ▸ '@'"
        baseline = {
            gen_key: {"class": "grammar-wrong"},
            "corpus:agreeing.fab": {"class": "grammar-wrong"},
            "corpus:live.fab": {"class": "grammar-wrong"},
        }
        found = {
            gen_key: {"direction": "parser-rejects", "note": "n"},
            "corpus:live.fab": {"direction": "parser-rejects", "note": "n"},
        }
        self.assertEqual(GE.stale_baseline_keys(baseline, found, default_budget=True), ["corpus:agreeing.fab"])

    def test_a_new_disagreement_fails_the_gate_when_unclassified_and_stale_are_empty(self):
        # Regression: main() returned gate_verdict([], [], stale) when no baseline
        # entry was unclassified, so a NEW disagreement exited 0 and printed "ok".
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.toml"
            baseline.write_text("", encoding="utf-8")  # lists nothing: the hit below is NEW
            faber = Path(tmp) / "faber"
            faber.write_bytes(b"")
            original = GE.run_all
            GE.run_all = lambda *args, **kwargs: [self.row("corpus", True, False, name="corpus/never-seen.fab")]
            try:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = GE.main(["--faber", str(faber), "--baseline", str(baseline)])
            finally:
                GE.run_all = original
        self.assertEqual(code, 1)
        self.assertIn("NEW", stdout.getvalue())
        self.assertIn("corpus:corpus/never-seen.fab", stdout.getvalue())

    def test_gate_verdict_fails_on_new_unclassified_or_stale(self):
        self.assertEqual(GE.gate_verdict([], [], [])[0], 0)
        self.assertEqual(GE.gate_verdict(["corpus:n"], [], [])[0], 1)
        self.assertEqual(GE.gate_verdict([], ["corpus:u"], [])[0], 1)
        self.assertEqual(GE.gate_verdict([], [], ["gen:x"])[0], 1)

    def test_committed_baseline_is_fully_classified_and_fuzz_free(self):
        baseline = GE.read_baseline(GE.BASELINE)
        self.assertEqual([k for k, e in baseline.items() if e["class"] == "unclassified"], [])
        self.assertEqual([k for k in baseline if k.startswith("fuzz:")], [])


if __name__ == "__main__":
    unittest.main()
