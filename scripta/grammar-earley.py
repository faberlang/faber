#!/usr/bin/env python3
"""Stage 5 "grammar": Earley reference parser over `grammar/sources/source.fg`.

DECISIONS D8.8 (the grammar is the master; the parser obeys it). An Earley
recognizer reads the rewrite region of `source.fg` directly (through
`grammar-pipeline.py`'s reader) and consumes the real lexer's tokens
(`faber lex` JSON). Keywords lex as identifiers on every surface; the lex
payload carries each identifier's Latin keyword identity, so one check covers
every reader locale.

The comparison is accept/reject agreement with the Rust parser (`faber parse`)
over three input families:

* corpus  — `corpus`, `native/norma/exempla` (`.fab` files);
* gen     — programs generated from the grammar (fixed seed and budget):
            the grammar allows them, does the parser?
* fuzz    — token mutations of agreeing corpus files: does the parser accept
            junk the grammar rejects, or reject junk the grammar admits?

Inputs with two Earley derivations are reported as grammar ambiguities
(informational; not gated). Known disagreements live in the baseline
(`grammar-earley-baseline.toml`), each with a one-line classification
(`grammar-wrong` | `parser-wrong`; an `unclassified` entry fails the stage);
the stage fails on a corpus or gen disagreement the baseline does not list, and
on a baseline entry that no longer reproduces: a corpus key whose file is gone
or on which the two parsers now agree is stale, and a gen key is stale after a
default seed+budget run (a different budget may simply not sample it). A stale
entry fails the stage and is named for deletion; `--update-baseline` prunes it.

Fuzz is INFORMATIONAL, never gated. Each corpus file draws its own mutations
from an RNG seeded by (seed, repo-relative path, draw index), so editing,
adding or removing one file never changes another file's samples. That makes a
run reproducible, but the set of disagreement families a sample can hit still
depends on the file's tokens, and the grammar is deliberately permissive (no
reserved-word rule, no statement separator), so a new file can surface a new
over-acceptance family with no regression anywhere. A gate keyed on such
families goes red on unrelated edits; fuzz therefore reports families and
counts but the hard gate is corpus + gen only.

Lexicon notes (the grammar's `@lexicon` tier is capture-pending): NEWLINE and
NO_NEWLINE are zero-width tests of "a line break precedes this token";
NON_NEWLINE_TOKEN is any token on the current line; newline and comment tokens
are otherwise trivia. Frontmatter is peeled by the driver before lexing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT = Path(__file__).resolve()
RADIX = SCRIPT.parents[1]
BASELINE = SCRIPT.with_name("grammar-earley-baseline.toml")
CLASSES = ("grammar-wrong", "parser-wrong", "unclassified")
DEFAULT_SEED = 8808
DEFAULT_GEN = 400  # generated-program budget


def load_pipeline():
    spec = importlib.util.spec_from_file_location("grammar_pipeline", SCRIPT.with_name("grammar-pipeline.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["grammar_pipeline"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# EBNF -> BNF
# =============================================================================

RHS_TOKEN_RE = re.compile(r"'[^']*'|[A-Za-z_][A-Za-z0-9_]*|[()|*+?]")
ZERO_WIDTH = frozenset({"NEWLINE", "NO_NEWLINE"})
WILDCARD = "NON_NEWLINE_TOKEN"


def ebnf_to_bnf(productions: dict[str, str]) -> dict[str, list[tuple[str, ...]]]:
    """Desugar `name := rhs` EBNF into BNF alternatives; helpers are `name~n`."""
    rules: dict[str, list[tuple[str, ...]]] = {}
    fresh = Counter()

    def helper(owner: str, alts: list[tuple[str, ...]]) -> str:
        fresh[owner] += 1
        name = f"{owner}~{fresh[owner]}"
        rules[name] = alts
        return name

    for owner, rhs in productions.items():
        toks = RHS_TOKEN_RE.findall(rhs)
        pos = 0

        def peek():
            return toks[pos] if pos < len(toks) else None

        def parse_alts() -> list[tuple[str, ...]]:
            nonlocal pos
            alts = [parse_seq()]
            while peek() == "|":
                pos += 1
                alts.append(parse_seq())
            return alts

        def parse_seq() -> tuple[str, ...]:
            nonlocal pos
            seq: list[str] = []
            while peek() not in (None, "|", ")"):
                tok = toks[pos]
                pos += 1
                if tok == "(":
                    sym = helper(owner, parse_alts())
                    if peek() != ")":
                        raise ValueError(f"{owner}: unbalanced group in {rhs!r}")
                    pos += 1
                elif tok in ("*", "+", "?"):
                    raise ValueError(f"{owner}: dangling {tok!r} in {rhs!r}")
                else:
                    sym = tok
                while peek() in ("*", "+", "?"):
                    op = toks[pos]
                    pos += 1
                    if op == "?":
                        sym = helper(owner, [(), (sym,)])
                    else:
                        name = f"{owner}~{fresh[owner] + 1}"
                        sym = helper(owner, [() if op == "*" else (sym,), (name, sym)])
                seq.append(sym)
            return tuple(seq)

        alts = parse_alts()
        if pos != len(toks):
            raise ValueError(f"{owner}: trailing tokens in {rhs!r}")
        rules[owner] = alts
    return rules


# =============================================================================
# EARLEY CORE
# =============================================================================


class Earley:
    """Earley recognizer with FIRST-filtered prediction and a capped parse count.

    Symbols are nonterminals (keys of `rules`), zero-width tests (NEWLINE,
    NO_NEWLINE), the wildcard NON_NEWLINE_TOKEN, or terminal names matched by
    membership in a token's terminal set.
    """

    def __init__(self, rules: dict[str, list[tuple[str, ...]]], start: str):
        self.start = start
        self.rules: list[tuple[str, tuple[str, ...]]] = [("<start>", (start,))]
        for lhs, alts in rules.items():
            self.rules.extend((lhs, alt) for alt in alts)
        self.nonterminals = {lhs for lhs, _ in self.rules}
        self.by_lhs: dict[str, list[int]] = defaultdict(list)
        self.dotted: list[tuple[int, int]] = []  # dotted id -> (rule, dot)
        self.first_dot: list[int] = []
        for r, (lhs, rhs) in enumerate(self.rules):
            self.by_lhs[lhs].append(r)
            self.first_dot.append(len(self.dotted))
            self.dotted.extend((r, k) for k in range(len(rhs) + 1))
        self.next_sym = [self.rules[r][1][k] if k < len(self.rules[r][1]) else None for r, k in self.dotted]
        self.lhs_of = [self.rules[r][0] for r, _ in self.dotted]
        self._first_sets()

    def _first_sets(self) -> None:
        nullable: set[str] = set(ZERO_WIDTH)
        first: dict[str, set[str]] = defaultdict(set)
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.rules:
                before = (lhs in nullable, len(first[lhs]))
                all_null = True
                for sym in rhs:
                    if sym in self.nonterminals:
                        first[lhs] |= first[sym]
                    elif sym not in ZERO_WIDTH:
                        first[lhs].add(sym)
                    if sym not in nullable:
                        all_null = False
                        break
                if all_null:
                    nullable.add(lhs)
                if (lhs in nullable, len(first[lhs])) != before:
                    changed = True
        self.rule_first: list[frozenset[str]] = []
        self.rule_nullable: list[bool] = []
        for _, rhs in self.rules:
            acc: set[str] = set()
            null = True
            for sym in rhs:
                acc |= first[sym] if sym in self.nonterminals else ({sym} - ZERO_WIDTH)
                if sym not in nullable:
                    null = False
                    break
            self.rule_first.append(frozenset(acc))
            self.rule_nullable.append(null)

    # -- token tests ---------------------------------------------------------

    @staticmethod
    def _zero_width(sym: str, i: int, nl: list[bool], n: int) -> bool:
        if sym == "NEWLINE":
            return i == n or nl[i]
        return i < n and not nl[i]  # NO_NEWLINE

    @staticmethod
    def _scan(sym: str, i: int, terms: list[frozenset[str]], nl: list[bool]) -> bool:
        return sym in terms[i] or (sym == WILDCARD and not nl[i])

    def recognize(self, terms: list[frozenset[str]], nl: list[bool]) -> "Chart":
        """`terms[i]` = terminal names token i matches; `nl[i]` = line break before it."""
        n = len(terms)
        sets: list[set[tuple[int, int]]] = [set() for _ in range(n + 1)]
        waits: list[dict[str, list[tuple[int, int]]]] = [defaultdict(list) for _ in range(n + 1)]
        completions: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]
        sets[0].add((0, 0))
        reached = 0
        for i in range(n + 1):
            agenda = list(sets[i])
            if not agenda:
                break
            reached = i
            here, wait = sets[i], waits[i]
            empty_done: set[str] = set()
            predicted: set[str] = set()
            tok = terms[i] if i < n else frozenset()
            wild = i < n and not nl[i]

            def add(item: tuple[int, int]) -> None:
                if item not in here:
                    here.add(item)
                    agenda.append(item)

            while agenda:
                d, o = agenda.pop()
                sym = self.next_sym[d]
                if sym is None:
                    lhs = self.lhs_of[d]
                    completions[i].append((self.dotted[d][0], o))
                    if o == i:
                        empty_done.add(lhs)
                    for d2, o2 in waits[o].get(lhs, ()):
                        add((d2 + 1, o2))
                elif sym in self.nonterminals:
                    wait[sym].append((d, o))
                    if sym in empty_done:
                        add((d + 1, o))
                    if sym not in predicted:
                        predicted.add(sym)
                        for r in self.by_lhs[sym]:
                            if self.rule_nullable[r] or (i < n and (wild and WILDCARD in self.rule_first[r] or not tok.isdisjoint(self.rule_first[r]))):
                                add((self.first_dot[r], i))
                elif sym in ZERO_WIDTH:
                    if self._zero_width(sym, i, nl, n):
                        add((d + 1, o))
                elif i < n and self._scan(sym, i, terms, nl):
                    sets[i + 1].add((d + 1, o))
        return Chart(self, terms, nl, completions, reached, (1, 0) in sets[n])

    # -- parse counting ------------------------------------------------------

    def count(self, chart: "Chart", cap: int = 2) -> tuple[int, tuple[str, int, int] | None]:
        """Number of derivations (capped) and the narrowest ambiguous node."""
        n = len(chart.terms)
        spans: dict[tuple[str, int], set[int]] = defaultdict(set)
        rules_at: dict[tuple[str, int, int], set[int]] = defaultdict(set)
        for e, comps in enumerate(chart.completions):
            for r, s in comps:
                spans[(self.rules[r][0], s)].add(e)
                rules_at[(self.rules[r][0], s, e)].add(r)
        memo_nt: dict[tuple[str, int, int], int] = {}
        memo_seq: dict[tuple[int, int, int, int], int] = {}
        worst: list[tuple[int, str, int, int]] = []

        def nt(a: str, s: int, e: int) -> int:
            key = (a, s, e)
            if key in memo_nt:
                return memo_nt[key]
            memo_nt[key] = 0  # cycle guard: a cyclic derivation counts once
            total = 0
            for r in sorted(rules_at.get(key, ())):
                total += seq(r, 0, s, e)
                if total >= cap:
                    break
            total = min(total, cap)
            memo_nt[key] = total
            if total >= 2 and not a.startswith("<"):
                worst.append((e - s, a, s, e))
            return total

        def seq(r: int, k: int, s: int, e: int) -> int:
            key = (r, k, s, e)
            if key in memo_seq:
                return memo_seq[key]
            rhs = self.rules[r][1]
            if k == len(rhs):
                result = 1 if s == e else 0
            else:
                sym = rhs[k]
                result = 0
                if sym in self.nonterminals:
                    for m in sorted(spans.get((sym, s), ())):
                        if m > e:
                            continue
                        rest = seq(r, k + 1, m, e)
                        if rest:
                            result += nt(sym, s, m) * rest
                        if result >= cap:
                            break
                elif sym in ZERO_WIDTH:
                    result = seq(r, k + 1, s, e) if self._zero_width(sym, s, chart.nl, n) else 0
                elif s < e and self._scan(sym, s, chart.terms, chart.nl):
                    result = seq(r, k + 1, s + 1, e)
            result = min(result, cap)
            memo_seq[key] = result
            return result

        box: list[int] = []
        thread = threading.Thread(target=lambda: box.append(nt("<start>", 0, n)))
        thread.start()
        thread.join()
        total = box[0] if box else 0
        if not worst:
            return total, None
        _, name, s, e = min(worst)
        return total, (name.split("~")[0], s, e)


class Chart:
    def __init__(self, parser, terms, nl, completions, reached, accepted):
        self.parser, self.terms, self.nl = parser, terms, nl
        self.completions, self.reached, self.accepted = completions, reached, accepted


threading.stack_size(512 * 1024 * 1024)
sys.setrecursionlimit(1_000_000)


# =============================================================================
# GRAMMAR + TOKENS
# =============================================================================

KIND_LITERALS = {
    "LParen": "(", "RParen": ")", "LBrace": "{", "RBrace": "}", "LBracket": "[", "RBracket": "]",
    "Comma": ",", "Colon": ":", "Semicolon": ";", "Dot": ".", "Arrow": "→", "ExitArrow": "⇥",
    "UpTack": "⊥", "Cup": "∪", "Cap": "∩", "At": "@", "Plus": "+", "Minus": "-", "Star": "*",
    "Slash": "/", "Percent": "%", "BitwiseAnd": "∧", "BitwiseOr": "∨", "BitwiseXor": "⊻",
    "BitwiseNot": "∼", "LogicalNot": "¬", "BitwiseShl": "⇐", "BitwiseShr": "⇒", "Transfer": "⇇", "Bang": "!",
    "Question": "?", "MiddleDot": "·", "Cross": "×", "CircledTimes": "⊗", "CircledDot": "⊙",
    "CircledDivide": "⊘", "Maximum": "⊔", "Minimum": "⊓", "Transpose": "⊺", "Imaginary": "ⅈ", "Nabla": "∇",
    "Eq": "=", "Assign": "←", "AwaitAssign": "↢", "ConversioAssign": "↤", "EqEq": "≡",
    "BangEq": "≢", "Satisfies": "⊨", "NotSatisfies": "⊭", "ApproxEq": "≅", "ApproxNotEq": "≇", "FuzzyEq": "≈", "FuzzyNotEq": "≉", "Lt": "≺", "Gt": "≻",
    "LtAscii": "<", "GtAscii": ">", "LtEq": "≤", "GtEq": "≥", "PostInc": "↑", "PostDec": "↓",
    "QuestionBracket": "?[", "QuestionParen": "?(",
    "BangBracket": "![", "BangParen": "!(", "DotDot": "‥", "Ellipsis": "…", "Therefore": "∴",
    "Coalesce": "⁇",
    "Conversio": "↦", "Verte": "∷",
}
WIDTH = r"(?:[iu](?:8|16|32|64)|d64|f16|bf16|f32|f64)"
WIDTH_CLASSES = (
    ("WIDTH_MARKER", re.compile(WIDTH)),
    ("LISTA_WIDTH_SUGAR", re.compile("l(?:" + WIDTH + r"|b(?:8|16|32|64))")),
    ("TENSOR_WIDTH_SUGAR", re.compile("t" + WIDTH)),
    ("SPARSA_WIDTH_SUGAR", re.compile("s" + WIDTH)),
    ("VECTOR_WIDTH_SUGAR", re.compile("v" + WIDTH)),
    ("MATRIX_WIDTH_SUGAR", re.compile("m" + WIDTH)),
)
JSON_WORDS = frozenset({"true", "false", "null"})
TRIVIA = ("Newline", "LineComment", "Eof")


# A BigInteger (an integer literal beyond u64) is legal only where an expression
# literal or a `casu` constant pattern stands (source.fg NUMBER note). The real
# parser rejects it in an enum member (`enum_value_out_of_range` family) and in a
# JSON literal (`json_integer_overflow`), where `source.fg` still says NUMBER; the
# lexicon is capture-pending, so the harness spells that rule: those two positions
# read SMALL_NUMBER, a NUMBER token that is not a BigInteger (`mark_small_numbers`).
BIG_INTEGER_FREE = ("enum_member", "json_number")


def restrict_big_integer(productions: dict[str, str]) -> dict[str, str]:
    return {
        name: re.sub(r"\bNUMBER\b", "SMALL_NUMBER", rhs) if name in BIG_INTEGER_FREE else rhs
        for name, rhs in productions.items()
    }


def mark_small_numbers(terms: list[frozenset[str]], lexed: dict) -> list[frozenset[str]]:
    """Add SMALL_NUMBER to every NUMBER token whose lexer kind is not BigInteger."""
    kinds = [tok["kind"].split("(")[0].split(" ")[0] for tok in lexed["tokens"]]
    significant = [kind for kind in kinds if kind not in TRIVIA]
    assert len(significant) == len(terms), "token_stream and mark_small_numbers disagree on trivia"
    return [
        term | {"SMALL_NUMBER"} if "NUMBER" in term and kind != "BigInteger" else term
        for term, kind in zip(terms, significant)
    ]


def load_grammar(source: Path | None = None) -> tuple[Earley, set[str]]:
    source = source or RADIX / "grammar" / "sources" / "source.fg"
    pipeline = load_pipeline()
    grammar = pipeline.parse_source(source.read_text(encoding="utf-8"), path=str(source))
    productions = restrict_big_integer({p.name: p.rhs for p in grammar.productions if p.region == "rewrite"})
    rules = ebnf_to_bnf(productions)
    literals = {sym for alts in rules.values() for alt in alts for sym in alt if sym.startswith("'")}
    return Earley(rules, grammar.start or "fab_file"), literals


def token_stream(lexed: dict, raw: bytes, literals: set[str]) -> tuple[list[frozenset[str]], list[bool], list[tuple[int, int]]]:
    """Lex JSON -> (terminal sets, newline-before flags, absolute byte spans)."""
    base = lexed.get("body_byte_offset", 0)
    terms: list[frozenset[str]] = []
    nl: list[bool] = []
    spans: list[tuple[int, int]] = []
    pending_nl = True
    all_tokens = lexed["tokens"]
    for index, tok in enumerate(all_tokens):
        kind = tok["kind"].split("(")[0].split(" ")[0]
        if kind in TRIVIA:
            pending_nl |= kind == "Newline"
            continue
        start, end = tok["span"]
        text = raw[base + start : base + end].decode("utf-8", "replace")
        out: set[str] = set()
        if kind == "Ident":
            word = tok.get("text", text)
            out |= {"IDENTIFIER", "ANNOTATION_NAME", "ANNOTATION_FIELD_NAME"}
            keyword = tok.get("keyword")
            if keyword:
                out.add(f"'{keyword}'")
            if (not keyword and f"'{word}'" in literals) or word in JSON_WORDS:
                out.add(f"'{word}'")
            out |= {name for name, pattern in WIDTH_CLASSES if pattern.fullmatch(word)}
            # The regex type word is not a lexer token: the lexer opens a raw
            # body only after it, so a word directly followed by a RegexString
            # token is the file locale's regex type word (source.fg REGEX_TYPE_WORD).
            following = next(
                (t["kind"] for t in all_tokens[index + 1 :] if t["kind"].split("(")[0].split(" ")[0] not in TRIVIA),
                "",
            )
            if following.startswith("RegexString"):
                out.add("REGEX_TYPE_WORD")
        elif kind == "Underscore":
            out |= {"'_'", "IDENTIFIER"}
        elif kind == "Integer":
            out |= {"NUMBER", "NATURAL"}
        elif kind == "BigInteger":
            out.add("NUMBER")  # an integer literal beyond u64: an expression literal, never a NATURAL (source.fg NUMBER/NATURAL notes)
        elif kind in ("Float", "FloatText"):
            out.add("NUMBER")
            if text == "∞":
                out.add("'∞'")
        elif kind == "String":
            out.add("STRING")
        elif kind == "AsciiString":
            out.add("ASCII_STRING")
        elif kind == "BacktickString":
            out.add("BACKTICK_STRING")
        elif kind == "OctetiString":
            out.add("OCTETI_STRING")
        elif kind == "RegexString":
            out.add("REGEX_BODY")
        elif f"'{text}'" in literals:
            out.add(f"'{text}'")  # the source glyph itself; aliases would fake ambiguity
        else:
            out.add(f"'{KIND_LITERALS.get(kind, text)}'")
        terms.append(frozenset(out))
        nl.append(pending_nl)
        spans.append((base + start, base + end))
        pending_nl = False
    return terms, nl, spans


# =============================================================================
# RUST SIDE
# =============================================================================


class Faber:
    def __init__(self, binary: Path):
        self.binary = binary

    def _run(self, command: str, source: bytes) -> dict | None:
        proc = subprocess.run([str(self.binary), "debug", command, "-"], input=source, capture_output=True, timeout=60)
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return None

    def lex(self, source: bytes) -> dict | None:
        return self._run("lex", source)

    def parse(self, source: bytes) -> tuple[bool, int | None]:
        """Parser verdict plus the absolute byte offset of its first error."""
        payload = self._run("parse", source)
        if payload is None:
            return False, None
        errors = payload.get("errors") or []
        offset = errors[0]["span"][0] + payload.get("body_byte_offset", 0) if errors else None
        return bool(payload.get("success")), offset


# =============================================================================
# INPUTS
# =============================================================================

CORPUS_ROOTS = ("corpus", "native/norma/exempla")
SKIP_DIRS = {"target", "node_modules", ".git"}
FM_LOCALE_RE = re.compile(rb"^locale\s*=", re.M)


def manifest_locale(path: Path) -> str:
    for directory in path.parents:
        manifest = directory / "faber.toml"
        if manifest.is_file():
            try:
                data = tomllib.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                return "en"
            section = data.get("locale", data.get("reader"))  # `[reader]` is the legacy alias
            return str(section.get("locale") or "en") if isinstance(section, dict) else "en"
        if directory == RADIX:
            break
    return "en"


def with_reader_locale(path: Path, raw: bytes) -> bytes:
    """Package files take their manifest locale; inject it as frontmatter so the
    single-file lex/parse inspection sees the same reader surface as the build."""
    if raw.startswith(b"+++"):
        end = raw.find(b"\n+++", 3)
        if end > 0 and FM_LOCALE_RE.search(raw[3:end]):
            return raw
        if end > 0:
            locale = manifest_locale(path).encode()
            first_line_end = raw.find(b"\n")  # the bare `+++` or the `+++ toml` marker line
            return raw[:first_line_end] + b"\nlocale = \"" + locale + b"\"" + raw[first_line_end:]
    locale = manifest_locale(path).encode()
    return b"+++\nlocale = \"" + locale + b"\"\n+++\n" + raw


def corpus_inputs(roots: tuple[str, ...] = CORPUS_ROOTS) -> list[tuple[str, bytes, int]]:
    """(repo-relative name, source with reader locale, injected line count)."""
    inputs: list[tuple[str, bytes, int]] = []
    for root in roots:
        base = RADIX / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.fab")):
            if SKIP_DIRS.intersection(path.relative_to(RADIX).parts):
                continue
            original = path.read_bytes()
            raw = with_reader_locale(path, original)
            inputs.append((path.relative_to(RADIX).as_posix(), raw, raw.count(b"\n") - original.count(b"\n")))
    return inputs


GEN_RENDER = {
    "IDENTIFIER": ("alpha", "beta", "gamma", "Delta"),
    "ANNOTATION_NAME": ("alpha",),
    "ANNOTATION_FIELD_NAME": ("alpha",),
    "NON_NEWLINE_TOKEN": ("alpha",),
    "NUMBER": ("1", "2.5"),
    "SMALL_NUMBER": ("1", "2.5"),
    "NATURAL": ("3",),
    "STRING": ('"s"',),
    "ASCII_STRING": ("'a'",),
    "BACKTICK_STRING": ("`t`",),
    "OCTETI_STRING": ("|00ff|",),
    "WIDTH_MARKER": ("i32",),
    "LISTA_WIDTH_SUGAR": ("li32",),
    "TENSOR_WIDTH_SUGAR": ("tf32",),
    "SPARSA_WIDTH_SUGAR": ("sf32",),
    "VECTOR_WIDTH_SUGAR": ("vf32",),
    "MATRIX_WIDTH_SUGAR": ("mf32",),
    "NEWLINE": ("\n",),
    "NO_NEWLINE": ("",),
}
UNGENERABLE = {"FRONTMATTER_DELIMITER", "TOML_LINES"}


class Generator:
    """Random derivations from the BNF with a depth budget; statements end lines."""

    def __init__(self, parser: Earley, max_depth: int = 9, max_tokens: int = 160):
        self.p, self.max_depth, self.max_tokens = parser, max_depth, max_tokens
        inf = float("inf")
        cost = {nt: inf for nt in parser.nonterminals}
        changed = True
        while changed:
            changed = False
            for lhs, rhs in parser.rules:
                c = 1 + sum(self._sym_cost(sym, cost) for sym in rhs)
                if c < cost[lhs]:
                    cost[lhs], changed = c, True
        self.cost = cost

    def _sym_cost(self, sym: str, cost: dict) -> float:
        if sym in self.p.nonterminals:
            return cost[sym]
        return float("inf") if sym in UNGENERABLE else 1

    def program(self, rng: random.Random) -> str:
        out: list[str] = []
        self._expand(self.p.start, 0, rng, out)
        return " ".join(out).replace(" \n ", "\n").strip() + "\n"

    def _expand(self, sym: str, depth: int, rng: random.Random, out: list[str]) -> None:
        if sym not in self.p.nonterminals:
            if sym.startswith("'"):
                out.append(sym[1:-1])
            else:
                out.append(rng.choice(GEN_RENDER[sym]))
            return
        alts = [r for r in self.p.by_lhs[sym] if self._sym_cost_rule(r) < float("inf")]
        if depth >= self.max_depth or len(out) >= self.max_tokens:
            best = min(self._sym_cost_rule(r) for r in alts)
            alts = [r for r in alts if self._sym_cost_rule(r) == best]
        rule = rng.choice(alts)
        for child in self.p.rules[rule][1]:
            self._expand(child, depth + 1, rng, out)
        if sym == "statement":
            out.append("\n")

    def _sym_cost_rule(self, r: int) -> float:
        return sum(self._sym_cost(s, self.cost) for s in self.p.rules[r][1])


FUZZ_OPS = ("delete", "duplicate", "swap", "insert")


def mutate(raw: bytes, spans: list[tuple[int, int]], rng: random.Random) -> tuple[str, bytes] | None:
    if len(spans) < 3:
        return None
    op = rng.choice(FUZZ_OPS)
    i = rng.randrange(len(spans) - 1)
    (s, e), (s2, e2) = spans[i], spans[i + 1]
    tok, nxt = raw[s:e], raw[s2:e2]
    if op == "delete":
        out = raw[:s] + raw[e:]
    elif op == "duplicate":
        out = raw[:e] + b" " + tok + raw[e:]
    elif op == "swap":
        out = raw[:s] + nxt + raw[e:s2] + tok + raw[e2:]
    else:
        j = rng.randrange(len(spans))
        out = raw[:s] + raw[spans[j][0] : spans[j][1]] + b" " + raw[s:]
    return f"{op}@{i}:{tok.decode('utf-8', 'replace')}", out


# =============================================================================
# EVALUATION
# =============================================================================

CLASS_PRIORITY = ("NUMBER", "STRING", "ASCII_STRING", "BACKTICK_STRING", "OCTETI_STRING", "IDENTIFIER")
_WORKER: dict = {}


def token_class(terms: frozenset[str]) -> str:
    literals = sorted(t for t in terms if t.startswith("'"))
    if literals:
        return literals[0]
    return next((c for c in CLASS_PRIORITY if c in terms), "?")


def shape_at(terms: list[frozenset[str]], index: int | None) -> str:
    """Stable context signature: the token before the failure and the one at it."""
    if index is None:
        return "?"
    at = token_class(terms[index]) if index < len(terms) else "<eof>"
    before = token_class(terms[index - 1]) if 0 < index <= len(terms) else "<bof>"
    return f"{before} ▸ {at}"


def token_index(spans: list[tuple[int, int]], offset: int | None) -> int | None:
    if offset is None:
        return None
    for i, (start, end) in enumerate(spans):
        if offset < end:
            return i
    return len(spans)


def line_of(raw: bytes, offset: int | None) -> int | None:
    return None if offset is None else raw[:offset].count(b"\n") + 1


def evaluate(raw: bytes, want_count: bool = True) -> dict:
    """Run both parsers on one source. Earley reject/accept, parser verdict, context."""
    parser, literals, faber = _WORKER["parser"], _WORKER["literals"], _WORKER["faber"]
    lexed = faber.lex(raw)
    if lexed is None or not lexed.get("success"):
        return {"lexed": False}
    terms, nl, spans = token_stream(lexed, raw, literals)
    terms = mark_small_numbers(terms, lexed)
    chart = parser.recognize(terms, nl)
    rust_ok, rust_offset = faber.parse(raw)
    result = {"lexed": True, "earley": chart.accepted, "parser": rust_ok, "tokens": len(terms), "spans": spans}
    result["ascii_compare"] = sum(1 for s, e in spans if raw[s:e] in (b"<", b">") and raw[s - 1 : s] == b" " and raw[e : e + 1] == b" ")
    if chart.accepted:
        if want_count:
            count, node = parser.count(chart)
            if count >= 2 and node:
                name, s, e = node
                result["ambiguity"] = name
                result["ambiguity_line"] = line_of(raw, spans[s][0]) if s < len(spans) else None
    else:
        fail = min(chart.reached, len(terms))
        result["earley_shape"] = shape_at(terms, fail)
        result["earley_line"] = line_of(raw, spans[fail][0] if fail < len(spans) else len(raw))
    if not rust_ok:
        index = token_index(spans, rust_offset)
        result["parser_shape"] = shape_at(terms, index)
        result["parser_line"] = line_of(raw, rust_offset)
    return result


def init_worker(binary: str) -> None:
    parser, literals = load_grammar()
    _WORKER.update(parser=parser, literals=literals, faber=Faber(Path(binary)))


def task_corpus(item: tuple[str, bytes, int]) -> dict:
    name, raw, shift = item
    result = evaluate(raw)
    result.pop("spans", None)
    for field in ("earley_line", "parser_line", "ambiguity_line"):
        if result.get(field):
            result[field] -= shift
    return {"family": "corpus", "name": name, **result}


def task_gen(item: tuple[int, int]) -> dict:
    seed, k = item
    text = _WORKER.setdefault("gen", Generator(_WORKER["parser"])).program(random.Random(f"{seed}:gen:{k}"))
    result = evaluate(text.encode(), want_count=False)
    result.pop("spans", None)
    return {"family": "gen", "name": f"gen#{k}", "text": text, **result}


def fuzz_rng(seed: int, name: str, draw: int) -> random.Random:
    """Per-file, per-draw stream: a function of (seed, repo-relative path, draw) only."""
    return random.Random(f"{seed}:fuzz:{name}:{draw}")


def task_fuzz(item: tuple[int, str, bytes, int]) -> list[dict]:
    """`draws` mutations of one agreeing corpus file; each draw's RNG is keyed on
    (seed, path, draw), so a file's samples depend on nothing outside the file."""
    seed, name, raw, draws = item
    base = evaluate(raw, want_count=False)
    if not base.get("lexed") or not (base["earley"] and base["parser"]):
        return [{"family": "fuzz", "name": name, "skipped": True}]
    rows = []
    for k in range(draws):
        mutated = mutate(raw, base["spans"], fuzz_rng(seed, name, k))
        if mutated is None:
            rows.append({"family": "fuzz", "name": name, "skipped": True})
            continue
        desc, out = mutated
        result = evaluate(out, want_count=False)
        result.pop("spans", None)
        rows.append({"family": "fuzz", "name": f"{name} {desc}", "op": desc.split("@")[0], **result})
    return rows


def disagreement(row: dict) -> tuple[str, str] | None:
    """(baseline key, direction) for a gated (corpus or gen) disagreeing row, else None."""
    if not row.get("lexed") or row.get("skipped") or row["earley"] == row["parser"]:
        return None
    family = row["family"]
    if family == "fuzz":
        return None  # informational: see `fuzz_families`
    if family == "gen" and not row["earley"]:
        return None  # generator rendering the grammar cannot re-read: tool noise, counted separately
    direction = "parser-rejects" if row["earley"] else "grammar-rejects"
    if family == "corpus":
        return f"corpus:{row['name']}", direction
    shape = row["parser_shape"] if direction == "parser-rejects" else row["earley_shape"]
    return f"gen:{direction}:{shape}", direction


def fuzz_families(rows: list[dict]) -> dict[tuple[str, str], list[str]]:
    """Informational fuzz disagreements: (direction, `before ▸ at` shape) -> mutation names."""
    families: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        if row["family"] != "fuzz" or not row.get("lexed") or row.get("skipped") or row["earley"] == row["parser"]:
            continue
        direction = "parser-rejects" if row["earley"] else "grammar-rejects"
        shape = row["parser_shape"] if row["earley"] else row["earley_shape"]
        families[(direction, shape)].append(row["name"])
    return families


def run_all(binary: Path, seed: int, gen_budget: int, fuzz_draws: int, jobs: int) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor

    corpus = corpus_inputs()
    fuzz_items = [(seed, name, raw, fuzz_draws) for name, raw, _ in corpus]
    with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker, initargs=(str(binary),)) as pool:
        rows = list(pool.map(task_corpus, corpus, chunksize=4))
        rows += list(pool.map(task_gen, [(seed, k) for k in range(gen_budget)], chunksize=8))
        for batch in pool.map(task_fuzz, fuzz_items, chunksize=4):
            rows += batch
    return rows


# =============================================================================
# BASELINE + REPORT
# =============================================================================


def read_baseline(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    entries = {}
    for entry in data.get("disagreement", []):
        if entry.get("class") not in CLASSES:
            raise ValueError(f"baseline {entry.get('key')}: class must be one of {CLASSES}")
        entries[entry["key"]] = entry
    return entries


def toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


# Named expected disagreements that no corpus/gen row carries (so no keyed entry can
# hold them); pinned by grammar-earley-test.py. Kept in the header so `--update-baseline`
# preserves them.
BASELINE_HEADER_EXPECTED = (
    "#",
    "# Expected over-acceptance `ear-enum`: Earley accepts `ordo E { a = <BigInteger> }`",
    "# (also float / out-of-range enum values) that the Rust parser rejects. `enum_member`",
    "# itself bars the BigInteger; the program is accepted by reading `ordo` as an IDENTIFIER",
    "# statement followed by the genus literal `E { a = <big> }` (the grammar has no",
    "# reserved-word or statement-separator rule). grammar-wrong: not expressible in the",
    "# grammar without a reserved-word rule in source.fg; pinned by",
    "# grammar-earley-test.py (EnumBigValueExpectedOverAcceptanceTest). Fuzz-only family,",
    "# so there is no keyed entry.",
)


def write_baseline(path: Path, found: dict[str, dict], old: dict[str, dict]) -> None:
    lines = [
        "# Stage 5 \"grammar\" baseline: known Earley-vs-parser disagreements (D8.8).",
        "# Generated by `scripta/grammar-earley.py --update-baseline`; edit only `class`",
        "# (grammar-wrong | parser-wrong) and `note`, which updates preserve; a new entry is",
        "# written `unclassified` and fails the stage until classified.",
        "# direction: parser-rejects = grammar accepts, Rust parser rejects;",
        "#            grammar-rejects = Rust parser accepts, grammar (Earley) rejects.",
        "# Keys: corpus:<file>; gen:<direction>:<token before ▸ token at the failure>.",
        "# Fuzz disagreements are informational and never baselined (see grammar-earley.py).",
        *BASELINE_HEADER_EXPECTED,
        "",
    ]
    for key in sorted(found):
        row = found[key]
        prior = old.get(key, {})
        lines += [
            "[[disagreement]]",
            f"key = {toml_str(key)}",
            f"direction = {toml_str(row['direction'])}",
            f"class = {toml_str(prior.get('class', 'unclassified'))}",
            f"note = {toml_str(prior.get('note', row['note']))}",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def auto_note(row: dict) -> str:
    line = row.get("parser_line") if row["earley"] else row.get("earley_line")
    side, shape = ("parser", row.get("parser_shape")) if row["earley"] else ("grammar", row.get("earley_shape"))
    note = f"{side} fails at line {line}: {shape}"
    lines = row.get("text", "").splitlines()
    if line and 0 < line <= len(lines):
        note += f" in `{lines[line - 1].strip()[:90]}`"
    return note


def summarize(rows: list[dict], baseline: dict[str, dict]) -> tuple[dict[str, dict], list[str]]:
    found: dict[str, dict] = {}
    for row in rows:
        hit = disagreement(row)
        if hit is None:
            continue
        key, direction = hit
        entry = found.setdefault(key, {"direction": direction, "note": auto_note(row), "examples": []})
        entry["examples"].append(row["name"])
    new = sorted(key for key in found if key not in baseline)
    return found, new


def unclassified_keys(found: dict[str, dict], baseline: dict[str, dict]) -> list[str]:
    """Live disagreements whose baseline entry was never classified."""
    return sorted(key for key in found if baseline.get(key, {}).get("class") == "unclassified")


def default_budget_run(soak: bool, seed: int, gen: int) -> bool:
    """True when this run sampled the default generated-program set.

    A `gen:` key names the token context of a disagreement, which a different
    seed or budget may simply not sample, so gen staleness is only decidable
    after a default-seed/default-budget run (never under `--soak`).
    """
    return not soak and seed == DEFAULT_SEED and gen == DEFAULT_GEN


def stale_baseline_keys(baseline: dict[str, dict], found: dict[str, dict], default_budget: bool) -> list[str]:
    """Baseline entries that no longer reproduce: the entries to delete.

    corpus: stale when its file is gone or recognizer and parser now agree
    (either way the run produced no disagreement row for the key). gen: stale
    only after a default seed+budget run, since the sampled set depends on both.
    """
    if not default_budget:
        return sorted(key for key in baseline if key.startswith("corpus:") and key not in found)
    return sorted(key for key in baseline if key not in found)


def gate_verdict(new: list[str], unclassified: list[str], stale: list[str]) -> tuple[int, str]:
    """(exit code, closing line) for the stage gate. Pure; pinned by GateTest."""
    if new or unclassified:
        return 1, "=== stage 5 · grammar: FAIL — new or unclassified Earley/parser disagreement(s) ==="
    if stale:
        return 1, f"=== stage 5 · grammar: FAIL — {len(stale)} baseline entries no longer reproduce (delete them; listed above) ==="
    return 0, "=== stage 5 · grammar: ok — no disagreement outside the baseline ==="


def report_fuzz(rows: list[dict]) -> None:
    """Informational fuzz summary: never gated, never baselined."""
    families = fuzz_families(rows)
    by_direction = {d: [(shape, names) for (dd, shape), names in families.items() if dd == d] for d in ("parser-rejects", "grammar-rejects")}
    print("fuzz (informational, not gated): "
          + ", ".join(f"{d} {sum(len(n) for _, n in fams)} samples in {len(fams)} families" for d, fams in by_direction.items()))
    if by_direction["grammar-rejects"]:
        print("  grammar-rejects (parser accepts mutated text the grammar rejects):")
        for shape, names in sorted(by_direction["grammar-rejects"]):
            print(f"    {len(names):3}  {shape}  e.g. {names[0]}")


def report(rows: list[dict], found: dict[str, dict], new: list[str], baseline: dict[str, dict], stale: list[str], elapsed: float) -> None:
    fam = Counter(r["family"] for r in rows if not r.get("skipped"))
    print(f"inputs: corpus {fam['corpus']}, gen {fam['gen']}, fuzz {fam['fuzz']} ({elapsed:.1f}s)")
    agree = Counter((r["family"], r["earley"] == r["parser"]) for r in rows if r.get("lexed") and not r.get("skipped"))
    for family in ("corpus", "gen", "fuzz"):
        print(f"  {family:6} agree {agree[(family, True)]:5}  disagree {agree[(family, False)]:5}")
    unlexed = sum(1 for r in rows if not r.get("lexed") and not r.get("skipped"))
    gen_invalid = sum(1 for r in rows if r["family"] == "gen" and r.get("lexed") and not r["earley"])
    print(f"  not lexable: {unlexed}; generated programs the grammar cannot re-read: {gen_invalid}")
    by_dir = Counter((key.split(":")[0], found[key]["direction"]) for key in found)
    print("disagreement keys by family/direction: " + ", ".join(f"{f}/{d} {n}" for (f, d), n in sorted(by_dir.items())))
    by_class = Counter(baseline[key]["class"] for key in found if key in baseline)
    print("baselined by class: " + (", ".join(f"{c} {n}" for c, n in sorted(by_class.items())) or "none"))
    shapes = Counter()
    for key, entry in found.items():
        if key.startswith("corpus:"):
            shapes[entry["note"].split(": ", 1)[-1] + f" [{entry['direction']}]"] += 1
    if shapes:
        print("top corpus failure shapes:")
        for shape, n in shapes.most_common(8):
            print(f"  {n:4}  {shape}")
    report_fuzz(rows)
    amb = Counter(r["ambiguity"] for r in rows if r.get("ambiguity"))
    accepted = sum(1 for r in rows if r["family"] == "corpus" and r.get("earley"))
    print(f"ambiguity (informational): {sum(amb.values())} of {accepted} Earley-accepted corpus inputs have ≥2 parses; narrowest node:")
    for name, n in amb.most_common(8):
        print(f"  {n:4}  {name}")
    if stale:
        print(f"STALE baseline entries the run no longer reproduces (delete them, or prune with --update-baseline): {len(stale)}")
        for key in stale:
            print(f"  - {key}")
    if new:
        print(f"NEW disagreements not in baseline: {len(new)}")
        for key in new[:40]:
            entry = found[key]
            print(f"  + {key}  [{entry['direction']}] {entry['note']}  e.g. {entry['examples'][0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--faber", type=Path, default=RADIX / "target" / "debug" / "faber-bare")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--gen", type=int, default=DEFAULT_GEN, help="generated-program budget")
    parser.add_argument("--fuzz", type=int, default=1, help="informational mutations drawn per corpus file")
    parser.add_argument("--soak", action="store_true", help="random seed, 10x gen budget and fuzz draws (on demand)")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--json", type=Path, help="write per-input rows here")
    args = parser.parse_args(argv)
    if not args.faber.is_file():
        print(f"grammar-earley: missing {args.faber}; run `cargo build -p faber`", file=sys.stderr)
        return 2
    if args.soak:
        args.seed = random.SystemRandom().randrange(1 << 30)
        args.gen, args.fuzz = args.gen * 10, args.fuzz * 10
        print(f"soak seed {args.seed} (rerun with --seed {args.seed} --gen {args.gen} --fuzz {args.fuzz})")
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 2)
    started = time.time()
    rows = run_all(args.faber, args.seed, args.gen, args.fuzz, jobs)
    baseline = read_baseline(args.baseline)
    found, new = summarize(rows, baseline)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    stale = stale_baseline_keys(baseline, found, default_budget_run(args.soak, args.seed, args.gen))
    report(rows, found, new, baseline, stale, time.time() - started)
    if args.update_baseline:
        write_baseline(args.baseline, found, baseline)
        print(f"baseline written: {args.baseline} ({len(found)} entries)")
        return 0
    unclassified = unclassified_keys(found, baseline)
    if unclassified:
        print(f"UNCLASSIFIED baseline entries (set class to grammar-wrong or parser-wrong): {len(unclassified)}")
        for key in unclassified[:40]:
            print(f"  ? {key}")
    code, line = gate_verdict(new, unclassified, stale)
    print(line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
