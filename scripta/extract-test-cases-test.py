#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fixture tests for scripta/extract-test-cases.

Covers the tokenizer's char literals (an escaped quote `'\''` lexes as one
token), the Rust format-template learning behind the mir-run wrappers, and
end-to-end extraction for the three recognized idioms: the original runner
family, the radix-semantic accept/reject family (crate level and the file-local
English wrappers), and the radix-module mir-run family
(`ok`/`main_body`/`run_lines`)."""

import importlib.machinery
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
EXTRACT = SCRIPTA / "extract-test-cases"


def load_extractor():
    loader = importlib.machinery.SourceFileLoader("extract_test_cases", str(EXTRACT))
    spec = importlib.util.spec_from_loader("extract_test_cases", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# A Rust file whose helper matches on '\'' — the literal that used to crash
# tokenize() with an AttributeError — around one extractable test.
FIXTURE = r'''fn closing_of(c: char) -> char {
    match c {
        '\'' => '"',
        _ => c,
    }
}

#[test]
fn prints_greeting() {
    let host = run_ok("scribe \"salve\"");
    assert_stdout(&host, &["salve"]);
}
'''


# radix-semantic, crate level: the test_support helpers used directly, with no
# file-local wrapper of the same name.
SEMANTIC_FIXTURE = r'''use crate::test_support::{analyze_ok, assert_accepts, assert_rejects_with_issue};

const IMMUTABLE: &str = "immutable_second_assignment";

#[test]
fn crate_level_acceptance_is_a_check_only_case() {
    assert_accepts(r"incipit {
    sit numerus x ← 1
    nota x
}");
}

#[test]
fn crate_level_latin_acceptance_is_a_check_only_case() {
    assert_accepts_la(r"incipit {
    sit numerus x ← 2
}");
}

#[test]
fn rejection_carries_the_issue_into_the_pin() {
    assert_rejects_with_issue(
        "incipit {\n    sit numerus x ← 1\n    x ← x\n}",
        "immutable_second_assignment",
    );
}

#[test]
fn rejection_resolves_a_const_issue() {
    assert_rejects_with_issue("incipit {\n}", IMMUTABLE);
}

#[test]
fn the_alias_rejection_form_is_recognized() {
    assert_analysis_rejects_with_issue("incipit {\n}", "const_shared_into_var");
}

#[test]
fn path_qualified_acceptance_is_recognized() {
    crate::test_support::assert_accepts(
        "incipit {\n    sit numerus x ← 4\n}",
    );
}

#[test]
fn parse_issue_helper_is_a_rejection() {
    assert_parse_error_issue_la("incipit {\n}", "immutable_second_assignment");
}

#[test]
fn parse_matches_with_an_issue_expectation() {
    assert_parse_error_matches(
        "incipit {\n}",
        ParseExpectation::Arg { name: "issue", value: "const_shared_into_var" },
    );
}

#[test]
fn parse_matches_with_a_kind_stays_in_rust() {
    assert_parse_error_matches("incipit {\n}", ParseExpectation::Kind(ParseErrorKind::Unexpected));
}

#[test]
fn analyze_ok_alone_is_an_acceptance() {
    analyze_ok("incipit {\n    sit numerus x ← 3\n}");
}

#[test]
fn two_asserts_in_one_fn_are_not_one_case() {
    assert_accepts("incipit {\n}");
    assert_accepts("incipit {\n}");
}

#[test]
fn target_scoped_acceptance_stays_in_rust() {
    assert_accepts_for_target("incipit {\n}", Target::HirRust);
}

#[test]
fn warning_assertions_have_no_corpus_oracle() {
    assert_warns_with_issue("incipit {\n}", "unused_binding");
}

#[test]
fn whole_argument_list_assertions_stay_in_rust() {
    assert_rejects_with_args("incipit {\n}", &[DiagnosticArg::issue("x")]);
}

#[test]
fn a_built_source_is_not_extracted() {
    let source = format!("incipit {{\n    sit numerus x ← {}\n}}", 7);
    assert_accepts(&source);
}

#[test]
fn structural_follow_ups_stay_in_rust() {
    let fixture = analyze_ok("incipit {\n}");
    assert_eq!(entry_local_tys(&fixture).len(), 0);
}
'''


# radix-semantic, file-local wrappers: these pass files declare `analyze_en`
# and their own assert helpers around it.
SEMANTIC_LOCAL_FIXTURE = r'''use crate::test_support::{AnalyzedFixture, analyze_source_with_config, issue};

const IMMUTABLE: &str = "immutable_second_assignment";

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_accepts(source: &str) {
    let result = analyze_en(source);
    assert!(!result.diagnostics.iter().any(SemanticError::is_error));
}

fn assert_rejects(source: &str, expected: &str) {
    let result = analyze_en(source);
    assert!(result.diagnostics.iter().any(|d| d.is_error()
        && d.kind == SemanticErrorKind::ImmutableAssignment
        && issue(d) == Some(expected)));
}

#[test]
fn file_local_english_acceptance_sniffs_the_pack() {
    assert_accepts("main {\n    mut int x = 1\n}");
}

#[test]
fn file_local_kind_checked_rejection_stays_in_rust() {
    assert_rejects("main {\n    x = 2\n}", IMMUTABLE);
}
'''


# Learned file-local helpers: verdicts read from the helper bodies, not names.
LEARNED_FIXTURE = r'''use crate::test_support::{self, AnalyzedFixture, analyze_source_with_config};

const NEEDS: &str = "needs_handler";

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn accepts(source: &str) {
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_issue(source: &str, issue: &str) {
    let result = crate::test_support::analyze_source_la(&format!("incipit {{\n{source}\n}}"));
    assert!(!result.is_ok(), "expected failure");
    assert!(
        result.diagnostics.iter().any(|d| d.is_error() && d.issue() == Some(issue)),
        "expected {issue:?}"
    );
}

fn rejected(source: &str) {
    test_support::assert_rejects_with_issue_la(source, NEEDS);
}

fn holds(result: &crate::SemanticResult) {
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_kind(source: &str, issue: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.diagnostics.iter().any(|d| d.kind == SemanticErrorKind::Mismatch && d.issue() == Some(issue)));
}

fn pack(id: &str) -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(id)).unwrap()
}

fn english(source: &str) -> AnalyzedFixture {
    let session = crate::driver::Session::new(Config::new().with_locale_pack(pack("en")));
    crate::driver::analyze_source(&session, "t.fab", source, AnalyzeRequest::default())
}

fn reads(source: &str) {
    let result = english(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn assert_no_issue(source: &str, unexpected: &str) {
    let result = analyze_en(source);
    assert!(!result.diagnostics.iter().any(|d| issue(d) == Some(unexpected)), "unexpected");
}

#[test]
fn a_pack_named_by_literal_sets_the_locale() {
    reads("main {\n}");
}

#[test]
fn an_absence_assertion_is_never_a_rejection() {
    assert_no_issue("main {\n}", "unnecessary_var");
}

#[test]
fn learned_english_acceptance() {
    accepts("main {\n    print 1\n}");
}

#[test]
fn learned_rejection_wraps_and_carries_the_issue() {
    rejects_with_issue("sit numerus x ← 1\n    x ← 2", "immutable_second_assignment");
}

#[test]
fn learned_delegation_with_a_const_issue() {
    rejected("incipit {\n}");
}

#[test]
fn learned_result_parameter_takes_the_call_site_analyzer() {
    holds(&crate::test_support::analyze_source_la("incipit {\n}"));
}

#[test]
fn a_kind_checking_helper_is_not_learned() {
    rejects_kind("incipit {\n}", "type_mismatch");
}

#[test]
fn inline_acceptance_is_a_case() {
    let source = "main {\n    print 2\n}";
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn inline_rejection_takes_the_literal_issue() {
    let result = crate::test_support::analyze_source_la("incipit {\n}");
    assert!(!result.is_ok());
    assert!(result.diagnostics.iter().any(|d| d.issue() == Some("immutable_second_assignment")));
}

#[test]
fn inline_kind_check_stays_in_rust() {
    let result = crate::test_support::analyze_source_la("incipit {\n}");
    assert!(result.diagnostics.iter().any(|d| d.kind == SemanticErrorKind::Mismatch && d.issue() == Some("x")));
}

#[test]
fn a_looped_call_is_not_a_case() {
    for x in ["1", "2"] {
        accepts(x);
    }
}
'''


# radix-module mir-run: one file per wrapper variety, since a file defines each
# helper once. The wrappers mirror the real crate's shapes: a delegation chain
# with a const prelude (`ok`), a passthrough (`main_body`), and an English
# header around a template (`run_lines`, which also takes a name argument).
MIR_DELEGATION_FIXTURE = r'''use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

const CELL: &str = "genus Cell {\n    varia numerus c\n}\n";

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript).with_latin_locale())
}

fn items(items: &str, body: &str) -> Vec<String> {
    let source = format!("{CELL}{items}\nincipit {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    match run_source(&session(), "items.fab", &source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(other) => panic!("{body}: {other:?}"),
    }
}

fn run(body: &str) -> Vec<String> {
    items("", body)
}

fn ok(body: &str) -> Vec<String> {
    run(body)
}

#[test]
fn delegation_fills_literals_and_consts() {
    assert_eq!(ok("sit Cell p ← Cell {}\nnota p.c"), ["0"]);
}

#[test]
fn a_built_program_stays_in_rust() {
    let body = format!("nota {}", 7);
    assert_eq!(ok(&body), ["7"]);
}

#[test]
fn an_unwrap_of_a_result_ok_is_not_a_run() {
    let value: Result<i32, ()> = Ok(8);
    assert_eq!(value.ok(), Some(8));
}
'''

MIR_PASSTHROUGH_FIXTURE = r'''use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript).with_latin_locale())
}

fn main_body(source: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    match run_source(&session(), "plain.fab", source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(other) => panic!("{source}: {other:?}"),
    }
}

#[test]
fn passthrough_helper_let_bound() {
    let out = main_body("incipit {\n    sit numerus x ← 1\n    nota x\n}");
    assert_eq!(out, ["1"]);
}

#[test]
fn passthrough_helper_direct_in_assert() {
    assert_eq!(main_body("incipit {\n    sit numerus x ← 2\n    nota x\n}"), ["2"]);
}

#[test]
fn two_runs_in_one_fn_stay_in_rust() {
    assert_eq!(main_body("incipit {\n    nota 1\n}"), ["1"]);
    assert_eq!(main_body("incipit {\n    nota 2\n}"), ["2"]);
}
'''

MIR_ENGLISH_FIXTURE = r'''use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn run_lines(name: &str, source: &str) -> Vec<String> {
    let program = english(&format!("main {{\n{source}\n}}\n"));
    let mut host = BufferHost::default();
    match run_source(&session(), name, &program, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(RunSourceError::Stepper(errors)) => panic!("{source}: {errors:?}"),
        Err(other) => panic!("{source}: {other:?}"),
    }
}

#[test]
fn an_english_header_wrapper_tags_the_case_english() {
    let lines = run_lines("named.fab", "mut int x = 5\nprint x");
    assert_eq!(lines, vec!["5"]);
}
'''


class CharLiteralLexing(unittest.TestCase):
    def test_escape_kinds_each_lex_as_one_char_token(self):
        tokenize = load_extractor().tokenize
        for literal, text in (
            (r"'\''", r"\'"),
            (r"'\\'", r"\\"),
            (r"'\n'", r"\n"),
            (r"'\0'", r"\0"),
            (r"'\x27'", r"\x27"),
            (r"'\u{27}'", r"\u{27}"),
            ("'a'", "a"),
        ):
            with self.subTest(literal=literal):
                self.assertEqual(tokenize(literal), [("char", text)])

    def test_lifetime_still_lexes_as_a_lifetime(self):
        tokenize = load_extractor().tokenize
        self.assertEqual(
            tokenize("&'a str"), [("punct", "&"), ("lifetime", "'a"), ("ident", "str")]
        )

    def test_file_with_escaped_quote_char_extracts_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_rs = root / "quote_test.rs"
            test_rs.write_text(FIXTURE, encoding="utf-8")
            out = root / "cases"
            result = subprocess.run(
                [sys.executable, str(EXTRACT), str(test_rs), str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["cases"], 1)
            self.assertTrue((out / "prints-greeting" / "main.fab").exists())


class DeleteConvertedNeighbours(unittest.TestCase):
    """Two deleted tests separated by a blank line, the second followed
    directly by a comment on a surviving test: the comment survives intact."""

    def test_adjacent_cuts_do_not_eat_the_following_comment(self):
        m = load_extractor()
        src = (
            "#[test]\nfn a() {\n    x();\n}\n\n"
            "#[test]\nfn b() {\n    y();\n}\n"
            "// D1.11: keep me whole\n#[test]\nfn c() {\n    z();\n}\n"
        )
        spans = []
        tokens = m.tokenize(src, spans)
        ranges = [rng for _mod, name, _body, _ig, rng in m.find_tests(tokens, with_range=True) if name in ("a", "b")]
        out = m.delete_tests(src, spans, ranges)
        self.assertIn("// D1.11: keep me whole\n#[test]\nfn c()", out)
        self.assertNotIn("fn a()", out)
        self.assertNotIn("fn b()", out)


class FormatTemplates(unittest.TestCase):
    def test_named_holes_and_doubled_braces(self):
        parse_format = load_extractor().parse_format
        self.assertEqual(
            parse_format("incipit {{\n{body}\n}}\n"),
            [("lit", "incipit {\n"), ("hole", "body"), ("lit", "\n}\n")],
        )
        self.assertEqual(parse_format("{body}"), [("hole", "body")])
        self.assertEqual(parse_format("plain"), [("lit", "plain")])

    def test_positional_and_formatted_holes_are_refused(self):
        parse_format = load_extractor().parse_format
        self.assertIsNone(parse_format("{} x"))
        self.assertIsNone(parse_format("{0}"))
        self.assertIsNone(parse_format("{x:>4}"))
        self.assertIsNone(parse_format("lone } brace"))


def mir_wrappers(rust):
    """Tokenize a Rust fixture and learn its mir-run helper wrappers."""
    module = load_extractor()
    tokens = module.tokenize(rust)
    defs = module.fn_defs(tokens)
    consts = module.string_consts(tokens)
    wrappers, _issues = module.mir_run_helpers(defs, consts)
    return wrappers


def apply(parts, body):
    return "".join(body if kind == "hole" else val for kind, val in parts)


class MirWrapperLearning(unittest.TestCase):
    def test_passthrough_helper_has_no_wrapper(self):
        wrappers = mir_wrappers(
            "fn run(source: &str) -> Vec<String> { run_source(&session(), \"x.fab\", source, &mut host) }\n"
            "fn ok(source: &str) -> Vec<String> { run(source) }\n"
        )
        self.assertEqual(set(wrappers), {"ok"})
        self.assertIsNone(wrappers["ok"])

    def test_template_and_const_prelude(self):
        wrappers = mir_wrappers(
            "const CELL: &str = \"genus C { varia numerus c }\\n\";\n"
            "fn run(body: &str) -> Vec<String> { let source = format!(\"{CELL}incipit {{\\n{body}\\n}}\\n\"); run_source(&source) }\n"
            "fn ok(body: &str) -> Vec<String> { run(body) }\n"
        )
        self.assertEqual(
            apply(wrappers["ok"], "nota 1"),
            "genus C { varia numerus c }\nincipit {\nnota 1\n}\n",
        )

    def test_delegation_with_literal_fill(self):
        wrappers = mir_wrappers(
            "fn items(items: &str, body: &str) -> Vec<String> { let source = format!(\"{items}\\nincipit {{\\n{body}\\n}}\\n\"); run_source(&source) }\n"
            "fn ok(body: &str) -> Vec<String> { items(\"\", body) }\n"
        )
        self.assertEqual(apply(wrappers["ok"], "nota 2"), "\nincipit {\nnota 2\n}\n")

    def test_english_header_composition(self):
        wrappers = mir_wrappers(
            "fn english(source: &str) -> String { format!(\"+++\\nlocale = \\\"en\\\"\\n+++\\n{source}\") }\n"
            "fn ok(body: &str) -> Vec<String> { let source = english(&format!(\"main {{\\n{body}\\n}}\\n\")); run_source(&source) }\n"
        )
        self.assertEqual(
            apply(wrappers["ok"], "print 3"),
            '+++\nlocale = "en"\n+++\nmain {\nprint 3\n}\n',
        )

    def test_issue_oracle_discriminates_reads_from_bindings(self):
        module = load_extractor()
        defs = module.fn_defs(module.tokenize(
            "fn run(source: &str) -> Vec<String> {\n"
            "    match run_source(&session(), source) {\n"
            "        Ok(lines) => lines,\n"
            "        Err(RunSourceError::Frontend(diagnostics)) => panic!(\"analyze failed: {diagnostics:?}\"),\n"
            "    }\n"
            "}\n"
            "fn verdict(source: &str) -> Vec<String> { analyze(source).diagnostics }\n"
        ))
        self.assertFalse(module.reads_diagnostics(defs, "run"))
        self.assertTrue(module.reads_diagnostics(defs, "verdict"))

    def test_helper_returning_string_is_not_mir_run(self):
        wrappers = mir_wrappers(
            "fn main_body(code: &str, marker: &str) -> String { format!(\"{code}{marker}\") }\n"
        )
        self.assertEqual(wrappers, {})


# A stand-in `faber`: `check` refuses every program with the two issues the
# semantic fixture asserts (so rejections get codes and acceptances are
# refused), and `corpus` passes unless STUB_CORPUS_FAILS is set.
FABER_STUB = """#!{python}
import os, sys
if sys.argv[1] == "check":
    print("error[SEM007:immutable_second_assignment] analysis x")
    print("error[SEM011:const_shared_into_var] analysis x")
    sys.exit(65)
if sys.argv[1] == "corpus":
    if {fails}:
        print('{{"type":"case","status":"fail","reason":"exit mismatch"}}')
        sys.exit(1)
    sys.exit(0)
sys.exit(2)
"""


def faber_stub(root, corpus_fails=False):
    stub = root / "faber"
    stub.write_text(FABER_STUB.format(python=sys.executable, fails=corpus_fails))
    stub.chmod(0o755)
    return str(stub)


def run_extractor(rust, out_name, faber=None, corpus_fails=False, extra=(), keep_rust=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_rs = root / f"{out_name}.rs"
        test_rs.write_text(rust, encoding="utf-8")
        out = root / "cases"
        if faber:
            extra = ("--faber", faber_stub(root, corpus_fails), *extra)
        result = subprocess.run(
            [sys.executable, str(EXTRACT), str(test_rs), str(out), "--report", str(root / "report.json"), *extra],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads((root / "report.json").read_text())
        cases = {c["test"].split("::")[-1]: c["case"] for c in report["cases"]}
        leftovers = {l["test"].split("::")[-1]: l["leftover"] for l in report["leftovers"]}
        contents = {name: Path(path).read_text() for name, path in cases.items()}
        if keep_rust is not None:
            keep_rust.append((test_rs.read_text(), report))
        return report["summary"], cases, leftovers, contents


class RenderCaseCanonicalSpacing(unittest.TestCase):
    """The emitted header is canonical from birth (blank-line ruling, 2026-11-04):
    exactly one blank line between the root keys, every table, every section,
    and the `+++ faber` marker — byte-stable under `faber format`."""

    def test_reject_with_sections_has_exactly_one_blank_between_blocks(self):
        render_case = load_extractor().render_case
        case = {
            "source": "main {\n    print 1\n}\n",
            "stdout": ["1"],
            "stderr": [],
            "verdict": "reject",
            "issue": "immutable_second_assignment",
            "code": "SEM007",
            "locale": "la",
        }
        text = render_case(case, "t.rs::x", "la")
        expected = (
            "+++ toml\n"
            'origin = "t.rs::x"\n'
            'locale = "la"\n'
            'diagnostics = ["SEM007:immutable_second_assignment"]\n'
            "\n"
            "+++ faber\n"
            "main {\n    print 1\n}\n"
            "\n"
            "+++ text stdout\n"
            "1\n"
            "\n"
            "+++ text stderr\n"
        )
        self.assertEqual(text, expected)

    def test_tableless_case_has_exactly_one_blank_before_the_marker(self):
        render_case = load_extractor().render_case
        text = render_case({"source": "incipit {\n}\n"}, "t.rs::y", "la")
        self.assertEqual(
            text,
            '+++ toml\norigin = "t.rs::y"\nlocale = "la"\n\n+++ faber\nincipit {\n}\n',
        )

    def test_acceptance_table_precedes_the_program(self):
        render_case = load_extractor().render_case
        text = render_case({"source": "\nincipit {\n}\n", "verdict": "accept"}, "t.rs::a", "la")
        self.assertEqual(
            text,
            '+++ toml\norigin = "t.rs::a"\nlocale = "la"\n\n[case.expect]\ncheck_only = true\n\n'
            "+++ faber\nincipit {\n}\n",
        )

    def test_legacy_fold_keeps_the_canonical_spacing(self):
        render_case = load_extractor().render_case
        case = {"source": '+++\nlocale = "en"\n+++\nmain {\n}\n', "stdout": ["1"]}
        text = render_case(case, "t.rs::z", "la")
        self.assertEqual(
            text,
            '+++ toml\n'
            'origin = "t.rs::z"\n'
            'locale = "en"\n'
            "\n"
            "+++ faber\n"
            "main {\n}\n"
            "\n"
            "+++ text stdout\n"
            "1\n",
        )


class SemanticIdiomEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.cases, cls.leftovers, cls.contents = run_extractor(
            SEMANTIC_FIXTURE, "semantic_test"
        )

    def test_acceptance_writes_a_check_only_case_with_no_sections(self):
        case = self.contents["crate_level_acceptance_is_a_check_only_case"]
        self.assertIn("[case.expect]\ncheck_only = true", case)
        self.assertNotIn("+++ text", case)
        self.assertIn('locale = "la"', case)
        self.assertIn("sit numerus x ← 1", case)
        self.assertIn("+++ faber\nincipit {", case)

    def test_latin_variant_and_analyze_ok_are_also_acceptances(self):
        self.assertIn("crate_level_latin_acceptance_is_a_check_only_case", self.cases)
        analyze = self.contents["analyze_ok_alone_is_an_acceptance"]
        self.assertIn("check_only = true", analyze)

    def test_rejection_without_faber_is_a_leftover(self):
        for name in (
            "rejection_carries_the_issue_into_the_pin",
            "rejection_resolves_a_const_issue",
            "the_alias_rejection_form_is_recognized",
        ):
            self.assertEqual(self.leftovers[name], "reject-needs-faber-code")

    def test_unconvertible_shapes_report_with_precise_reasons(self):
        self.assertEqual(self.leftovers["target_scoped_acceptance_stays_in_rust"], "semantic-target-scoped")
        self.assertEqual(self.leftovers["warning_assertions_have_no_corpus_oracle"], "semantic-warning-assertion")
        self.assertEqual(self.leftovers["whole_argument_list_assertions_stay_in_rust"], "semantic-args-assertion")
        self.assertEqual(self.leftovers["a_built_source_is_not_extracted"], "non-literal-source")
        self.assertEqual(self.leftovers["structural_follow_ups_stay_in_rust"], "unrecognized-statement")

    def test_case_count(self):
        self.assertEqual(
            set(self.cases),
            {
                "crate_level_acceptance_is_a_check_only_case",
                "crate_level_latin_acceptance_is_a_check_only_case",
                "analyze_ok_alone_is_an_acceptance",
                "path_qualified_acceptance_is_recognized",
                "two_asserts_in_one_fn_are_not_one_case",
            },
        )
        # Four single acceptances, plus the two-assert test split into two.
        self.assertEqual(self.summary["cases"], 6)

    def test_independent_verdicts_split_into_numbered_cases(self):
        path = Path(self.cases["two_asserts_in_one_fn_are_not_one_case"])
        self.assertEqual(path.parent.name, "two-asserts-in-one-fn-are-not-one-case-2")


class SemanticVerifiedByFaber(unittest.TestCase):
    """With `--faber`, a rejection takes its CODE from `faber check`, an
    acceptance the CLI refuses stays in Rust, and a case `faber corpus` fails
    is not kept."""

    @classmethod
    def setUpClass(cls):
        cls.rust = []
        cls.summary, cls.cases, cls.leftovers, cls.contents = run_extractor(
            SEMANTIC_FIXTURE, "semantic_test", faber=True, extra=("--delete-converted",), keep_rust=cls.rust
        )

    def test_rejection_carries_the_cli_code(self):
        case = self.contents["rejection_carries_the_issue_into_the_pin"]
        self.assertIn('diagnostics = ["SEM007:immutable_second_assignment"]', case)
        self.assertNotIn("[case", case)
        self.assertNotIn("+++ text", case)
        const = self.contents["rejection_resolves_a_const_issue"]
        self.assertIn('diagnostics = ["SEM007:immutable_second_assignment"]', const)
        alias = self.contents["the_alias_rejection_form_is_recognized"]
        self.assertIn('diagnostics = ["SEM011:const_shared_into_var"]', alias)

    def test_parse_error_helpers_become_reject_cases(self):
        self.assertIn('diagnostics = ["SEM007:immutable_second_assignment"]', self.contents["parse_issue_helper_is_a_rejection"])
        self.assertIn('diagnostics = ["SEM011:const_shared_into_var"]', self.contents["parse_matches_with_an_issue_expectation"])
        self.assertEqual(self.leftovers["parse_matches_with_a_kind_stays_in_rust"], "parse-expectation-not-an-issue")

    def test_cli_refused_acceptance_stays_in_rust(self):
        self.assertEqual(
            self.leftovers["crate_level_acceptance_is_a_check_only_case"], "cli-refuses-accepted-source"
        )

    def test_delete_converted_removes_exactly_the_cases(self):
        rust, report = self.rust[0]
        # Three semantic rejections and two parse-error rejections.
        self.assertEqual(report["deleted"], 5)
        for name in self.cases:
            self.assertNotIn(f"fn {name}(", rust)
        for name in self.leftovers:
            self.assertIn(f"fn {name}(", rust)
        self.assertNotIn("\n\n\n", rust)
        self.assertFalse(rust.endswith("\n\n"))
        self.assertEqual(report["tests_remaining"], len(self.leftovers))

    def test_corpus_failure_drops_the_case(self):
        summary, cases, leftovers, _ = run_extractor(SEMANTIC_FIXTURE, "semantic_test", faber=True, corpus_fails=True)
        self.assertEqual(summary["cases"], 0)
        self.assertEqual(leftovers["rejection_carries_the_issue_into_the_pin"], "corpus-disagrees")


class SemanticFileLocalEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.cases, cls.leftovers, cls.contents = run_extractor(
            SEMANTIC_LOCAL_FIXTURE, "semantic_local_test"
        )

    def test_file_local_english_wrapper_sniffs_the_locale(self):
        case = self.contents["file_local_english_acceptance_sniffs_the_pack"]
        self.assertIn('locale = "en"', case)
        self.assertNotIn('locale = "la"', case)
        self.assertIn("mut int x = 1", case)
        self.assertIn("check_only = true", case)

    def test_file_local_kind_checked_rejection_stays_in_rust(self):
        self.assertEqual(
            self.leftovers["file_local_kind_checked_rejection_stays_in_rust"], "kind-checked-rejection"
        )
        self.assertEqual(self.summary["cases"], 1)


class LearnedHelpersEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.cases, cls.leftovers, cls.contents = run_extractor(
            LEARNED_FIXTURE, "learned_test", faber=True
        )
        cls.plain = run_extractor(LEARNED_FIXTURE, "learned_test")

    def test_assertion_form_acceptance_reads_the_analyzer_locale(self):
        case = self.plain[3]["learned_english_acceptance"]
        self.assertIn('locale = "en"', case)
        self.assertIn("check_only = true", case)
        self.assertIn("+++ faber\nmain {\n    print 1\n}\n", case)

    def test_assertion_form_rejection_wraps_the_source_and_takes_the_issue(self):
        case = self.contents["learned_rejection_wraps_and_carries_the_issue"]
        self.assertIn('diagnostics = ["SEM007:immutable_second_assignment"]', case)
        self.assertIn('locale = "la"', case)
        self.assertIn("+++ faber\nincipit {\nsit numerus x ← 1\n    x ← 2\n}\n", case)

    def test_delegation_resolves_a_const_issue(self):
        self.assertEqual(self.leftovers["learned_delegation_with_a_const_issue"], "cli-misses-asserted-issue")

    def test_result_parameter_helper(self):
        case = self.plain[3]["learned_result_parameter_takes_the_call_site_analyzer"]
        self.assertIn('locale = "la"', case)
        self.assertIn("check_only = true", case)

    def test_a_pack_named_by_literal_sets_the_locale(self):
        self.assertIn('locale = "en"', self.plain[3]["a_pack_named_by_literal_sets_the_locale"])

    def test_an_absence_assertion_is_never_a_rejection(self):
        self.assertEqual(self.plain[2]["an_absence_assertion_is_never_a_rejection"], "no-run-call")

    def test_inline_verdicts(self):
        accept = self.plain[3]["inline_acceptance_is_a_case"]
        self.assertIn('locale = "en"', accept)
        self.assertIn("check_only = true", accept)
        self.assertIn('diagnostics = ["SEM007:immutable_second_assignment"]', self.contents["inline_rejection_takes_the_literal_issue"])
        self.assertEqual(self.plain[2]["inline_kind_check_stays_in_rust"], "other-assertion")

    def test_helpers_that_assert_more_than_a_case_stay_in_rust(self):
        self.assertEqual(self.plain[2]["a_kind_checking_helper_is_not_learned"], "no-run-call")
        self.assertEqual(self.plain[2]["a_looped_call_is_not_a_case"], "unrecognized-statement")


class MirRunIdiomEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {
            name: run_extractor(fixture, fixture_name)
            for name, fixture, fixture_name in (
                ("delegation", MIR_DELEGATION_FIXTURE, "mir_delegation_test"),
                ("passthrough", MIR_PASSTHROUGH_FIXTURE, "mir_passthrough_test"),
                ("english", MIR_ENGLISH_FIXTURE, "mir_english_test"),
            )
        }

    def test_delegation_fills_literals_and_consts(self):
        summary, cases, leftovers, contents = self.runs["delegation"]
        case = contents["delegation_fills_literals_and_consts"]
        self.assertIn('locale = "la"', case)
        self.assertIn(
            "+++ faber\ngenus Cell {\n    varia numerus c\n}\n\nincipit {\nsit Cell p ← Cell {}\nnota p.c\n}\n",
            case,
        )
        self.assertIn("+++ text stdout\n0\n", case)
        self.assertNotIn("[case", case)

    def test_delegation_leftovers(self):
        summary, cases, leftovers, contents = self.runs["delegation"]
        self.assertEqual(leftovers["a_built_program_stays_in_rust"], "non-literal-source")
        self.assertEqual(leftovers["an_unwrap_of_a_result_ok_is_not_a_run"], "no-run-call")
        self.assertEqual(summary["cases"], 1)

    def test_passthrough_maps_like_a_runner_case(self):
        summary, cases, leftovers, contents = self.runs["passthrough"]
        bound = contents["passthrough_helper_let_bound"]
        self.assertIn('locale = "la"', bound)
        self.assertIn("+++ text stdout\n1\n", bound)
        self.assertIn("+++ faber\nincipit {\n    sit numerus x ← 1\n    nota x\n}\n", bound)
        direct = contents["passthrough_helper_direct_in_assert"]
        self.assertIn("+++ text stdout\n2\n", direct)
        self.assertEqual(leftovers["two_runs_in_one_fn_stay_in_rust"], "several-runs")
        self.assertEqual(summary["cases"], 2)

    def test_english_wrapper_folds_its_header(self):
        summary, cases, leftovers, contents = self.runs["english"]
        case = contents["an_english_header_wrapper_tags_the_case_english"]
        self.assertIn('locale = "en"', case)
        self.assertNotIn('locale = "la"', case)
        self.assertIn("+++ faber\nmain {\nmut int x = 5\nprint x\n}\n", case)
        self.assertIn("+++ text stdout\n5\n", case)
        self.assertNotIn("+++ locale", case)
        self.assertNotIn("named.fab", case)
        self.assertEqual(summary["cases"], 1)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
