#![cfg(feature = "private-tests")]
//! Reader-pack, frontmatter, diagnostic rejection, and target-policy feature tests.
//! Each test exercises the full `compile()` pipeline and inspects the result.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::test_session_la;

fn is_locale_diagnostic(d: &Diagnostic) -> bool {
    matches!(
        d.diagnostic_id,
        Some(
            DiagnosticId::LibraryLocalePackLoadFailed
                | DiagnosticId::LocaleKeywordSuggestion
                | DiagnosticId::SourceReadsAsOtherLocale
                | DiagnosticId::InvalidId
                | DiagnosticId::LoadFailed
                | DiagnosticId::NoRoot
                | DiagnosticId::NotAString
                | DiagnosticId::OutsideRoot
                | DiagnosticId::Unresolved
                | DiagnosticId::MixedScriptIdentifier
                | DiagnosticId::LocaleSpellingDeprecated
        )
    )
}

// ── reader-pack integration ──

#[test]
fn compile_rejects_en_require_in_arrowless_function() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → signed {\n  require true throw \"bad\"\n  return 1\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "en require in a ⇥-less function must fail: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit)),
        "expected ThrowRequiresAlternateExit, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_en_empty_marker_rejected() {
    // V-5: en rejects the Latin marker spelling; `vacua` is an ordinary
    // identifier and fails as unknown.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → signed {\n  mut list<signed> xs ← vacua\n  return 0\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        !result.success(),
        "en `vacua` must not claim as the empty-collection marker: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected UnknownIdentifier, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_rejects_undeclared_latin_keyword_in_grammar_position() {
    // S2-U2 pack-authoritative gate: the zh-Hans pack does not declare the
    // Latin spelling `functio`, so it must NOT claim the function-declaration
    // slot. The word stays an ordinary identifier and the grammar-position use
    // fails normally — no fallback event, no LOCALE diagnostic. The declared
    // spelling `函数` is proven to succeed in
    // `compile_uses_locale_pack_for_keyword_lexing`.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack());
    let session = Session::new(config);
    let source = "functio salve() { }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "undeclared Latin keyword must not claim the grammar slot: {:?}",
        result.diagnostics
    );
    // The undeclared spelling stays an ordinary identifier: the failure is
    // exactly the undefined-name error an ordinary identifier use produces
    // (no keyword-claim diagnostic, no LOCALE code).
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "undeclared spelling must fail as an ordinary undefined identifier: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic may be emitted on the flipped path: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_rejects_undeclared_tokenless_latin_keyword_in_grammar_slot() {
    // S2-U2 pack-authoritative gate: the zh-Hans pack declares neither
    // `functio` nor `iuncta`, so their Latin spellings must not claim their
    // grammar slots. The source fails normally with no fallback event and no
    // LOCALE diagnostic.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack());
    let session = Session::new(config);
    let source = "functio salve() → signatus {\n  sit _ t ← iuncta<signatus> [1]\n  redde 0\n}\n";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "undeclared tokenless Latin keyword must not claim its grammar slot: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic may be emitted for an undeclared tokenless keyword: {:?}",
        result.diagnostics
    );
}

#[test]
fn deny_warnings_does_not_escalate_undeclared_latin_keyword_failure() {
    use crate::driver::DiagnosticPolicy;

    // The retired fallback notice no longer exists and the parser gate
    // (S2-U2) rejects undeclared Latin keywords under a non-`la` pack, so
    // deny-all-warnings has no fallback warning to escalate. The build fails
    // on the source's own ordinary parse/semantic errors, never on a locale
    // fallback diagnostic.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack())
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    let session = Session::new(config);
    let source = "functio salve() → signatus {\n  sit _ t ← iuncta<signatus> [1]\n  redde 0\n}\n";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no locale fallback diagnostic may appear under deny-all-warnings: {:?}",
        result.diagnostics
    );
}

// ── S2-U2 keyword proof matrix: Latin as ordinary identifier ──

#[test]
fn compile_reports_named_file_section_rejections() {
    let session = test_session_la(Target::HirRust);
    let cases = [
        ("+++ yaml\n+++ faber\nfunctio a() {}\n", DiagnosticId::UnknownSectionFormat),
        ("+++ text other\n+++ faber\nfunctio a() {}\n", DiagnosticId::UnknownSectionName),
        (
            "+++text stdout\n+++ faber\nfunctio a() {}\n",
            DiagnosticId::MalformedSectionMarker,
        ),
        (
            "+++ faber\nfunctio a() {}\n+++ faber\nfunctio b() {}\n",
            DiagnosticId::DuplicateSection,
        ),
        ("+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n", DiagnosticId::DuplicateSection),
        ("+++ sexp mir\n \n", DiagnosticId::EmptySexpIrSection),
        ("+++ sexp xir\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ sexp kir sha256:bad\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ faber\nfunctio a() {}\n+++ toml\nx = 1\n", DiagnosticId::TomlNotFirstLine),
        ("+++ text stdout\nprose\n", DiagnosticId::MissingFaberSection),
        ("+++ faber\n\n+++ text stdout\nprose\n", DiagnosticId::EmptyFaberSection),
        ("+++ toml\nx = 1\n+++\nfunctio a() {}\n", DiagnosticId::TomlClosedByBareMarker),
        ("functio a() {}\n+++\n", DiagnosticId::StrayBareMarker),
    ];

    for (source, id) in cases {
        let result = compile(&session, "malformed.fab", source, ModuleCompileRequest::default());
        assert!(!result.success(), "section input should be rejected: {source:?}");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id == Some(id)),
            "expected {id:?} ({}), got {:?}",
            id.code(),
            result.diagnostics
        );
    }
}

#[test]
fn compile_rejects_invalid_sexp_sections_after_corpus_header_and_program() {
    let session = test_session_la(Target::HirRust);
    let prefix = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio a() {}\n\n";
    for (suffix, id, line) in [
        ("+++ sexp hir\n(a)\n\n+++ sexp hir\n(b)\n", DiagnosticId::DuplicateSection, 10),
        ("+++ sexp mir\n \n", DiagnosticId::EmptySexpIrSection, 7),
        ("+++ sexp kir sha256:bad\n(kir)\n", DiagnosticId::MalformedSectionMarker, 7),
        ("+++ sexp xir\n(ir)\n", DiagnosticId::MalformedSectionMarker, 7),
    ] {
        let source = format!("{prefix}{suffix}");
        let result = compile(&session, "sectioned.fab", &source, ModuleCompileRequest::default());
        assert!(!result.success(), "section input should be rejected: {source:?}");
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("expected {id:?}, got {:?}", result.diagnostics));
        assert_eq!(diagnostic.line, Some(line));
    }
}

#[test]
fn compile_diagnostics_point_into_a_program_between_sections() {
    let session = test_session_la(Target::HirRust);
    let body = "functio broken() {\n  incipit {\n    nota missing\n  }\n}\n";
    let source = format!("+++ toml\nlocale = \"la\"\n+++ text stdin\nx\n+++ faber\n{body}+++ text stdout\ny\n");
    let result = compile(&session, "sectioned.fab", &source, ModuleCompileRequest::default());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::UnknownIdentifier))
        .expect("undefined identifier diagnostic");

    // Five header and section lines precede the program; its third line is file line 8.
    assert_eq!(diagnostic.line, Some(8));
    assert_eq!(diagnostic.source_line.as_deref(), Some("    nota missing"));
}

#[test]
fn compile_rejects_invalid_frontmatter_toml() {
    let session = test_session_la(Target::HirRust);
    let source = "+++\nbad toml [[\n+++\n\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidFrontmatter))
    );
}

#[test]
fn compile_rejects_line_start_section_directive() {
    let session = test_session_la(Target::HirRust);
    let source = "§ 1.0\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnexpectedCharacter))
    );
}

#[test]
fn compile_rejects_c_style_line_comment() {
    let session = test_session_la(Target::HirRust);
    let source = "// This should fail\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::CStyleLineComment))
    );
}

// ── diagnostic rejection (phase-gating) ──

#[test]
fn compile_reports_lex_errors() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit s ← \"hello\n}"; // unterminated string → LEX001
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        matches!(
            d.diagnostic_id,
            Some(DiagnosticId::NewlineInStringLiteral | DiagnosticId::UnterminatedStringLiteral)
        )
    }));
    assert!(result.output.is_none());
}

#[test]
fn compile_reports_parse_errors() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ ← 1 + \n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpectedIdentifier))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_rejects_per_iteration_mode() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ xs ← [1, 2, 3]\n  itera pro fixum x de xs {\n    nota x\n  }\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ForLoopMode))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_reports_semantic_errors() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit signatus n ← 1
  sit textus t ← n
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InitializerAnnotationMismatch))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_rejects_for_range_over_collection() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ xs ← [1, 2, 3]\n  itera ab xs sit i {\n    nota i\n  }\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ForLoopAbSourceRequiresRange))
    );
}

// ── return type / effect only ──

#[test]
fn compile_rejects_return_without_explicit_return_type() {
    let session = test_session_la(Target::HirRust);
    let source = "functio bad() {\n  redde 1\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReturnRequiresReturnType))
    );
}

// ── nondum interface method checks ──

// ── iace / error channel ──

#[test]
fn compile_rejects_throw_without_function_error_channel() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r#"functio fails() {
  iace "bad"
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit))
    );
}

// ── incipit argumenta / custodi / fac topology ──

#[test]
#[cfg(feature = "hir-faber")]
fn main_args_compiles_for_faber_target() {
    let source = r"incipit argumenta args {
  sit _ first ← args.accipe(0)
}";
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(result.output.is_some(), "expected Faber output from Faber re-emission");
}

#[test]
#[cfg(feature = "hir-faber")]
fn structured_catch_throw_do_guard_compile_for_faber_target() {
    let source = r#"functio probe(signatus n) → vacuum ⇥ textus {
  fac {
    si n ≡ 0 {
      iace "zero"
    }
    nota "ok"
  } cape err {
    nota err
  }
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
#[cfg(feature = "hir-faber")]
fn then_throw_panic_and_pass_compile_for_faber_target() {
    let source = r#"functio probe(bivalens ok) → vacuum ⇥ textus {
  si ok ergo iace "nope"
  mori "end"
  tacet
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── target-specific feature gating ──

#[test]
#[cfg(feature = "hir-faber")]
fn regex_conversion_no_longer_reports_unsupported_lowering_error() {
    let source = r#"incipit {
  sit _ pattern ← "(?g)\\d+" ↦ regex
  nota pattern
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    let code = output.code;
    assert!(code.contains("\"(?g)\\\\d+\""));
    assert!(code.contains("↦ regex"));
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::LoweringError))
    );
}

#[test]
fn sed_expression_fails_with_generic_unknown_identifier() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit { sit _ r ← sed "\\d+" g }"#;
    let result = compile(&session, "sed-retired.fab", source, ModuleCompileRequest::default());
    // `sed` is a plain identifier; the source fails with generic
    // unknown-identifier errors.
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownIdentifier))
    );
}

// ── text concatenation (slow, spawns external toolchain) ──

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn compile_accepts_text_concatenation_and_explicit_append() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  varia textus s ← "salve"
  s ← s + "!"
  nota "dicit: " + s
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    crate::backend_smoke::assert_hir_emitted_smoke(Target::HirRust, &output.code, "textus-concat");
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn compile_accepts_text_explicit_append_with_ascii_operand() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  varia textus buf ← "x-"
  sit _ tag ← 'suffix'
  buf ← buf + tag
  nota buf
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    crate::backend_smoke::assert_hir_emitted_smoke(
        Target::HirRust,
        &super::rust_output(result).code,
        "textus-append-ascii",
    );
}

// ── Go target feature gating ──

#[test]
fn go_target_rejects_call_with_explicit_policy_diagnostic() {
    let session = test_session_la(Target::HirGo);
    let source = r#"incipit {
  ad "fasciculus:lege" ("hello.txt") → textus response ⇥ textus {
    nota response
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::AdExpressionOnly))
    );
}

#[test]
fn go_target_rejects_externa_unknown_binding_before_target_policy() {
    let session = test_session_la(Target::HirGo);
    let source = r"@ externa
fixum ignotum process = 0

incipit {
  nota process.argv
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none());
    assert!(!result.success());
    // `@ externa` is a retired surface; annotation-contract resolution now
    // rejects it as an unknown contract before any Go-target policy runs.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

#[test]
fn go_target_rejects_bodyless_externa_at_parse_boundary() {
    let session = test_session_la(Target::HirGo);
    let source = r"@ externa
functio argv() → ignotum

incipit {
  sit _ args ← argv() ∷ lista<textus>
  nota args.longitudo()
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::FunctionBodyAbsent))
    );
}

// ── retired syntax / legacy ──

#[test]
fn range_pipeline_is_not_active_rust_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ users ← [{ activus = verum }]
  sit _ active ← ab users activus
  nota active
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
}

#[test]
fn triple_quote_is_not_a_block_string_surface() {
    let session = test_session_la(Target::HirRust);
    // A bare `"""` fails as an ordinary unterminated string.
    let source = "incipit {\n  sit _ value ← \"\"\"\n  nota value\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        matches!(
            d.diagnostic_id,
            Some(DiagnosticId::NewlineInStringLiteral | DiagnosticId::UnterminatedStringLiteral)
        )
    }));
}

#[test]
fn slash_line_comment_is_not_faber_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  // old comment\n  nota \"ok\"\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
}

#[test]
fn slash_block_comment_is_not_faber_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  /* old block */\n  nota \"ok\"\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::CStyleBlockComment))
    );
}

// ── finge / ad legacy / destructuring ──

#[test]
fn rejects_statement_level_legacy_call_string_route() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  ad "notificatio:mitte" ("User logged in", userId)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::AdExpressionOnly))
    );
}

#[test]
fn enum_variant_path_resolves_but_bare_enum_name_reports_name_not_value() {
    let session = test_session_la(Target::HirRust);
    // `Color.rubrum` must resolve clean; bare `Color` in expr position
    // must still report name_not_value under F-069.
    let source = r"ordo Color { rubrum, viridis }

incipit {
  sit _ c ← Color.rubrum
  sit _ e ← Color
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    // Bare `Color` is not a value — expect a name_not_value diagnostic.
    let name_not_value_issues: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::NameNotValue))
        .collect();
    assert!(
        !name_not_value_issues.is_empty(),
        "expected NameNotValue for bare `Color`, got {:?}",
        result.diagnostics
    );

    // `Color.rubrum` must NOT produce name_not_value or unknown_identifier.
    let member_issues: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::UnknownIdentifier | DiagnosticId::NameNotValue)
            )
        })
        .collect();
    assert_eq!(
        member_issues.len(),
        1,
        "expected exactly one NameNotValue (bare Color), got {member_issues:?}"
    );
}

#[test]
fn is_true_and_false_are_rejected_as_value_targets() {
    // `est` tests a type (DECISIONS design note); the boolean literals are values,
    // so both spellings are rejected by name rather than compared.
    let session = test_session_la(Target::HirRust);
    let source = r#"functio check(ignotum x) → vacuum {
  si x ⊨ verum { nota "t" }
  si x ⊨ falsum { nota "f" }
}

incipit {
  check(verum)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    let hits = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::IsValueRhs))
        .count();
    assert_eq!(hits, 2, "{:?}", result.diagnostics);
}

#[test]
fn is_value_literals_name_equality() {
    // `est` tests types (DECISIONS design note); a null, number or string literal on
    // the right is a value, so each gets the one named diagnostic whose help
    // names the equality family.
    let session = test_session_la(Target::HirRust);
    for rhs in ["nulla", "1", "\"a\""] {
        let source = format!(
            "functio check(ignotum x) → vacuum {{\n  si x est {rhs} {{ nota \"t\" }}\n}}\n\nincipit {{\n  check(verum)\n}}"
        );
        let result = compile(&session, "test.fab", &source, ModuleCompileRequest::default());
        let hits: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::IsValueLiteralNamesEquality))
            .collect();
        assert_eq!(hits.len(), 1, "{rhs}: {:?}", result.diagnostics);
        let help = radix_semantic::catalog_syntax::parse_help_for_id(
            hits[0].diagnostic_id,
            radix_parser::ParseErrorKind::TypeInvalid,
            &hits[0].args,
        )
        .unwrap_or_default();
        assert!(
            help.contains('≡') && help.contains('≅') && help.contains('≈'),
            "{rhs}: help must name the equality family: {help:?}"
        );
    }
}

#[test]
fn externa_top_level_var_without_initializer_is_rejected() {
    let session = test_session_la(Target::HirRust);
    let source = r"@ externa
fixum ignotum Bun = 0

incipit {
  nota Bun
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    // `@ externa` is a retired surface; the unknown-annotation rejection
    // (SEM018) fires before the top-level-initializer check.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

#[test]
fn spread_array_argument_can_satisfy_multi_parameter_function() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio add(signatus a, signatus b) → signatus {
  redde a + b
}

incipit {
  sit lista<signatus> values ← [3, 7]
  nota add(sparge values)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::WrongNumberOfArguments))
    );
    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticArgumentTypeMismatch | DiagnosticId::SemanticArgumentTypeMismatch011)
        )
    }));
}

#[test]
fn externa_unknown_receiver_no_longer_reaches_type_inference() {
    let session = test_session_la(Target::HirRust);
    let source = r"@ externa
fixum ignotum process = 0

incipit {
  sit _ args ← process.argv ∷ lista<textus>
  nota args.longitudo()
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    // `@ externa` is a retired surface; the unknown-annotation rejection
    // (SEM018) now fires before the receiver ever reaches type inference.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

// ── ex object varia reassignment ──

// ── LOCALE002 suggests only exact accent/width variants, never typos ──

fn locale002_spellings(diagnostics: &[crate::diagnostics::Diagnostic]) -> Vec<String> {
    diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::LocaleKeywordSuggestion))
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "spelling")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

fn compile_with_installed_pack(locale: &str, source: &str) -> crate::CompileResult {
    let pack_path = crate::locale::workspace_locale_pack_path(locale);
    let pack = crate::locale::LocalePack::from_toml_path(pack_path).expect("installed pack should load");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    );
    compile(&session, "test.fab", source, ModuleCompileRequest::default())
}

#[test]
fn compile_misspelled_name_at_resolve_error_draws_no_locale002() {
    // `clas` is one edit from the English `class` and rejected by the resolver
    // at its own span; the unknown-name error is the whole report.
    let result = compile_with_installed_pack("en", "main {\n  let signed clamp ← 1\n  let signed other ← clas\n}\n");

    assert!(!result.success());
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_ordinary_english_names_draw_no_locale002() {
    // Each name is undeclared, so an unknown-identifier error sits at its span;
    // short names one edit from short keywords still draw no keyword guess.
    for name in ["status", "suite", "id", "sub", "out", "req", "res", "len", "db", "io"] {
        let source = format!("main {{\n  let signed value ← {name}\n}}\n");
        let result = compile_with_installed_pack("en", &source);

        assert!(!result.success());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
            "expected an unknown-identifier error for `{name}`: {:?}",
            result.diagnostics
        );
        assert!(
            locale002_spellings(&result.diagnostics).is_empty(),
            "ordinary name `{name}` must not draw LOCALE002: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn compile_retired_membership_typo_draws_no_locale002() {
    let result = compile_with_installed_pack("en", "main {\n  let signed value ← betwen\n}\n");
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected an unknown-identifier error: {:?}",
        result.diagnostics
    );
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "retired membership typo must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_retired_declaration_word_draws_no_locale002() {
    // `statik` is one edit from the English `static`, whose declaration shape
    // is refused (E0319/E0320).
    let result = compile_with_installed_pack("en", "main {\n  let signed value ← statik\n}\n");

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected an unknown-identifier error: {:?}",
        result.diagnostics
    );
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "a retired declaration word must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_misspelled_keyword_at_parse_error_draws_no_locale002() {
    // `retorn` is one edit from the English `return`; the parser rejects it.
    let result = compile_with_installed_pack("en", "main {\n    return (1\n    retorn 1\n}\n");

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.phase == DiagnosticPhase::Parse),
        "expected a parse error: {:?}",
        result.diagnostics
    );
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_unaccented_keyword_keeps_locale002() {
    // `funcao` folds to the pt-BR `função`, so the exact accent match is shown.
    let result = compile_with_installed_pack("pt-BR", "funcao saudar() { }\n");

    assert!(!result.success());
    assert_eq!(
        locale002_spellings(&result.diagnostics),
        vec!["funcao".to_string()],
        "diagnostics: {:?}",
        result.diagnostics
    );
}

// ── undeclared source that reads as another locale (analysis routes) ──

// Latin keyword surface with no locale declared.
const UNDECLARED_LATIN_SOURCE: &str = "incipit {\n    varia signatus i ← 0\n    itera ∞ dum i ≺ 10 {\n      fac omnia {\n        i ← i + 1\n        nota \"iteratio §\"(i)\n        si i ≽ 3 {\n            iace \"tertia\"\n        }\n    }\n    cape err {\n        nota \"interceptum\"\n        rumpe\n      }\n    }\n    nota \"finis §\"(i)\n}\n";

fn session_with_installed_pack(locale: &str) -> Session {
    let pack_path = crate::locale::workspace_locale_pack_path(locale);
    let pack = crate::locale::LocalePack::from_toml_path(pack_path).expect("installed pack should load");
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    )
}

fn other_locale_note_position(diagnostics: &[crate::diagnostics::Diagnostic]) -> Option<usize> {
    diagnostics.iter().position(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale)
            && radix_semantic::arg_value(&diagnostic.args, "detected") == Some("la")
    })
}

fn assert_other_locale_note_leads_errors(diagnostics: &[crate::diagnostics::Diagnostic]) {
    let position = other_locale_note_position(diagnostics)
        .unwrap_or_else(|| panic!("no detected-locale diagnostic: {diagnostics:?}"));
    assert_eq!(position, 0, "the note must precede every error: {diagnostics:?}");
    assert!(!diagnostics[position].is_error(), "detection must not be an error");
    assert!(
        diagnostics
            .iter()
            .any(crate::diagnostics::Diagnostic::is_error),
        "the wrong-locale read must still fail: {diagnostics:?}"
    );
}

#[test]
fn analyze_source_reports_the_locale_an_undeclared_source_reads_as() {
    let session = session_with_installed_pack("en");
    let diagnostics = crate::driver::analyze_source(
        &session,
        "main.fab",
        UNDECLARED_LATIN_SOURCE,
        crate::driver::AnalyzeRequest::default(),
    )
    .err()
    .expect("Latin keywords read as en must fail");

    assert_other_locale_note_leads_errors(&diagnostics);
}

#[test]
fn run_route_analysis_reports_the_locale_an_undeclared_source_reads_as() {
    // `faber -c` and `faber run` analyze through `analyze_prepared_program_name`.
    let session = session_with_installed_pack("en");
    let diagnostics = crate::program::analyze_prepared_program_name(&session, "<source>", UNDECLARED_LATIN_SOURCE)
        .err()
        .expect("Latin keywords read as en must fail");

    assert_other_locale_note_leads_errors(&diagnostics);
}

#[test]
fn analyze_source_with_declared_locale_reports_no_other_locale() {
    let session = session_with_installed_pack("en");
    let source = format!("+++\nlocale = \"en\"\n+++\n{UNDECLARED_LATIN_SOURCE}");
    let diagnostics =
        crate::driver::analyze_source(&session, "main.fab", &source, crate::driver::AnalyzeRequest::default())
            .err()
            .expect("Latin keywords read as declared en must fail");

    assert!(
        other_locale_note_position(&diagnostics).is_none(),
        "a declared locale is never second-guessed: {diagnostics:?}"
    );
}

#[test]
fn euler_and_math_atom_runtime_sources_analyze() {
    for (locale, source) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/euler-identifier/en-runtime/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/euler-identifier/la-runtime/main.fab"),
        ),
        (
            "en",
            include_str!("../../../../corpus/reference/operator-group/math-atom/math-atom.fab"),
        ),
    ] {
        let session = session_with_installed_pack(locale);
        let result = crate::program::analyze_prepared_program_name(&session, "main.fab", source);
        assert!(result.is_ok(), "{locale}: {:?}", result.err());
    }
}
