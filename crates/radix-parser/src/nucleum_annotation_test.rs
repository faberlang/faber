#![cfg(feature = "private-tests")]
//! Parser tests for structured kernel annotations and retired fragment syntax.
//!
//! The retired modifier remains a recognized keyword for its migration diagnostic;
//! standalone `@ fragment` is still an unrelated annotation application.

use crate::ParseErrorKind;
use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, parse_ok_la, parse_program_la, span_for,
    symbol_name,
};
use radix_syntax::AnnotationKind;

#[test]
fn latin_retired_fragment_forms_keep_identity_and_span() {
    for source in [
        "nucleum helper() fragment { }\n",
        "@ nucleum fragment\nfunctio helper() { }\n",
        "@ nucleum { fragment = verum }\nfunctio helper() { }\n",
        "@ nucleum { fragment = falsum }\nfunctio helper() { }\n",
    ] {
        let result = parse_program_la(source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.kind == ParseErrorKind::AnnotationInvalid
                    && error.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing retirement diagnostic for {source:?}: {:?}",
                    result.errors
                )
            });
        assert_eq!(error.span, span_for(source, "fragment"));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "fragment")
        );
    }
}

#[test]
fn graphics_fragment_before_retired_kernel_fragment_reports_the_second_keyword() {
    let source = "@ fragment\n@ nucleum fragment\nfunctio shade() { }\n";
    let result = parse_program_la(source);
    let error = result.errors.first().expect("retired fragment diagnostic");
    assert_eq!(error.kind, ParseErrorKind::AnnotationInvalid);
    assert!(
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "fragment")
    );
    let start = source.rfind("fragment").unwrap();
    assert_eq!(error.span.start as usize, start);
    assert_eq!(error.span.end as usize, start + "fragment".len());
}

#[test]
fn retired_fragment_behavior_fixtures_report_retirement() {
    for fixture in [
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-braced-false-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-relaxed-tier-before-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-unsafe-tier-before-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-doubled-kernel-braced/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-braced-kernel-fragment-combined-with-graphics-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-kernel-fragment-combined-with-graphics-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-annotation/rejects-kernel-plus-kernel-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/rejects-relaxed-tier-before-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/rejects-unsafe-tier-before-fragment/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/kernel-head-fragment-mode-retired/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/kernel-head-mode-misuse-keeps-the-annotation-form-refusals-3/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/kernel-head-mode-misuse-keeps-the-annotation-form-refusals-4/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/nucleum-head/kernel-head-with-graphics-fragment-annotation/main.fab"
        ),
    ] {
        let expected_line = format!(
            "diagnostics = [\"{}\"]",
            radix_diagnostics::DiagnosticId::KernelFragmentModeRetired.code()
        );
        assert!(fixture.lines().any(|line| line == expected_line));
        let (_, source) = fixture.split_once("+++ faber\n").expect("Faber body");
        let result = parse_program_la(source);
        let error = result.errors.first().expect("retired fragment diagnostic");
        assert_eq!(error.kind, ParseErrorKind::AnnotationInvalid);
        assert!(
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
        );
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "fragment"
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "fragment")
        );
    }
}

fn first_annotation_kind(source: &str) -> AnnotationKindSnapshot {
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 1, "expected one statement");
    assert_eq!(
        program.statements[0].annotations.len(),
        1,
        "expected one annotation"
    );
    match &program.statements[0].annotations[0].kind {
        AnnotationKind::Kernel(_nucleum) => AnnotationKindSnapshot::Nucleum,
        AnnotationKind::Statement(stmt) => AnnotationKindSnapshot::Statement {
            name: symbol_name(&result, stmt.name.name).to_owned(),
            arg_count: stmt.args.len(),
        },
        AnnotationKind::Braced(braced) => AnnotationKindSnapshot::Braced {
            name: symbol_name(&result, braced.name.name).to_owned(),
            field_count: braced.fields.len(),
        },
        other => panic!("unexpected annotation kind: {other:?}"),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum AnnotationKindSnapshot {
    Nucleum,
    Statement { name: String, arg_count: usize },
    Braced { name: String, field_count: usize },
}

fn assert_retired_fragment(source: &str, spelling: &str) {
    let result = parse_program_la(source);
    let error = result.errors.first().unwrap_or_else(|| {
        panic!(
            "expected retired-fragment diagnostic, got {:?}",
            result.errors
        )
    });
    assert!(
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
    );
    assert_eq!(error.kind, ParseErrorKind::AnnotationInvalid);
    assert_eq!(error.span, span_for(source, spelling));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "fragment")
    );
}

#[test]
fn kernel_annotation_preserves_brace_shape() {
    for (source, expected) in [
        ("@ nucleum\nfunctio k() → vacuum { }\n", false),
        ("@ nucleum { }\nfunctio k() → vacuum { }\n", true),
    ] {
        let result = parse_ok_la(source);
        let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
        let AnnotationKind::Kernel(nucleum) = &annotation.kind else {
            panic!("expected nucleum annotation");
        };
        assert_eq!(nucleum.braced, expected);
    }
}

#[test]
fn parses_bare_kernel_sugar_as_structured_entry() {
    assert_eq!(
        first_annotation_kind("@ nucleum\nfunctio k() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum
    );
}

#[test]
fn kernel_fragment_sugar_is_rejected_at_its_keyword() {
    assert_retired_fragment("@ nucleum fragment\nfunctio h() → vacuum { }\n", "fragment");
}

#[test]
fn rejects_same_line_kernel_fragment_sugar_with_retirement_issue() {
    assert_retired_fragment("@ nucleum fragment functio h() → vacuum { }\n", "fragment");
}

#[test]
fn parses_bare_fragment_as_graphics_statement() {
    assert_eq!(
        first_annotation_kind("@ fragment\nfunctio shade() → vacuum { }\n"),
        AnnotationKindSnapshot::Statement {
            name: "fragment".to_owned(),
            arg_count: 0,
        }
    );
}

#[test]
fn parses_bare_fragment_braced_as_graphics_annotation() {
    assert_eq!(
        first_annotation_kind("@ fragment { }\nfunctio shade() → vacuum { }\n"),
        AnnotationKindSnapshot::Braced {
            name: "fragment".to_owned(),
            field_count: 0,
        }
    );
}

#[test]
fn parses_bare_kernel_braced_as_structured_entry() {
    assert_eq!(
        first_annotation_kind("@ nucleum { }\nfunctio k() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum
    );
}

#[test]
fn kernel_braced_fragment_values_are_rejected_at_the_field() {
    for value in ["verum", "falsum"] {
        let source = format!("@ nucleum {{ fragment = {value} }}\nfunctio k() → vacuum {{ }}\n");
        assert_retired_fragment(&source, "fragment");
    }
}

#[test]
fn rejects_removed_lane_sugar_with_the_migration_issue() {
    assert_parse_error_matches_la(
        "@ nucleum lane \"position\"\nfunctio k() → vacuum { }\n",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::KernelLaneRemoved,
            &[("name", "position")],
        ),
    );
}

#[test]
fn rejects_removed_lane_with_its_migration_issue() {
    assert_parse_error_matches_la(
        "@ nucleum { lane = \"position\" }\nfunctio k() → vacuum { }\n",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::KernelLaneRemoved,
            &[("name", "position")],
        ),
    );
}

#[test]
fn rejects_unexpected_token_after_kernel_sugar() {
    assert_parse_error_matches_la(
        "@ nucleum 5\nfunctio k() → vacuum { }\n",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken,
            &[("context", "@ nucleum")],
        ),
    );
}

#[test]
fn rejects_an_unknown_word_after_kernel_as_an_unknown_tier() {
    assert_parse_error_matches_la(
        "@ nucleum ignotum\nfunctio k() → vacuum { }\n",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::UnknownKernelTier,
            &[("name", "ignotum")],
        ),
    );
}

#[test]
fn rejects_unexpected_token_after_kernel_fragment_sugar_with_retirement_issue() {
    assert_retired_fragment(
        "@ nucleum fragment 5\nfunctio h() → vacuum { }\n",
        "fragment",
    );
}

fn kernel_tier(source: &str) -> radix_syntax::KernelTier {
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    match &program.statements[0].annotations[0].kind {
        AnnotationKind::Kernel(nucleum) => nucleum.tier,
        other => panic!("unexpected annotation kind: {other:?}"),
    }
}

#[test]
fn kernel_tier_words_parse_to_their_tier() {
    use radix_syntax::KernelTier;
    assert_eq!(
        kernel_tier("@ nucleum\nfunctio k() → vacuum { }\n"),
        KernelTier::Default
    );
    assert_eq!(
        kernel_tier("@ nucleum laxus\nfunctio k() → vacuum { }\n"),
        KernelTier::Relaxed
    );
    assert_eq!(
        kernel_tier("@ nucleum intutus\nfunctio k() → vacuum { }\n"),
        KernelTier::Unsafe
    );
}

#[test]
fn a_second_tier_word_is_a_duplicate_tier() {
    assert_parse_error_matches_la(
        "@ nucleum laxus intutus\nfunctio k() → vacuum { }\n",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::DuplicateKernelTier),
    );
}

#[test]
fn a_tier_beside_retired_fragment_reports_the_retirement_issue() {
    for source in [
        "@ nucleum fragment laxus\nfunctio k() → vacuum { }\n",
        "@ nucleum laxus fragment\nfunctio k() → vacuum { }\n",
        "@ nucleum intutus fragment\nfunctio k() → vacuum { }\n",
    ] {
        assert_retired_fragment(source, "fragment");
    }
}

#[test]
fn the_braced_form_takes_no_tier_field() {
    assert_parse_error_matches_la(
        "@ nucleum { laxus = verum }\nfunctio k() → vacuum { }\n",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::InvalidKernelField),
    );
}
