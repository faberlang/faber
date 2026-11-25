//! Parser tests for structured `@ kernel` / `@ kernel fragment`.
//!
//! `@ kernel fragment` is typed modifier data on the kernel annotation, not
//! an untyped name/argument. Standalone `@ fragment` remains an ordinary
//! annotation application and is not folded into this modifier.

use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, parse_ok_la, symbol_name,
};
use radix_syntax::AnnotationKind;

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
        AnnotationKind::Nucleum(nucleum) => AnnotationKindSnapshot::Nucleum {
            fragment: nucleum.is_fragment,
        },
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
    Nucleum { fragment: bool },
    Statement { name: String, arg_count: usize },
    Braced { name: String, field_count: usize },
}

#[test]
fn parses_bare_kernel_sugar_as_structured_entry() {
    assert_eq!(
        first_annotation_kind("@ nucleum\nfunctio k() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum { fragment: false }
    );
}

#[test]
fn parses_kernel_fragment_sugar_as_structured_modifier() {
    assert_eq!(
        first_annotation_kind("@ nucleum fragment\nfunctio h() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum { fragment: true }
    );
}

#[test]
fn kernel_fragment_sugar_is_not_untyped_argument() {
    let result = parse_ok_la("@ nucleum fragment\nfunctio h() → vacuum { }\n");
    let program = result.program.as_ref().expect("program");
    match &program.statements[0].annotations[0].kind {
        AnnotationKind::Nucleum(nucleum) => assert!(nucleum.is_fragment),
        AnnotationKind::Statement(stmt) => panic!(
            "@ nucleum fragment must not be an untyped statement annotation (name={}, args={})",
            symbol_name(&result, stmt.name.name),
            stmt.args.len()
        ),
        other => panic!("expected structured nucleum, got {other:?}"),
    }
}

#[test]
fn rejects_same_line_kernel_fragment_sugar_before_functio() {
    assert_parse_error_matches_la(
        "@ nucleum fragment functio h() → vacuum { }\n",
        ParseExpectation::Args(&[
            ("issue", "unexpected_annotation_token"),
            ("context", "@ nucleum"),
        ]),
    );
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
        AnnotationKindSnapshot::Nucleum { fragment: false }
    );
}

#[test]
fn parses_kernel_braced_fragment_verum_as_structured_modifier() {
    assert_eq!(
        first_annotation_kind("@ nucleum { fragment = verum }\nfunctio h() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum { fragment: true }
    );
}

#[test]
fn parses_kernel_braced_fragment_falsum_as_structured_entry() {
    assert_eq!(
        first_annotation_kind("@ nucleum { fragment = falsum }\nfunctio k() → vacuum { }\n"),
        AnnotationKindSnapshot::Nucleum { fragment: false }
    );
}

#[test]
fn rejects_removed_lane_sugar_with_the_migration_issue() {
    assert_parse_error_matches_la(
        "@ nucleum lane \"position\"\nfunctio k() → vacuum { }\n",
        ParseExpectation::Args(&[("issue", "nucleum_lane_removed"), ("name", "position")]),
    );
}

#[test]
fn rejects_removed_lane_beside_fragment_in_braced_form() {
    assert_parse_error_matches_la(
        "@ nucleum { lane = \"position\", fragment = verum }\nfunctio k() → vacuum { }\n",
        ParseExpectation::Args(&[("issue", "nucleum_lane_removed"), ("name", "position")]),
    );
}

#[test]
fn rejects_unexpected_token_after_kernel_sugar() {
    assert_parse_error_matches_la(
        "@ nucleum 5\nfunctio k() → vacuum { }\n",
        ParseExpectation::Args(&[
            ("issue", "unexpected_annotation_token"),
            ("context", "@ nucleum"),
        ]),
    );
}

#[test]
fn rejects_an_unknown_word_after_kernel_as_an_unknown_tier() {
    assert_parse_error_matches_la(
        "@ nucleum ignotum\nfunctio k() → vacuum { }\n",
        ParseExpectation::Args(&[("issue", "unknown_nucleum_tier"), ("name", "ignotum")]),
    );
}

#[test]
fn rejects_unexpected_token_after_kernel_fragment_sugar() {
    assert_parse_error_matches_la(
        "@ nucleum fragment 5\nfunctio h() → vacuum { }\n",
        ParseExpectation::Args(&[
            ("issue", "unexpected_annotation_token"),
            ("context", "@ nucleum"),
        ]),
    );
}

fn kernel_tier(source: &str) -> radix_syntax::KernelTier {
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    match &program.statements[0].annotations[0].kind {
        AnnotationKind::Nucleum(nucleum) => nucleum.tier,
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
        ParseExpectation::Args(&[("issue", "duplicate_nucleum_tier")]),
    );
}

#[test]
fn a_tier_beside_fragment_is_refused_in_either_order() {
    for source in [
        "@ nucleum fragment laxus\nfunctio k() → vacuum { }\n",
        "@ nucleum laxus fragment\nfunctio k() → vacuum { }\n",
    ] {
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Args(&[("issue", "nucleum_tier_on_fragment")]),
        );
    }
}

#[test]
fn the_braced_form_takes_no_tier_field() {
    assert_parse_error_matches_la(
        "@ nucleum { laxus = verum }\nfunctio k() → vacuum { }\n",
        ParseExpectation::Args(&[("issue", "invalid_nucleum_field")]),
    );
}
