//! Unit tests for the HIR presentation JSON builder.
//!
//! Constructs `HirPresentation` values directly (the sidecar types are public
//! foundation model) and asserts the deterministic inspection JSON that
//! `presentation_json` produces. Covers every owner kind, the semantic
//! back-reference shapes, ordered trivia, structural ends, and the null
//! entry-anchor case.

use super::{annotation_json, diagnostic_error_json, presentation_json};
use crate::lexer::{Interner, Span, Symbol};

fn sample_interner(comment_text: &str) -> (Interner, Symbol) {
    let mut interner = Interner::new();
    let symbol = interner.intern_raw(comment_text);
    (interner, symbol)
}

fn span(start: u32, end: u32) -> Span {
    Span { start, end }
}

fn owner(
    id: u32,
    kind: radix_hir::HirTriviaOwnerKind,
    semantic: Option<radix_hir::HirOwnerRef>,
) -> radix_hir::HirTriviaOwner {
    radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(id),
        kind,
        semantic,
    }
}

#[test]
fn presentation_json_exposes_owners_attachments_and_ends() {
    let (interner, comment_symbol) = sample_interner("statement comment");

    let mut presentation = radix_hir::HirPresentation::empty();
    presentation.trivia = radix_hir::HirTriviaSidecar {
        owners: vec![
            owner(
                0,
                radix_hir::HirTriviaOwnerKind::Item,
                Some(radix_hir::HirOwnerRef::Hir(radix_hir::HirId(1))),
            ),
            owner(
                1,
                radix_hir::HirTriviaOwnerKind::Member,
                Some(radix_hir::HirOwnerRef::Def(radix_hir::DefId(5))),
            ),
            owner(2, radix_hir::HirTriviaOwnerKind::Entry, None),
            owner(3, radix_hir::HirTriviaOwnerKind::BlockEnd, None),
            owner(4, radix_hir::HirTriviaOwnerKind::ProgramEnd, None),
        ],
        attachments: vec![
            radix_hir::HirTriviaAttachment {
                anchor: radix_hir::HirSourceAnchorId(0),
                leading: vec![radix_hir::HirTrivia::CommentLine {
                    text: comment_symbol,
                    span: span(0, 7),
                }],
            },
            radix_hir::HirTriviaAttachment {
                anchor: radix_hir::HirSourceAnchorId(1),
                leading: vec![radix_hir::HirTrivia::Newline { span: span(7, 8) }],
            },
        ],
        block_ends: vec![radix_hir::HirBlockEnd {
            id: radix_hir::HirSourceAnchorId(3),
            span: span(30, 31),
        }],
        program_end: radix_hir::HirModuleEnd {
            id: radix_hir::HirSourceAnchorId(4),
            span: span(60, 60),
        },
        entry: radix_hir::HirEntryPresentation::Explicit {
            start_anchor: Some(radix_hir::HirSourceAnchorId(2)),
        },
        region: None,
    };

    let json = presentation_json(&presentation, &interner);

    // Owner records carry anchor, kind, and semantic back-reference.
    assert!(json.contains("\"owners\""), "missing owners array:\n{json}");
    assert!(
        json.contains("\"anchor\": 0"),
        "missing item owner anchor:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"Item\""),
        "missing item owner kind:\n{json}"
    );
    assert!(
        json.contains("\"semantic\": { \"hir\": 1 }"),
        "missing Hir owner ref:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"Member\""),
        "missing member owner kind:\n{json}"
    );
    assert!(
        json.contains("\"semantic\": { \"def\": 5 }"),
        "missing Def owner ref:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"Entry\""),
        "missing entry owner kind:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"BlockEnd\""),
        "missing block-end owner kind:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"ProgramEnd\""),
        "missing program-end owner kind:\n{json}"
    );

    // Attachments preserve ordered trivia with raw comment payload.
    assert!(
        json.contains("\"attachments\""),
        "missing attachments array:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"CommentLine\""),
        "missing CommentLine trivia:\n{json}"
    );
    assert!(
        json.contains("\"text\": \"statement comment\""),
        "missing raw comment text:\n{json}"
    );
    assert!(
        json.contains("\"kind\": \"Newline\""),
        "missing Newline trivia:\n{json}"
    );
    assert!(
        json.contains("\"span\": [0, 7]"),
        "missing comment span:\n{json}"
    );

    // Structural ends and entry anchor.
    assert!(
        json.contains("\"block_ends\""),
        "missing block_ends:\n{json}"
    );
    assert!(
        json.contains("\"anchor\": 3, \"span\": [30, 31]"),
        "missing block end anchor:\n{json}"
    );
    assert!(
        json.contains("\"program_end\""),
        "missing program_end:\n{json}"
    );
    assert!(
        json.contains("\"anchor\": 4, \"span\": [60, 60]"),
        "missing program end anchor:\n{json}"
    );
    assert!(
        json.contains("\"entry_start_anchor\": 2"),
        "missing entry start anchor:\n{json}"
    );
}

#[test]
fn presentation_json_emits_null_semantic_refs_and_null_entry_anchor() {
    let (interner, comment_symbol) = sample_interner("comment");

    let mut presentation = radix_hir::HirPresentation::empty();
    presentation.trivia.owners = vec![owner(0, radix_hir::HirTriviaOwnerKind::Statement, None)];
    presentation.trivia.attachments = vec![radix_hir::HirTriviaAttachment {
        anchor: radix_hir::HirSourceAnchorId(0),
        leading: vec![radix_hir::HirTrivia::CommentLine {
            text: comment_symbol,
            span: span(3, 10),
        }],
    }];
    presentation.trivia.program_end = radix_hir::HirModuleEnd {
        id: radix_hir::HirSourceAnchorId(1),
        span: span(11, 11),
    };

    let json = presentation_json(&presentation, &interner);

    assert!(
        json.contains("\"semantic\": null"),
        "expected null semantic ref:\n{json}"
    );
    assert!(
        json.contains("\"entry_start_anchor\": null"),
        "expected null entry anchor:\n{json}"
    );
    assert!(
        json.contains("\"block_ends\": []"),
        "expected empty block_ends array:\n{json}"
    );
}

#[test]
fn presentation_json_escapes_comment_payloads() {
    let (interner, comment_symbol) = sample_interner("quoted \" text \\ end");

    let mut presentation = radix_hir::HirPresentation::empty();
    presentation.trivia.attachments = vec![radix_hir::HirTriviaAttachment {
        anchor: radix_hir::HirSourceAnchorId(0),
        leading: vec![radix_hir::HirTrivia::CommentLine {
            text: comment_symbol,
            span: span(0, 0),
        }],
    }];
    presentation.trivia.program_end = radix_hir::HirModuleEnd {
        id: radix_hir::HirSourceAnchorId(1),
        span: span(0, 0),
    };

    let json = presentation_json(&presentation, &interner);

    assert!(
        json.contains(r#""text": "quoted \" text \\ end""#),
        "comment payload must be JSON-escaped:\n{json}"
    );
}

#[test]
fn annotation_json_reports_internal_kind() {
    use radix_syntax::AnnotationKind;

    let annotations = vec![crate::syntax::Annotation {
        kind: AnnotationKind::Internal,
        span: span(0, 9),
    }];
    let json = annotation_json(&annotations);
    assert!(json.contains("\"Interna\""), "missing Interna kind: {json}");
    assert!(json.contains("[0, 9]"), "missing Interna span: {json}");
}

#[test]
fn diagnostic_error_json_omits_empty_fixes_and_serializes_populated_fixes() {
    use crate::diagnostics::{Diagnostic, DiagnosticFix, FixApplicability, TextEdit};

    let plain = Diagnostic::warning("deprecated spelling").with_span(span(3, 6));
    let plain_json = diagnostic_error_json(&plain, span(0, 0));
    let plain_value: serde_json::Value =
        serde_json::from_str(&plain_json).expect("valid diagnostic JSON");
    assert_eq!(plain_value["message"], "deprecated spelling");
    assert_eq!(plain_value["span"], serde_json::json!([3, 6]));
    assert!(
        plain_value.get("fixes").is_none(),
        "empty fixes must be omitted: {plain_json}"
    );

    let fix = DiagnosticFix::new(
        FixApplicability::MachineApplicable,
        vec![TextEdit::new(span(3, 6), "batch \"ok\"")],
    );
    let with_fix = plain.with_fix(fix.clone());
    let fix_json = diagnostic_error_json(&with_fix, span(0, 0));
    let fix_value: serde_json::Value =
        serde_json::from_str(&fix_json).expect("valid diagnostic JSON with fixes");
    let decoded: Vec<DiagnosticFix> =
        serde_json::from_value(fix_value["fixes"].clone()).expect("fixes deserialize cleanly");
    assert_eq!(decoded, vec![fix]);
}
