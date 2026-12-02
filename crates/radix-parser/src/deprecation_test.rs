use super::*;
use crate::{ParseOptions, parse_with_options};
use radix_diagnostics::{DeprecationCategory, Edition};
use radix_lexer::{LexOptions, lex_with_options};

#[test]
fn evaluate_deprecation_spec_tracks_soft_retired_and_purged_horizons() {
    let spec_soft_then_retired = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Syntax,
        since: "1.28",
        retired: Some(Edition::Hyginus),
        purged: None,
        migration: None,
    };
    assert_eq!(
        evaluate_deprecation_spec(Edition::Balbus, &spec_soft_then_retired),
        SyntaxLifecycleOutcome::SoftDeprecated
    );
    assert_eq!(
        evaluate_deprecation_spec(Edition::Hyginus, &spec_soft_then_retired),
        SyntaxLifecycleOutcome::RetiredTombstone
    );

    let spec_retired_then_purged = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Syntax,
        since: "1.20",
        retired: Some(Edition::Balbus),
        purged: Some(Edition::Hyginus),
        migration: None,
    };
    assert_eq!(
        evaluate_deprecation_spec(Edition::Balbus, &spec_retired_then_purged),
        SyntaxLifecycleOutcome::RetiredTombstone
    );
    assert_eq!(
        evaluate_deprecation_spec(Edition::Hyginus, &spec_retired_then_purged),
        SyntaxLifecycleOutcome::Purged
    );
}

#[test]
fn retired_glyph_tombstones_recover_and_attach_machine_applicable_fixes() {
    let cases = [
        (
            "fixum numerus x ← a · b",
            DiagnosticId::DotGlyphRetired,
            "⋅",
        ),
        (
            "fixum numerus x ← a ⤒ b",
            DiagnosticId::ExtremaGlyphRetired,
            "⊔",
        ),
        (
            "fixum numerus x ← a ⤓ b",
            DiagnosticId::ExtremaGlyphRetired,
            "⊓",
        ),
        (
            "fixum numerus x ← aᵀ",
            DiagnosticId::TransposeGlyphRetired,
            "⊺",
        ),
        (
            "fixum bivalens x ← a ≠ b",
            DiagnosticId::NeqGlyphRetired,
            "≢",
        ),
        (
            "fixum bivalens x ← a ≤ b",
            DiagnosticId::OrderingGlyphRetired,
            "≼",
        ),
        (
            "fixum bivalens x ← a ≥ b",
            DiagnosticId::OrderingGlyphRetired,
            "≽",
        ),
    ];

    for (source, expected_id, expected_replacement) in cases {
        let lexed = lex_with_options(
            source,
            None,
            LexOptions {
                edition: Edition::Balbus,
            },
        );
        assert!(lexed.errors.is_empty(), "{source}: {:?}", lexed.errors);
        let parsed = parse_with_options(
            lexed,
            ParseOptions {
                edition: Edition::Balbus,
                ..ParseOptions::default()
            },
        );
        assert!(
            parsed.program.is_some(),
            "{source}: retired glyph should recover cleanly"
        );
        let err = parsed
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(expected_id))
            .unwrap_or_else(|| {
                panic!(
                    "{source}: expected {expected_id:?}, got {:?}",
                    parsed.errors
                )
            });
        assert_eq!(
            err.fixes.len(),
            1,
            "{source}: expected MachineApplicable fix on tombstone"
        );
        assert_eq!(
            err.fixes[0].applicability,
            FixApplicability::MachineApplicable
        );
        assert_eq!(err.fixes[0].edits[0].replacement, expected_replacement);
    }
}

#[test]
fn parser_evaluate_syntax_deprecation_separates_soft_advisory_from_tombstone_and_purge() {
    let soft_to_retired = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Syntax,
        since: "1.28",
        retired: Some(Edition::Hyginus),
        purged: None,
        migration: None,
    };

    // Pre-retirement in Balbus: soft advisory recorded, parser.errors remains empty.
    let lexed_balbus = lex_with_options(
        "fixum x ← 1",
        None,
        LexOptions {
            edition: Edition::Balbus,
        },
    );
    let mut parser_balbus = Parser::new(
        lexed_balbus.tokens,
        lexed_balbus.interner,
        ParseOptions {
            edition: Edition::Balbus,
            ..ParseOptions::default()
        },
    );
    let outcome = parser_balbus.evaluate_syntax_deprecation(
        DiagnosticId::DotGlyphRetired,
        ParseErrorKind::ExpressionInvalid,
        Span::new(0, 5),
        &[("glyph", "·"), ("replacement", "⋅")],
        Some(DiagnosticFix::single(
            FixApplicability::MachineApplicable,
            Span::new(0, 5),
            "⋅".to_owned(),
        )),
        Some(&soft_to_retired),
    );
    assert_eq!(outcome, SyntaxLifecycleOutcome::SoftDeprecated);
    assert!(parser_balbus.errors.is_empty());
    assert_eq!(parser_balbus.syntax_deprecations.len(), 1);
    assert_eq!(parser_balbus.syntax_deprecations[0].fixes.len(), 1);

    // At retirement in Hyginus: hard Error tombstone recorded, syntax_deprecations stays empty.
    let lexed_hyginus = lex_with_options(
        "fixum x ← 1",
        None,
        LexOptions {
            edition: Edition::Hyginus,
        },
    );
    let mut parser_hyginus = Parser::new(
        lexed_hyginus.tokens,
        lexed_hyginus.interner,
        ParseOptions {
            edition: Edition::Hyginus,
            ..ParseOptions::default()
        },
    );
    let outcome_hyg = parser_hyginus.evaluate_syntax_deprecation(
        DiagnosticId::DotGlyphRetired,
        ParseErrorKind::ExpressionInvalid,
        Span::new(0, 5),
        &[("glyph", "·"), ("replacement", "⋅")],
        Some(DiagnosticFix::single(
            FixApplicability::MachineApplicable,
            Span::new(0, 5),
            "⋅".to_owned(),
        )),
        Some(&soft_to_retired),
    );
    assert_eq!(outcome_hyg, SyntaxLifecycleOutcome::RetiredTombstone);
    assert_eq!(parser_hyginus.errors.len(), 1);
    assert!(parser_hyginus.syntax_deprecations.is_empty());

    // At purge horizon in Hyginus: neither tombstone error nor soft advisory is recorded.
    let retired_to_purged = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Syntax,
        since: "1.20",
        retired: Some(Edition::Balbus),
        purged: Some(Edition::Hyginus),
        migration: None,
    };
    let lexed_purged = lex_with_options(
        "fixum x ← 1",
        None,
        LexOptions {
            edition: Edition::Hyginus,
        },
    );
    let mut parser_purged = Parser::new(
        lexed_purged.tokens,
        lexed_purged.interner,
        ParseOptions {
            edition: Edition::Hyginus,
            ..ParseOptions::default()
        },
    );
    let outcome_purged = parser_purged.evaluate_syntax_deprecation(
        DiagnosticId::DotGlyphRetired,
        ParseErrorKind::ExpressionInvalid,
        Span::new(0, 5),
        &[("glyph", "·"), ("replacement", "⋅")],
        None,
        Some(&retired_to_purged),
    );
    assert_eq!(outcome_purged, SyntaxLifecycleOutcome::Purged);
    assert!(parser_purged.errors.is_empty());
    assert!(parser_purged.syntax_deprecations.is_empty());
}

#[test]
fn purged_tombstone_is_refused_without_recovery_at_parser_boundary() {
    use radix_syntax::{BinOp, ExprKind, StmtKind};

    let purged_at_hyginus = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Glyph,
        since: "1.20",
        retired: Some(Edition::Balbus),
        purged: Some(Edition::Hyginus),
        migration: None,
    };

    // Before purge (Balbus): retired glyph tombstone recovers into `BinOp::Dot` and emits `DotGlyphRetired`.
    let lexed_balbus = lex_with_options(
        "fixum numerus x ← a · b",
        None,
        LexOptions {
            edition: Edition::Balbus,
        },
    );
    let mut parser_balbus = Parser::new(
        lexed_balbus.tokens,
        lexed_balbus.interner,
        ParseOptions {
            edition: Edition::Balbus,
            ..ParseOptions::default()
        },
    );
    parser_balbus.test_deprecation_override = Some(purged_at_hyginus);
    let parsed_balbus = parser_balbus.parse_program();
    assert!(
        parsed_balbus
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::DotGlyphRetired)),
        "expected DotGlyphRetired tombstone in Balbus, got {:?}",
        parsed_balbus.errors
    );
    let balbus_prog = parsed_balbus
        .program
        .as_ref()
        .expect("Balbus recovers DotGlyphRetired");
    let StmtKind::Var(var_balbus) = &balbus_prog.statements[0].kind else {
        panic!("expected var decl in Balbus");
    };
    assert!(
        matches!(
            var_balbus.init.as_deref().map(|e| &e.kind),
            Some(ExprKind::Binary(bin)) if bin.op == BinOp::Dot
        ),
        "expected Balbus tombstone recovery to produce BinOp::Dot"
    );

    // At purge horizon (Hyginus): tombstone is refused — no DotGlyphRetired diagnostic,
    // no BinOp::Dot recovery, and the unconsumed token produces an ordinary syntax error.
    let lexed_hyginus = lex_with_options(
        "fixum numerus x ← a · b",
        None,
        LexOptions {
            edition: Edition::Hyginus,
        },
    );
    let mut parser_hyginus = Parser::new(
        lexed_hyginus.tokens,
        lexed_hyginus.interner,
        ParseOptions {
            edition: Edition::Hyginus,
            ..ParseOptions::default()
        },
    );
    parser_hyginus.test_deprecation_override = Some(purged_at_hyginus);
    let parsed_hyginus = parser_hyginus.parse_program();
    assert!(
        !parsed_hyginus
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::DotGlyphRetired)),
        "purged tombstone must not emit DotGlyphRetired: {:?}",
        parsed_hyginus.errors
    );
    assert!(parsed_hyginus.syntax_deprecations.is_empty());
    assert!(
        !parsed_hyginus.errors.is_empty(),
        "purged glyph token must trigger an ordinary syntax error"
    );
    if let Some(prog) = &parsed_hyginus.program
        && let Some(StmtKind::Var(var_hyg)) = prog.statements.first().map(|s| &s.kind)
    {
        assert!(
            !matches!(
                var_hyg.init.as_deref().map(|e| &e.kind),
                Some(ExprKind::Binary(bin)) if bin.op == BinOp::Dot
            ),
            "purged tombstone must not recover as BinOp::Dot"
        );
    }
}

#[test]
fn no_live_deprecation_spec_exceeds_purge_horizon() {
    for spec in radix_diagnostics::DEPRECATION_SPECS {
        assert!(
            spec.purged.is_none_or(|purged| Edition::LATEST < purged),
            "DeprecationSpec for {:?} reached its purge edition {:?} <= {:?} and must be deleted",
            spec.diagnostic,
            spec.purged,
            Edition::LATEST,
        );
    }
}
