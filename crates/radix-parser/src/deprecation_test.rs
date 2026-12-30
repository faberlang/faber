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
            "fixum signatus x ← a · b",
            DiagnosticId::DotGlyphRetired,
            "⋅",
        ),
        (
            "fixum signatus x ← a ⤒ b",
            DiagnosticId::ExtremaGlyphRetired,
            "⊔",
        ),
        (
            "fixum signatus x ← a ⤓ b",
            DiagnosticId::ExtremaGlyphRetired,
            "⊓",
        ),
        (
            "fixum signatus x ← aᵀ",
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
        "fixum signatus x ← a · b",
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
        "fixum signatus x ← a · b",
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

#[test]
fn hyginus_sunsets_output_statements_read_line_binding_markers_and_kernel_annotation_heads() {
    use radix_syntax::{ExprKind, StmtKind};

    let parse_in = |source: &str, edition: Edition| {
        let lexed = lex_with_options(source, None, LexOptions { edition });
        parse_with_options(
            lexed,
            ParseOptions {
                edition,
                ..ParseOptions::default()
            },
        )
    };

    // 1. Output statements (`scribe "salve"`): accepted in Balbus as StmtKind::Output,
    //    hard-removed as a statement form in Hyginus (multi-arg `scribe "a", "b"` fails parsing,
    //    and single-arg `scribe "salve"` never parses as `StmtKind::Output`).
    let out_balbus = parse_in("incipit {\n    scribe \"salve\"\n}\n", Edition::Balbus);
    assert!(out_balbus.errors.is_empty(), "{:?}", out_balbus.errors);
    let balbus_prog = out_balbus.program.as_ref().expect("balbus parses");
    let StmtKind::Entry(balbus_entry) = &balbus_prog.statements[0].kind else {
        panic!("expected entry stmt");
    };
    let radix_syntax::IfBody::Block(balbus_block) = &balbus_entry.body else {
        panic!("expected block body");
    };
    assert!(matches!(
        balbus_block.statements[0].kind,
        StmtKind::Output(_)
    ));

    let out_hyginus = parse_in("incipit {\n    scribe \"salve\"\n}\n", Edition::Hyginus);
    if let Some(prog) = &out_hyginus.program
        && let Some(StmtKind::Entry(entry)) = prog.statements.first().map(|s| &s.kind)
        && let radix_syntax::IfBody::Block(block) = &entry.body
    {
        assert!(
            !block
                .statements
                .iter()
                .any(|s| matches!(s.kind, StmtKind::Output(_))),
            "output statements must not parse as StmtKind::Output in hyginus"
        );
    }
    let out_multi_hyginus = parse_in("incipit {\n    scribe \"a\", \"b\"\n}\n", Edition::Hyginus);
    assert!(
        !out_multi_hyginus.errors.is_empty(),
        "multi-arg output statement must fail parsing in hyginus"
    );
    // Call form `scribe("salve")` remains an ordinary call expression in Hyginus.
    let call_hyginus = parse_in("incipit {\n    scribe(\"salve\")\n}\n", Edition::Hyginus);
    assert!(call_hyginus.errors.is_empty(), "{:?}", call_hyginus.errors);

    // 2. Line input (`lineam` / `read line`): accepted in Balbus as `ExprKind::Read { is_line: true }`,
    //    hard-removed in Hyginus (bare `lege` remains).
    let read_balbus = parse_in("incipit {\n    sit textus s ← lineam\n}\n", Edition::Balbus);
    assert!(read_balbus.errors.is_empty(), "{:?}", read_balbus.errors);
    let read_balbus_prog = read_balbus.program.as_ref().expect("balbus parses");
    let StmtKind::Entry(read_balbus_entry) = &read_balbus_prog.statements[0].kind else {
        panic!("expected entry stmt");
    };
    let radix_syntax::IfBody::Block(read_balbus_block) = &read_balbus_entry.body else {
        panic!("expected block body");
    };
    let StmtKind::Var(read_balbus_var) = &read_balbus_block.statements[0].kind else {
        panic!("expected var stmt");
    };
    assert!(matches!(
        read_balbus_var.init.as_deref().map(|e| &e.kind),
        Some(ExprKind::Read(read)) if read.is_line
    ));

    let read_hyginus = parse_in(
        "incipit {\n    sit textus s ← lineam\n}\n",
        Edition::Hyginus,
    );
    if let Some(prog) = &read_hyginus.program
        && let Some(StmtKind::Entry(entry)) = prog.statements.first().map(|s| &s.kind)
        && let radix_syntax::IfBody::Block(block) = &entry.body
        && let Some(StmtKind::Var(var)) = block.statements.first().map(|s| &s.kind)
    {
        assert!(
            !matches!(
                var.init.as_deref().map(|e| &e.kind),
                Some(ExprKind::Read(_))
            ),
            "`lineam` must not parse as ExprKind::Read in hyginus"
        );
    }

    let paired_hyginus = parse_in("sit _ x ← lege lineam", Edition::Hyginus);
    assert!(
        paired_hyginus.errors.is_empty(),
        "{:?}",
        paired_hyginus.errors
    );
    let program = paired_hyginus.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 2);
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable");
    };
    assert!(
        matches!(var.init.as_deref().map(|e| &e.kind), Some(ExprKind::Read(read)) if !read.is_line)
    );
    assert!(matches!(program.statements[1].kind, StmtKind::Expr(_)));

    // 3. `binding_marker_moved_to_value` recognizer: fires in Balbus, purged in Hyginus.
    let marker_balbus = parse_in(
        "incipit {\n    varia copy signatus x ← 1\n}\n",
        Edition::Balbus,
    );
    assert!(
        marker_balbus
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::BindingMarkerMovedToValue)),
        "Balbus should report BindingMarkerMovedToValue: {:?}",
        marker_balbus.errors
    );
    let marker_hyginus = parse_in(
        "incipit {\n    varia copy signatus x ← 1\n}\n",
        Edition::Hyginus,
    );
    assert!(
        !marker_hyginus
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::BindingMarkerMovedToValue)),
        "Hyginus must purge BindingMarkerMovedToValue recognizer: {:?}",
        marker_hyginus.errors
    );
    assert!(
        !marker_hyginus.errors.is_empty(),
        "Hyginus must still reject binding-side marker as ordinary syntax error"
    );

    // 4. `@ nucleum functio` head: accepted in Balbus, retired in Hyginus (keyword head accepted).
    let kern_ann_balbus = parse_in("@ nucleum\nfunctio k() → vacuum {}\n", Edition::Balbus);
    assert!(
        kern_ann_balbus.errors.is_empty(),
        "{:?}",
        kern_ann_balbus.errors
    );
    let kern_ann_hyginus = parse_in("@ nucleum\nfunctio k() → vacuum {}\n", Edition::Hyginus);
    assert!(
        kern_ann_hyginus
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::KernelAnnotationHeadRetired)),
        "Hyginus must retire `@ nucleum functio`: {:?}",
        kern_ann_hyginus.errors
    );
    let kern_head_hyginus = parse_in("nucleum k() → vacuum {}\n", Edition::Hyginus);
    assert!(
        kern_head_hyginus.errors.is_empty(),
        "{:?}",
        kern_head_hyginus.errors
    );
}

#[test]
fn indexed_error_dedup_survives_reparse_and_rollback() {
    let source = (0..80).map(|_| "a < b").collect::<Vec<_>>().join(" + ");
    let lexed = lex_with_options(
        &source,
        None,
        LexOptions {
            edition: Edition::Balbus,
        },
    );
    assert!(lexed.errors.is_empty());
    let mut parser = Parser::new(lexed.tokens, lexed.interner, ParseOptions::default());
    let start = parser.checkpoint();
    parser.parse_expression().unwrap();
    let id = DiagnosticId::ComparisonAsciiRetired;
    let first: Vec<_> = parser
        .errors
        .iter()
        .filter(|e| e.diagnostic_id == Some(id))
        .map(|e| e.span)
        .collect();
    assert_eq!(first.len(), 80);
    // Reparse while retaining diagnostics: the existing entries suppress duplicates.
    parser.pos = start.0;
    parser.sync_non_trivia_cursor();
    parser.parse_expression().unwrap();
    assert_eq!(
        parser
            .errors
            .iter()
            .filter(|e| e.diagnostic_id == Some(id))
            .count(),
        80
    );
    // A discarded alternative must remove its indexed entries as well as its errors.
    parser.restore(start);
    parser.parse_expression().unwrap();
    let second: Vec<_> = parser
        .errors
        .iter()
        .filter(|e| e.diagnostic_id == Some(id))
        .map(|e| e.span)
        .collect();
    assert_eq!(first, second);
}

#[test]
fn indexed_spelling_dedup_survives_reparse_and_rollback() {
    let source = vec!["signatus"; 80].join(" ");
    let lexed = lex_with_options(
        &source,
        None,
        LexOptions {
            edition: Edition::Balbus,
        },
    );
    assert!(lexed.errors.is_empty());
    let mut parser = Parser::new(lexed.tokens, lexed.interner, ParseOptions::default());
    parser
        .reader_type_latin_keys
        .insert("signatus".into(), "signatus".into());
    parser.reader_deprecated_types.insert(
        "signatus".into(),
        radix_lexer::DeprecatedSpellingEntry {
            key: "signatus".into(),
            replacement: "integer".into(),
            retired: Some(Edition::Hyginus),
        },
    );
    let start = parser.checkpoint();
    for _ in 0..80 {
        parser.parse_type().unwrap();
    }
    let first = parser.deprecated_spellings.clone();
    assert_eq!(first.len(), 80);
    for (i, spelling) in first.iter().enumerate() {
        assert_eq!(spelling.kind, radix_lexer::DeprecatedSpellingUseKind::Type);
        assert_eq!(spelling.alias, "signatus");
        assert_eq!(spelling.key, "signatus");
        assert_eq!(spelling.replacement, "integer");
        assert_eq!(spelling.retired, Some(Edition::Hyginus));
        assert_eq!(spelling.span.start as usize, i * 9);
    }
    parser.pos = start.0;
    parser.sync_non_trivia_cursor();
    for _ in 0..80 {
        parser.parse_type().unwrap();
    }
    assert_eq!(parser.deprecated_spellings, first);
    parser.restore(start);
    for _ in 0..80 {
        parser.parse_type().unwrap();
    }
    assert_eq!(parser.deprecated_spellings, first);
}

#[test]
fn indexed_syntax_deprecation_dedup_survives_reparse_and_rollback() {
    let soft_spec = DeprecationSpec {
        diagnostic: DiagnosticId::DotGlyphRetired,
        category: DeprecationCategory::Syntax,
        since: "1.28",
        retired: Some(Edition::Hyginus),
        purged: None,
        migration: None,
    };
    let lexed = lex_with_options(
        "fixum x ← 1",
        None,
        LexOptions {
            edition: Edition::Balbus,
        },
    );
    let mut parser = Parser::new(
        lexed.tokens,
        lexed.interner,
        ParseOptions {
            edition: Edition::Balbus,
            ..ParseOptions::default()
        },
    );
    let emit_soft = |parser: &mut Parser, span: Span| {
        parser.evaluate_syntax_deprecation(
            DiagnosticId::DotGlyphRetired,
            ParseErrorKind::ExpressionInvalid,
            span,
            &[("glyph", "·"), ("replacement", "⋅")],
            Some(DiagnosticFix::single(
                FixApplicability::MachineApplicable,
                span,
                "⋅".to_owned(),
            )),
            Some(&soft_spec),
        )
    };

    let start = parser.checkpoint();
    for (label, target) in [("N", 100usize), ("2N", 200usize)] {
        for i in parser.syntax_deprecations.len()..target {
            let span = Span::new((i * 4) as u32, (i * 4 + 2) as u32);
            assert_eq!(
                emit_soft(&mut parser, span),
                SyntaxLifecycleOutcome::SoftDeprecated
            );
        }
        assert_eq!(parser.syntax_deprecations.len(), target, "{label}");
        assert!(parser.errors.is_empty(), "{label}");
        // Re-evaluating every existing span suppresses duplicates and leaves order/fixes intact.
        let before: Vec<_> = parser
            .syntax_deprecations
            .iter()
            .map(|e| (e.span, e.diagnostic_id, e.fixes.clone()))
            .collect();
        for i in 0..target {
            let span = Span::new((i * 4) as u32, (i * 4 + 2) as u32);
            assert_eq!(
                emit_soft(&mut parser, span),
                SyntaxLifecycleOutcome::SoftDeprecated
            );
        }
        assert_eq!(parser.syntax_deprecation_index.len(), target, "{label}");
        assert_eq!(parser.syntax_deprecation_indexed_len, target, "{label}");
        let after: Vec<_> = parser
            .syntax_deprecations
            .iter()
            .map(|e| (e.span, e.diagnostic_id, e.fixes.clone()))
            .collect();
        assert_eq!(before, after, "{label}");
    }

    // Speculative rollback drops both newly indexed entries and unindexed direct pushes
    // without leaving stale suppression behind.
    let mid = parser.checkpoint();
    let rollback_span = Span::new(2000, 2002);
    assert_eq!(
        emit_soft(&mut parser, rollback_span),
        SyntaxLifecycleOutcome::SoftDeprecated
    );
    let direct_unindexed = Span::new(2010, 2012);
    parser.syntax_deprecations.push(ParseError::from_id(
        DiagnosticId::UnindentedPostfixContinuation,
        ParseErrorKind::ExpressionInvalid,
        direct_unindexed,
    ));
    assert_eq!(parser.syntax_deprecations.len(), 202);
    assert!(parser.has_syntax_deprecation(
        direct_unindexed,
        DiagnosticId::UnindentedPostfixContinuation
    ));
    // Direct duplicate of an already-indexed span must not evict the earlier index entry.
    let existing_span = Span::new(0, 2);
    let dup_mark = parser.checkpoint();
    parser.syntax_deprecations.push(ParseError::from_id(
        DiagnosticId::DotGlyphRetired,
        ParseErrorKind::ExpressionInvalid,
        existing_span,
    ));
    assert!(parser.has_syntax_deprecation(existing_span, DiagnosticId::DotGlyphRetired));
    parser.restore(dup_mark);
    assert!(parser.has_syntax_deprecation(existing_span, DiagnosticId::DotGlyphRetired));
    // Direct push followed by immediate evaluate_syntax_deprecation deduplicates lazily.
    let direct_soft_span = Span::new(2020, 2022);
    parser.syntax_deprecations.push(ParseError::from_id(
        DiagnosticId::DotGlyphRetired,
        ParseErrorKind::ExpressionInvalid,
        direct_soft_span,
    ));
    assert_eq!(
        emit_soft(&mut parser, direct_soft_span),
        SyntaxLifecycleOutcome::SoftDeprecated
    );
    assert_eq!(
        parser
            .syntax_deprecations
            .iter()
            .filter(|e| e.span == direct_soft_span)
            .count(),
        1
    );

    // Direct push truncated before ever being indexed is also safe.
    let pre_unindexed = parser.checkpoint();
    parser.syntax_deprecations.push(ParseError::from_id(
        DiagnosticId::UnindentedPostfixContinuation,
        ParseErrorKind::ExpressionInvalid,
        Span::new(2030, 2032),
    ));
    parser.restore(pre_unindexed);

    parser.restore(mid);
    assert_eq!(parser.syntax_deprecations.len(), 200);
    assert_eq!(parser.syntax_deprecation_index.len(), 200);
    assert_eq!(parser.syntax_deprecation_indexed_len, 200);
    assert!(!parser.has_syntax_deprecation(rollback_span, DiagnosticId::DotGlyphRetired));
    assert!(!parser.has_syntax_deprecation(
        direct_unindexed,
        DiagnosticId::UnindentedPostfixContinuation
    ));
    assert!(!parser.has_syntax_deprecation(direct_soft_span, DiagnosticId::DotGlyphRetired));
    assert_eq!(
        emit_soft(&mut parser, rollback_span),
        SyntaxLifecycleOutcome::SoftDeprecated
    );
    assert_eq!(parser.syntax_deprecations.len(), 201);
    assert_eq!(parser.syntax_deprecations[200].span, rollback_span);
    assert_eq!(parser.syntax_deprecations[200].fixes.len(), 1);

    parser.restore(start);
    assert!(parser.syntax_deprecations.is_empty());
    assert!(parser.syntax_deprecation_index.is_empty());
    assert_eq!(parser.syntax_deprecation_indexed_len, 0);

    // Taking advisories clears the index state cleanly.
    assert_eq!(
        emit_soft(&mut parser, rollback_span),
        SyntaxLifecycleOutcome::SoftDeprecated
    );
    assert!(parser.has_syntax_deprecation(rollback_span, DiagnosticId::DotGlyphRetired));
    let taken = parser.take_syntax_deprecations();
    assert_eq!(taken.len(), 1);
    assert!(parser.syntax_deprecations.is_empty());
    assert!(parser.syntax_deprecation_index.is_empty());
    assert_eq!(parser.syntax_deprecation_indexed_len, 0);
}
