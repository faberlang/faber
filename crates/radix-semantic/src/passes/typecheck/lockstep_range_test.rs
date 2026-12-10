use super::*;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirId, HirRangeKind, HirUnOp};
use radix_target::Target;

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: Span::default(),
    }
}
fn integer(value: i64) -> HirExpression {
    let lit = expr(HirExpressionKind::Literal(HirLiteral::Int(
        value.unsigned_abs(),
    )));
    if value < 0 {
        expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(lit)))
    } else {
        lit
    }
}
fn range(
    end: HirExpression,
    implied_start: bool,
    kind: HirRangeKind,
    step: Option<i64>,
) -> HirExpression {
    expr(HirExpressionKind::Range {
        start: Box::new(integer(0)),
        end: Box::new(end),
        step: step.map(|n| Box::new(integer(n))),
        step_fact: if step.is_some() {
            radix_hir::HirRangeStepFact::Unknown
        } else {
            radix_hir::HirRangeStepFact::Absent
        },
        implied_start,
        kind,
    })
}
#[test]
fn range_lockstep_length_evidence_and_binder_types() {
    for (left, right, expected_id) in [
        (
            range(integer(4), true, HirRangeKind::Exclusive, None),
            range(integer(3), false, HirRangeKind::Inclusive, None),
            None,
        ),
        (
            range(integer(-3), true, HirRangeKind::Exclusive, None),
            range(integer(-3), false, HirRangeKind::Exclusive, None),
            Some(DiagnosticId::ForLoopLockstepLengthMismatch),
        ),
        (
            range(integer(3), true, HirRangeKind::Exclusive, None),
            range(integer(2), false, HirRangeKind::Exclusive, None),
            Some(DiagnosticId::ForLoopLockstepLengthMismatch),
        ),
        (
            range(integer(0), true, HirRangeKind::Inclusive, None),
            range(integer(1), true, HirRangeKind::Exclusive, None),
            None,
        ),
        (
            range(integer(-2), true, HirRangeKind::Inclusive, None),
            range(integer(0), true, HirRangeKind::Exclusive, None),
            None,
        ),
        (
            range(integer(5), true, HirRangeKind::Exclusive, Some(2)),
            range(integer(3), true, HirRangeKind::Exclusive, None),
            None,
        ),
        (
            range(
                expr(HirExpressionKind::Path(DefId(10))),
                true,
                HirRangeKind::Exclusive,
                None,
            ),
            range(integer(3), true, HirRangeKind::Exclusive, None),
            // A dynamic implied bound leaves the length unprovable, but a head
            // of only implied-zero ranges admits: the walk guards the companion
            // lengths at entry instead of refusing at compile time.
            None,
        ),
    ] {
        let resolver = crate::Resolver::new();
        let mut types = crate::TypeTable::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
        checker.push_scope();
        let number = checker.number_type();
        checker.insert_binding(DefId(10), number);
        let mut sources = [left, right];
        let mut body = HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr(HirExpressionKind::Path(DefId(2))))),
            Span::default(),
        );
        check_lockstep_expr(
            &mut checker,
            &mut sources,
            &[],
            &[(DefId(2), Symbol(0)), (DefId(3), Symbol(1))],
            false,
            0,
            false,
            false,
            None,
            None,
            &mut body,
            Span::default(),
        );
        assert_eq!(
            checker
                .errors
                .iter()
                .map(|e| e.diagnostic_id)
                .collect::<Vec<_>>(),
            expected_id.into_iter().map(Some).collect::<Vec<_>>(),
            "{:?}",
            checker.errors
        );
        assert_eq!(body.expr.as_ref().unwrap().ty, Some(number));
    }
}

#[test]
fn mixed_range_and_list_keeps_length_diagnostic() {
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut sources = [
        range(integer(3), true, HirRangeKind::Exclusive, None),
        expr(HirExpressionKind::Array(vec![
            HirArrayElement::Expr(integer(1)),
            HirArrayElement::Expr(integer(2)),
        ])),
    ];
    let mut body = HirBlock::simple(Vec::new(), None, Span::default());
    check_lockstep_expr(
        &mut checker,
        &mut sources,
        &[],
        &[(DefId(2), Symbol(0)), (DefId(3), Symbol(1))],
        false,
        0,
        false,
        false,
        None,
        None,
        &mut body,
        Span::default(),
    );
    assert!(
        checker
            .errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch)),
        "{:?}",
        checker.errors
    );
}

#[test]
fn interval_valued_collection_lockstep_remains_refused() {
    crate::test_support::assert_rejects_with_id_la(
        "incipit { sit intervallum<numerus> r ← 0 ‥ 3
 itera ex r cum r sit a cum b { } }",
        radix_diagnostics::DiagnosticId::ForLoopSourceNotIterable,
    );
}

#[test]
fn range_count_declines_invalid_steps_and_keeps_full_width_counts() {
    assert_eq!(
        range_length_wide(
            &range(integer(-3), true, HirRangeKind::Inclusive, Some(0)),
            &TypeTable::new()
        ),
        None
    );
    assert_eq!(
        range_length_wide(
            &range(integer(0), true, HirRangeKind::Exclusive, Some(-2)),
            &TypeTable::new()
        ),
        None
    );
    let huge = expr(HirExpressionKind::Literal(HirLiteral::Int(u64::MAX)));
    assert_eq!(
        range_length_wide(
            &range(huge, true, HirRangeKind::Inclusive, None),
            &TypeTable::new()
        ),
        Some(radix_types::Magnus::from_u128(u128::from(u64::MAX) + 1))
    );
}

#[test]
fn range_lockstep_length_large_step_and_descending_neighbor() {
    let max = || expr(HirExpressionKind::Literal(HirLiteral::Int(u64::MAX)));
    let make = |start, end| {
        expr(HirExpressionKind::Range {
            start: Box::new(start),
            end: Box::new(end),
            step: Some(Box::new(max())),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            implied_start: false,
            kind: HirRangeKind::Exclusive,
        })
    };
    assert_eq!(
        range_length_wide(&make(integer(0), max()), &TypeTable::new()),
        Some(radix_types::Magnus::one())
    );
    assert_eq!(
        range_length_wide(&make(max(), integer(0)), &TypeTable::new()),
        Some(radix_types::Magnus::one())
    );
}

#[test]
fn invalid_range_lockstep_sources_are_checked_without_spurious_length_errors() {
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut first = range(integer(3), true, HirRangeKind::Exclusive, None);
    let HirExpressionKind::Range { step, .. } = &mut first.kind else {
        unreachable!()
    };
    *step = Some(Box::new(expr(HirExpressionKind::Literal(
        HirLiteral::Bool(true),
    ))));
    let mut sources = [
        first,
        range(
            expr(HirExpressionKind::Literal(HirLiteral::Bool(false))),
            true,
            HirRangeKind::Exclusive,
            None,
        ),
    ];
    let mut body = HirBlock::simple(
        Vec::new(),
        Some(Box::new(expr(HirExpressionKind::Path(DefId(2))))),
        Span::default(),
    );
    check_lockstep_expr(
        &mut checker,
        &mut sources,
        &[],
        &[(DefId(2), Symbol(0)), (DefId(3), Symbol(1))],
        false,
        0,
        false,
        false,
        None,
        None,
        &mut body,
        Span::default(),
    );
    assert!(
        checker.errors.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011)),
        "{:?}",
        checker.errors
    );
    assert!(
        checker.errors.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired011)),
        "{:?}",
        checker.errors
    );
    assert!(
        !checker.errors.iter().any(|e| matches!(
            e.diagnostic_id,
            Some(
                DiagnosticId::ForLoopLockstepLengthUnproven
                    | DiagnosticId::ForLoopLockstepLengthMismatch
            )
        )),
        "{:?}",
        checker.errors
    );
    assert_eq!(body.expr.as_ref().unwrap().ty, Some(checker.number_type()));
}

#[test]
fn empty_range_lockstep_binder_arithmetic_interns_wide_type() {
    for arithmetic in [false, true] {
        let resolver = crate::Resolver::new();
        let mut types = crate::TypeTable::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
        let mut sources = [
            range(integer(-3), true, HirRangeKind::Exclusive, None),
            range(integer(-1), true, HirRangeKind::Inclusive, None),
        ];
        let left = expr(HirExpressionKind::Path(DefId(2)));
        let value = if arithmetic {
            expr(HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add,
                Box::new(left),
                Box::new(expr(HirExpressionKind::Path(DefId(3)))),
            ))
        } else {
            left
        };
        let mut body = HirBlock::simple(Vec::new(), Some(Box::new(value)), Span::default());
        check_lockstep_expr(
            &mut checker,
            &mut sources,
            &[],
            &[(DefId(2), Symbol(0)), (DefId(3), Symbol(1))],
            false,
            0,
            false,
            false,
            None,
            None,
            &mut body,
            Span::default(),
        );
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        assert_eq!(
            types.first_wide_int(),
            arithmetic.then_some(radix_types::NumericWidth::SignedBits(128)),
        );
    }
}

#[test]
fn lockstep_reports_exact_beyond_i128_counts_in_pipeline() {
    let huge = "(340282366920938463463374607431768211456 ↦ inf)";
    let count = "340282366920938463463374607431768211456";
    for (head, expected, actual) in [
        (format!("ante {huge} cum ante 3"), count, "3"),
        (format!("ante 3 cum ante {huge}"), "3", count),
        ("ab (-170141183460469231731687303715884105728 ↦ inf) … (170141183460469231731687303715884105727 ↦ inf) cum ante 1".to_owned(), count, "1"),
        (format!("ante {huge} per {huge} cum ante 2"), "1", "2"),
        (
            format!("ab {huge} … (0 ↦ inf) per 2 cum ante 3"),
            "170141183460469231731687303715884105729",
            "3",
        ),
    ] {
        let source = format!("incipit {{ itera {head} sit a cum b {{ }} }}");
        let result = crate::test_support::analyze_source_la(&source);
        let error = result
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .unwrap_or_else(|| panic!("{head}: {:?}", result.diagnostics));
        let args: Vec<_> = error
            .args
            .iter()
            .map(|arg| (arg.name, arg.value.as_str()))
            .collect();
        assert_eq!(args, [("expected", expected), ("actual", actual)]);
        assert_eq!(
            result.diagnostics.len(),
            1,
            "{head}: {:?}",
            result.diagnostics
        );
    }
    for head in [
        format!("ante {huge} cum ante {huge}"),
        format!("ante {huge} per {huge} cum ante 1"),
        "ante -2 cum ante 0".to_owned(),
    ] {
        let source = format!("incipit {{ itera {head} sit a cum b {{ }} }}");
        let result = crate::test_support::analyze_source_la(&source);
        assert!(result.success(), "{head}: {:?}", result.diagnostics);
    }
}

#[test]
fn lockstep_english_mixed_later_axis_reports_exact_large_count() {
    let source = "main { for from [1, 2] with [3, 4] with exclusive (340282366920938463463374607431768211456 ↦ inf) let a with b with c { } }";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    let error = result
        .diagnostics
        .iter()
        .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    let args: Vec<_> = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect();
    assert_eq!(
        args,
        [
            ("expected", "2"),
            ("actual", "340282366920938463463374607431768211456")
        ]
    );
    assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
}

/// A dynamic mixed tensor/range reduction is admitted where the target guards
/// its extents (C) and on the artifact targets, which carry the authored head
/// unchanged for the eventual target; other targets keep the named refusal.
#[test]
fn dynamic_mixed_tensor_range_reductions_are_guarded_or_refused_by_name() {
    let source = "fn probe(tensor<int, [2]> a, int n) → int { return reduce via sum from a with exclusive n let x with i { return x + i } }\nmain {}";
    let admitted = [Target::HirC, Target::HirFaber, Target::HirFhir];
    for target in [
        Target::HirRust,
        Target::HirGo,
        Target::HirPython,
        Target::HirTypeScript,
        Target::HirSwift,
        Target::MirClif,
        Target::HirC,
        Target::HirFaber,
        Target::HirFhir,
    ] {
        let mut config = crate::PassConfig::for_target(target);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = crate::test_support::analyze_source_with_config(source, config);
        let unproven = result
            .diagnostics
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthUnproven));
        if admitted.contains(&target) {
            assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
        } else {
            assert!(unproven, "{target:?}: {:?}", result.diagnostics);
        }
    }
}

/// Static unequal lengths in a mixed tensor/range reduction report `E0924` with
/// the authored `expected`/`actual` order on every target, artifact targets
/// included; an implied-zero range has length zero against a nonempty tensor.
#[test]
fn mixed_tensor_range_reduction_mismatch_reports_authored_lengths() {
    for (head, expected, actual) in [
        (
            "reduce via sum from a with exclusive 3 let x with i { return x + i }",
            "2",
            "3",
        ),
        (
            "reduce via sum exclusive 3 with a let i with x { return i + x }",
            "3",
            "2",
        ),
        (
            "reduce via sum exclusive 0 with a let i with x { return i + x }",
            "0",
            "2",
        ),
        (
            "reduce via sum from a with inclusive -1 let x with i { return x + i }",
            "2",
            "0",
        ),
    ] {
        let source = format!("fn probe(tensor<int, [2]> a) → int {{ return {head} }}\nmain {{}}");
        for target in [
            Target::HirRust,
            Target::HirC,
            Target::HirFaber,
            Target::HirFhir,
        ] {
            let mut config = crate::PassConfig::for_target(target);
            config.locale_pack = Some(
                crate::locale::LocalePack::from_toml_path(
                    crate::locale::workspace_locale_pack_path("en"),
                )
                .unwrap(),
            );
            let result = crate::test_support::analyze_source_with_config(&source, config);
            let error = result
                .diagnostics
                .iter()
                .find(|error| {
                    error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch)
                })
                .unwrap_or_else(|| panic!("{target:?} {head}: {:?}", result.diagnostics));
            let args: Vec<_> = error
                .args
                .iter()
                .map(|arg| (arg.name, arg.value.as_str()))
                .collect();
            assert_eq!(
                args,
                [("expected", expected), ("actual", actual)],
                "{target:?} {head}"
            );
            assert!(!result.success(), "{target:?} {head}");
        }
    }
}
