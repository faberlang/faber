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
        descending: false,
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
        "incipit { sit intervallum<signatus> r ← 0 ‥ 3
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
            descending: false,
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
    let source = "fn probe(tensor<signed, [2]> a, signed n) → signed { return reduce via sum from a with exclusive n let x with i { return x + i } }\nmain {}";
    let admitted = [
        Target::HirC,
        Target::HirFaber,
        Target::HirFhir,
        Target::MirClif,
        Target::MirStepper,
    ];
    for target in [
        Target::HirRust,
        Target::HirGo,
        Target::HirPython,
        Target::HirTypeScript,
        Target::HirSwift,
        Target::MirClif,
        Target::MirStepper,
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
        let source =
            format!("fn probe(tensor<signed, [2]> a) → signed {{ return {head} }}\nmain {{}}");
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

#[test]
fn lockstep_invalid_step_precedes_static_mismatch_in_pipeline() {
    for source in [
        "incipit { itera ante 2 cum ante 3 cum ante 0 per 0 sit a cum b cum c { } }",
        "incipit { nota reducta via summa ante 2 cum ante 3 cum ante 0 per 0 sit a cum b cum c { redde a } }",
        "incipit { itera ante 2 cum ante 3 cum ante 0 per (1 - 1) sit a cum b cum c { } }",
        "incipit { varia signatus k ← 0
 itera ante 2 cum ante 3 cum ante 0 per k sit a cum b cum c { } }",
        "incipit { varia signatus k ← 0
 nota reducta via summa ante 2 cum ante 3 cum ante 0 per k sit a cum b cum c { redde a } }",
    ] {
        let result = crate::test_support::analyze_source_for_target_la(source, Target::MirClif);
        assert!(result.success(), "{:?}", result.diagnostics);
    }
    let result = crate::test_support::analyze_source_for_target_la(
        "incipit { itera ante 2 cum ante 3 cum ante 0 per 1 sit a cum b cum c { } }",
        Target::MirClif,
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
    );
}

#[test]
fn mixed_range_lengths_follow_written_direction() {
    for dynamic in [
        "functio walk(lista<signatus> xs, signatus n) → vacuum { itera ab n ‥ 0 cum xs sit i cum x { } }",
        "functio walk(lista<signatus> xs, signatus n) → vacuum { itera ex xs cum 0 ‥ n sit x cum i { } }",
    ] {
        for target in [Target::MirAmd, Target::MirMetal] {
            let result = crate::test_support::analyze_source_for_target_la(dynamic, target);
            assert!(
                result.diagnostics.iter().any(|error| error.diagnostic_id
                    == Some(DiagnosticId::ForLoopLockstepMixedSourceModes)),
                "{target:?}: {:?}",
                result.diagnostics
            );
            assert!(
                !result.diagnostics.iter().any(|error| error.diagnostic_id
                    == Some(DiagnosticId::ForLoopLockstepLengthUnproven)),
                "{target:?}: {:?}",
                result.diagnostics
            );
        }
        for target in [
            Target::MirClif,
            Target::MirStepper,
            Target::HirRust,
            Target::HirPython,
            Target::HirTypeScript,
            Target::HirSwift,
            Target::HirC,
        ] {
            let result = crate::test_support::analyze_source_for_target_la(dynamic, target);
            assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
        }
    }
    for target in [Target::MirClif, Target::MirStepper, Target::HirC] {
        for source in [
            "incipit { itera ex [1, 2, 3] cum 1 … 3 sit x cum i { } }",
            "incipit { itera ab 0 … 10 per 5 cum [1, 2, 3] sit i cum x { } }",
            "incipit { itera ex [1, 2, 3] cum -3 ‥ 0 sit x cum i { } }",
            "incipit { sit lista<signatus> xs ← [] itera ante -3 cum xs sit i cum x { } }",
        ] {
            let result = crate::test_support::analyze_source_for_target_la(source, target);
            assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
        }
        let result = crate::test_support::analyze_source_for_target_la(
            "incipit { itera ex [1, 2] cum 3 … 1 sit x cum i { } }",
            target,
        );
        let error = result
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .expect("E0924");
        let arg = |name| {
            error
                .args
                .iter()
                .find(|arg| arg.name == name)
                .unwrap()
                .value
                .as_str()
        };
        assert_eq!(arg("expected"), "2");
        assert_eq!(arg("actual"), "3");
        let empty_mismatch = crate::test_support::analyze_source_for_target_la(
            "incipit { itera usque -3 cum [1] sit i cum x { } }",
            target,
        );
        let error = empty_mismatch
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .expect("empty E0924");
        let arg = |name| {
            error
                .args
                .iter()
                .find(|arg| arg.name == name)
                .unwrap()
                .value
                .as_str()
        };
        assert_eq!(arg("expected"), "0");
        assert_eq!(arg("actual"), "1");
        let wide = crate::test_support::analyze_source_for_target_la(
            "incipit { itera ab 9223372036854775807 … -9223372036854775808 cum [1] sit i cum x { } }",
            target,
        );
        let error = wide
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .expect("full-width E0924");
        let arg = |name| {
            error
                .args
                .iter()
                .find(|arg| arg.name == name)
                .unwrap()
                .value
                .as_str()
        };
        assert_eq!(arg("expected"), "18446744073709551616");
        assert_eq!(arg("actual"), "1");
    }
}

#[test]
fn lockstep_written_direction_lengths_in_pipeline() {
    for (head, expected, actual) in [
        ("retro 0 ‥ 5 per 2 cum ante 2", "3", "2"),
        ("retro 0 … 0 cum ante 0", "1", "0"),
        ("retro 0 ‥ 0 cum ante 1", "0", "1"),
        ("retro 0 … -1 cum ante 1", "0", "1"),
        ("retro 0 ‥ 5 per 99 cum ante 2", "1", "2"),
        ("retro 0 … 5 per 2 cum ante 2", "3", "2"),
        ("ab 5 ‥ 2 cum ante 1", "0", "1"),
        ("ab 5 … 2 cum ante 1", "0", "1"),
        ("retro 2 ‥ 5 cum ante 1", "3", "1"),
        ("retro 2 … 5 cum ante 1", "4", "1"),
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
            .map(|a| (a.name, a.value.as_str()))
            .collect();
        assert_eq!(args, [("expected", expected), ("actual", actual)], "{head}");
    }
    for source in [
        "incipit { itera retro 0 … 10 per 5 cum ante 3 sit a cum b { } }",
        "incipit { itera retro 0 ‥ 3 cum ante 3 sit a cum b { } }",
        "incipit { itera ab 3 … 3 cum usque 0 sit a cum b { } }",
        "incipit { itera ante -1 cum ante 0 sit a cum b { } }",
        "functio t() → signatus { redde reducta via summa retro 0 … 10 per 5 cum ante 3 sit x cum y { redde x + y } }",
    ] {
        let result = crate::test_support::analyze_source_for_target_la(source, Target::MirClif);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
    }
    for source in [
        "incipit { itera ex [1, 2] cum [1, 2, 3] cum retro 0 ‥ 0 per 0 sit a cum b cum c { } }",
        "incipit { varia signatus k ← 0 itera ex [1, 2] cum [1, 2, 3] cum retro 0 ‥ 0 per k sit a cum b cum c { } }",
        "incipit { nota reducta via summa ante 2 cum ante 3 cum retro 0 ‥ 0 per 0 sit a cum b cum c { redde a } }",
    ] {
        let result = crate::test_support::analyze_source_for_target_la(source, Target::MirClif);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
    }
}

#[test]
fn wide_mixed_tensor_range_reductions() {
    for target in [Target::MirClif, Target::MirStepper] {
        for carrier in ["i128", "u64"] {
            for (head, expected, actual) in [
                (
                    format!("from a with exclusive (3 ↦ {carrier}) let x with i {{ return x }}"),
                    "2",
                    "3",
                ),
                (
                    format!("exclusive (3 ↦ {carrier}) with a let i with x {{ return x }}"),
                    "3",
                    "2",
                ),
            ] {
                let source = format!(
                    "fn probe(tensor<signed, [2]> a) → signed {{ return reduce via sum {head} }}\nmain {{}}"
                );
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
                    .find(|e| e.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
                    .unwrap_or_else(|| {
                        panic!("{target:?} {carrier} {head}: {:?}", result.diagnostics)
                    });
                let args: Vec<_> = error
                    .args
                    .iter()
                    .map(|a| (a.name, a.value.as_str()))
                    .collect();
                assert_eq!(args, [("expected", expected), ("actual", actual)]);
            }
        }
        for carrier in ["i128", "u64", "u128", "signed", "i64", "u32"] {
            for head in [
                "from a with exclusive n let x with i { return x }",
                "exclusive n with a let i with x { return x }",
                "from a with exclusive 2 with exclusive n let x with i with j { return x }",
                "from a with exclusive n step n let x with i { return x }",
            ] {
                let source = format!(
                    "fn probe(tensor<signed, [2]> a, {carrier} n) → signed {{ return reduce via sum {head} }}\nmain {{}}"
                );
                let mut config = crate::PassConfig::for_target(target);
                config.locale_pack = Some(
                    crate::locale::LocalePack::from_toml_path(
                        crate::locale::workspace_locale_pack_path("en"),
                    )
                    .unwrap(),
                );
                let result = crate::test_support::analyze_source_with_config(&source, config);
                if ["i128", "u64", "u128"].contains(&carrier) {
                    assert!(
                        result.diagnostics.iter().any(|e| e.diagnostic_id
                            == Some(DiagnosticId::ForLoopLockstepLengthUnproven)),
                        "{target:?} {carrier} {head}: {:?}",
                        result.diagnostics
                    );
                } else {
                    assert!(
                        result.success(),
                        "{target:?} {carrier} {head}: {:?}",
                        result.diagnostics
                    );
                }
            }
        }
    }
}

#[test]
fn descending_joined_reduction_lengths_follow_runtime_direction() {
    let source =
        include_str!("../../../../../corpus/behavior/reduction/joined-tensor-range-fold/main.fab");
    let config = || {
        let mut config = crate::PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    let source = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let result = crate::test_support::analyze_source_with_config(source, config());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|e| e.diagnostic_id == Some(DiagnosticId::TypeHasNoField)),
        "{:?}",
        result.diagnostics
    );
    for (head, expected, actual) in [
        ("from a with 3 … 1", "2", "3"),
        ("from 3 … 1 with a", "3", "2"),
        ("from a with 5 ‥ 1 step 2", "2", "2"),
    ] {
        let source = format!(
            "fn probe(tensor<signed, [2]> a) → signed {{ return reduce via sum {head} let x with i {{ return x + i }} }} main {{}}"
        );
        let result = crate::test_support::analyze_source_with_config(&source, config());
        if expected == actual {
            assert!(result.success(), "{head}: {:?}", result.diagnostics);
        } else {
            let error = result
                .diagnostics
                .iter()
                .find(|e| e.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
                .expect("E0924");
            let args: Vec<_> = error
                .args
                .iter()
                .map(|a| (a.name, a.value.as_str()))
                .collect();
            assert_eq!(args, [("expected", expected), ("actual", actual)]);
        }
    }
}

#[test]
fn committed_lane_range_written_direction_kernel_is_clean() {
    let case = include_str!(
        "../../../../../corpus/behavior/lockstep/lane-range-written-direction/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let mut config = crate::PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let source = format!("{}\nmain {{}}", source.split_once("\nmain {").unwrap().0);
    let result = crate::test_support::analyze_source_with_config(&source, config);
    assert!(result.success(), "{:?}", result.diagnostics);
}
