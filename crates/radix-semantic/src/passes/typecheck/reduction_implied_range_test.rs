use super::*;
use radix_hir::{HirBinOp, HirId, HirLiteral, HirRangeKind, HirUnOp};

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: radix_lexer::Span::default(),
    }
}

fn range(end: i64, kind: HirRangeKind, implied_start: bool) -> HirExpression {
    fn integer(n: i64) -> HirExpression {
        let lit = expr(HirExpressionKind::Literal(HirLiteral::Int(
            n.unsigned_abs(),
        )));
        if n < 0 {
            expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(lit)))
        } else {
            lit
        }
    }
    expr(HirExpressionKind::Range {
        descending: false,
        start: Box::new(integer(0)),
        end: Box::new(integer(end)),
        step: None,
        step_fact: radix_hir::HirRangeStepFact::Absent,
        kind,
        implied_start,
    })
}

#[test]
fn implied_range_nonempty_proof() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        assert!(!range_proven_nonempty(&range(-3, kind, true)));
        assert!(range_proven_nonempty(&range(-3, kind, false)));
        assert!(range_proven_nonempty(&range(3, kind, true)));
    }
    assert!(!range_proven_nonempty(&range(
        0,
        HirRangeKind::Exclusive,
        true
    )));
    assert!(range_proven_nonempty(&range(
        0,
        HirRangeKind::Inclusive,
        true
    )));
}

#[test]
fn countdown_extrema_admission_controls_nullable_result() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
    for op in ["maxima", "minima"] {
        for head in ["retro 0 ‥ 0", "retro 0 ‥ -1", "retro 0 … -1", "retro 5 ‥ 2"] {
            assert_rejects_with_id_la(
                &format!("incipit {{ sit signatus x ← reducta via {op} {head} }}"),
                radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
            );
        }
        for head in ["retro 0 ‥ 1", "retro 0 … 0", "retro 1 … 7"] {
            let _ = analyze_ok_la(&format!(
                "incipit {{ sit signatus x ← reducta via {op} {head} }}"
            ));
        }
        // An invalid step must not establish nonemptiness.
        assert_rejects_with_id_la(
            &format!("incipit {{ sit signatus x ← reducta via {op} retro 0 ‥ 3 per 0 }}"),
            radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
        );
    }
}

#[test]
fn implied_range_direct_step_validation_is_deferred() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
    for step in ["0", "-2"] {
        for head in ["ante", "usque"] {
            let _ = analyze_ok_la(&format!(
                "incipit {{ itera {head} 0 per {step} sit i {{ }} }}"
            ));
            let _ = analyze_ok_la(&format!(
                "incipit {{ nota reducta via summa {head} 0 per {step} }}"
            ));
            let _ = analyze_ok_la(&format!(
                "incipit {{ nota reducta via summa {head} -3 per {step} sit i {{ redde i }} }}"
            ));
        }
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ante 2, usque 0 per {step} sit i, j {{ }} }}"
        ));
        // A deferred non-positive step leaves the implied lengths unprovable,
        // so the direct implied head admits and the entry trap guards the walk.
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ante 2 cum usque 0 per {step} sit i cum j {{ }} }}"
        ));
        // The explicit loop head is a direct walk entry too: the step reaches
        // its `RangeStep` trap rather than the static rejection.
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ab 0 ‥ 3 per {step} sit i {{ }} }}"
        ));
    }
    assert_rejects_with_id_la(
        "incipit { itera ante 3 per verum sit i { } }",
        radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
    );
    assert_rejects_with_id_la(
        "incipit { sit intervallum<signatus> x ← 0 ‥ 3 per 0 }",
        radix_diagnostics::DiagnosticId::RangeStepNotPositive,
    );
}

#[test]
fn range_lockstep_checks_sources_and_binder_scope() {
    use radix_hir::{HirBlock, HirReductionLockstep, HirStatement, HirStatementKind};
    use radix_lexer::{Span, Symbol};
    use radix_target::Target;

    let binder = DefId(500);
    let extra = DefId(501);
    let make = |extra_source: HirExpression| {
        expr(HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(range(4, HirRangeKind::Exclusive, true)),
            lockstep: vec![HirReductionLockstep {
                source: extra_source,
                binding: (extra, Symbol(1)),
                raw_binding: None,
            }],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: Some((binder, Symbol(2))),
            filter: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(20),
                    span: Span::default(),
                    kind: HirStatementKind::Return(Some(expr(HirExpressionKind::Path(extra)))),
                }],
                None,
                Span::default(),
            )),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        })
    };
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut accepted = make(range(3, HirRangeKind::Inclusive, false));
    let HirExpressionKind::Reduction { filter, .. } = &mut accepted.kind else {
        panic!()
    };
    *filter = Some(Box::new(expr(HirExpressionKind::Binary(
        HirBinOp::Eq,
        Box::new(expr(HirExpressionKind::Path(extra))),
        Box::new(expr(HirExpressionKind::Path(binder))),
    ))));
    checker.check_expr(&mut accepted);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    for (end, optional) in [(0, true), (3, false)] {
        let mut reduction = make(range(end, HirRangeKind::Exclusive, true));
        let HirExpressionKind::Reduction { op, source, .. } = &mut reduction.kind else {
            panic!()
        };
        **source = range(end, HirRangeKind::Exclusive, true);
        *op = HirReductionOp::Max;
        let ty = checker.check_expr(&mut reduction);
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        assert_eq!(matches!(checker.types.get(ty), Type::Option(_)), optional);
    }
    // Every source contributes to the empty-range possibility, including a
    // later source in a head with more than two ranges.
    for (primary_end, last_end, optional) in [(0, -1, true), (4, 3, false)] {
        let mut reduction = make(range(2, HirRangeKind::Exclusive, true));
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            ..
        } = &mut reduction.kind
        else {
            panic!()
        };
        *op = HirReductionOp::Max;
        **source = range(primary_end, HirRangeKind::Exclusive, true);
        lockstep[0].source = range(primary_end, HirRangeKind::Exclusive, true);
        lockstep.push(HirReductionLockstep {
            source: range(last_end, HirRangeKind::Inclusive, true),
            binding: (DefId(502), Symbol(3)),
            raw_binding: None,
        });
        let ty = checker.check_expr(&mut reduction);
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        assert_eq!(matches!(checker.types.get(ty), Type::Option(_)), optional);
    }
    checker.check_expr(&mut make(expr(HirExpressionKind::Literal(
        HirLiteral::Bool(true),
    ))));
    assert!(
        checker.errors.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable)),
        "{:?}",
        checker.errors
    );
    checker.errors.clear();
    let mut broken = make(expr(HirExpressionKind::Literal(HirLiteral::Bool(true))));
    let HirExpressionKind::Reduction { source, .. } = &mut broken.kind else {
        panic!()
    };
    let HirExpressionKind::Range { end, .. } = &mut source.kind else {
        panic!()
    };
    **end = expr(HirExpressionKind::Literal(HirLiteral::Bool(true)));
    checker.check_expr(&mut broken);
    assert!(
        checker.errors.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable)),
        "the extra source must be checked after an invalid primary: {:?}",
        checker.errors
    );
    assert!(
        checker.errors.len() >= 2,
        "both sources must report errors: {:?}",
        checker.errors
    );
    checker.errors.clear();
    let outside = expr(HirExpressionKind::Path(extra));
    checker.check_expr(&mut make(outside));
    assert!(
        !checker.errors.is_empty(),
        "the extra binder must not be visible in its source"
    );
}

#[test]
fn range_lockstep_reduction_length_diagnostics_have_stable_identity_and_arguments() {
    use radix_hir::{HirBlock, HirReductionLockstep, HirStatement, HirStatementKind};
    use radix_lexer::Symbol;
    use radix_target::Target;

    fn range_from(start: HirExpression, end: HirExpression, kind: HirRangeKind) -> HirExpression {
        expr(HirExpressionKind::Range {
            descending: false,
            start: Box::new(start),
            end: Box::new(end),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind,
            implied_start: false,
        })
    }
    fn integer(n: i64) -> HirExpression {
        let literal = expr(HirExpressionKind::Literal(HirLiteral::Int(
            n.unsigned_abs(),
        )));
        if n < 0 {
            expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(literal)))
        } else {
            literal
        }
    }
    fn reduction(primary: HirExpression, extra: HirExpression) -> HirExpression {
        expr(HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(primary),
            lockstep: vec![HirReductionLockstep {
                source: extra,
                binding: (DefId(911), Symbol(1)),
                raw_binding: None,
            }],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: Some((DefId(910), Symbol(0))),
            filter: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(21),
                    span: radix_lexer::Span::default(),
                    kind: HirStatementKind::Return(Some(expr(HirExpressionKind::Path(DefId(911))))),
                }],
                None,
                radix_lexer::Span::default(),
            )),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        })
    }

    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.push_scope();
    let number = checker.number_type();
    checker.insert_binding(DefId(900), number);
    checker.insert_binding(DefId(901), number);

    for (left_end, left_kind, right_end, right_kind, left_len, right_len) in [
        (
            0,
            HirRangeKind::Exclusive,
            -3,
            HirRangeKind::Inclusive,
            0,
            0,
        ),
        (
            -3,
            HirRangeKind::Exclusive,
            0,
            HirRangeKind::Inclusive,
            0,
            1,
        ),
        (
            0,
            HirRangeKind::Inclusive,
            -3,
            HirRangeKind::Exclusive,
            1,
            0,
        ),
        (
            -1,
            HirRangeKind::Inclusive,
            0,
            HirRangeKind::Exclusive,
            0,
            0,
        ),
    ] {
        checker.errors.clear();
        let mut pair = reduction(
            range(left_end, left_kind, true),
            range(right_end, right_kind, true),
        );
        checker.check_expr(&mut pair);
        if left_len == right_len {
            assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        } else {
            let error = checker
                .errors
                .iter()
                .find(|e| {
                    e.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
                })
                .expect("unequal implied ranges must be diagnosed");
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM010");
            for (name, value) in [("expected", left_len), ("actual", right_len)] {
                assert_eq!(
                    error
                        .args
                        .iter()
                        .find(|arg| arg.name == name)
                        .unwrap()
                        .value,
                    value.to_string()
                );
            }
        }
    }

    checker.errors.clear();
    let mut mismatch = reduction(
        range_from(integer(0), integer(4), HirRangeKind::Exclusive),
        range_from(integer(0), integer(2), HirRangeKind::Exclusive),
    );
    checker.check_expr(&mut mismatch);
    let error = checker
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        })
        .expect("unequal range lengths need the shared mismatch identity");
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "expected")
            .unwrap()
            .value,
        "4"
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "actual")
            .unwrap()
            .value,
        "2"
    );

    checker.errors.clear();
    let mut dynamic = || {
        reduction(
            range_from(
                integer(0),
                expr(HirExpressionKind::Path(DefId(900))),
                HirRangeKind::Exclusive,
            ),
            range_from(
                integer(0),
                expr(HirExpressionKind::Path(DefId(901))),
                HirRangeKind::Exclusive,
            ),
        )
    };
    // Rust compares dynamic reduction extents at entry, so the head is admitted.
    checker.check_expr(&mut dynamic());
    assert!(
        checker.errors.is_empty(),
        "a guarding target admits independently dynamic range lengths: {:?}",
        checker.errors
    );
    // A target without that entry guard keeps the static proof requirement.
    drop(checker);
    let mut types_guarded = types;
    let mut checker = TypeChecker::new(&resolver, &mut types_guarded, None, Target::MirClif);
    checker.push_scope();
    let number = checker.number_type();
    checker.insert_binding(DefId(900), number);
    checker.insert_binding(DefId(901), number);
    let mut dynamic = dynamic();
    checker.check_expr(&mut dynamic);
    assert_eq!(
        checker
            .errors
            .iter()
            .map(|error| error.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![Some(
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven
        )],
        "independently dynamic ranges are not evidence of equal lengths: {:?}",
        checker.errors
    );

    for dynamic_first in [true, false] {
        checker.errors.clear();
        let mut dynamic_range = range(0, HirRangeKind::Inclusive, true);
        let HirExpressionKind::Range { end, .. } = &mut dynamic_range.kind else {
            panic!()
        };
        **end = expr(HirExpressionKind::Path(DefId(900)));
        let empty = range(-1, HirRangeKind::Inclusive, true);
        let mut pair = if dynamic_first {
            reduction(dynamic_range, empty)
        } else {
            reduction(empty, dynamic_range)
        };
        checker.check_expr(&mut pair);
        assert_eq!(checker.errors.len(), 1, "{:?}", checker.errors);
        let error = &checker.errors[0];
        assert_eq!(crate::semantic_spec(error.kind).code, "SEM010");
        assert_eq!(
            error.diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)
        );
        assert!(
            !error
                .args
                .iter()
                .any(|arg| arg.name == "expected" || arg.name == "actual"),
            "unproven length must not fabricate expected/actual args: {:?}",
            error.args
        );
    }

    checker.errors.clear();
    let huge = expr(HirExpressionKind::Literal(HirLiteral::Int(u64::MAX)));
    let mut overflow = reduction(
        range_from(integer(0), huge.clone(), HirRangeKind::Inclusive),
        range_from(integer(1), huge, HirRangeKind::Inclusive),
    );
    checker.check_expr(&mut overflow);
    let error = checker
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        })
        .expect("full-width counts must be compared");
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "expected")
            .unwrap()
            .value,
        "18446744073709551616"
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "actual")
            .unwrap()
            .value,
        "18446744073709551615"
    );
    assert!(!checker.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)
    }));
}

#[test]
fn range_lockstep_extra_binder_proves_index_and_does_not_escape() {
    use radix_hir::{HirBlock, HirReductionLockstep, HirStatement, HirStatementKind};
    use radix_lexer::{Span, Symbol};
    use radix_target::Target;
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.push_scope();
    let number = checker.number_type();
    let extent = checker
        .types
        .intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = checker.types.tensor_with_shape(number, extent);
    checker.insert_binding(DefId(600), tensor);
    let mut index = expr(HirExpressionKind::Index(
        Box::new(expr(HirExpressionKind::Path(DefId(600)))),
        Box::new(expr(HirExpressionKind::Path(DefId(602)))),
    ));
    index.id = HirId(99);
    let mut reduction = expr(HirExpressionKind::Reduction {
        op: HirReductionOp::Sum,
        source: Box::new(range(4, HirRangeKind::Exclusive, true)),
        lockstep: vec![HirReductionLockstep {
            source: range(4, HirRangeKind::Exclusive, true),
            binding: (DefId(602), Symbol(2)),
            raw_binding: None,
        }],
        coordinates: vec![],
        walk_coordinates: vec![],
        group: None,
        filum: None,
        binding: Some((DefId(601), Symbol(1))),
        filter: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(100),
                span: Span::default(),
                kind: HirStatementKind::Return(Some(index)),
            }],
            None,
            Span::default(),
        )),
        identity: None,
        mutable: false,
        prelude: Vec::new(),
        raw_binding: None,
    });
    checker.check_expr(&mut reduction);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    assert!(
        checker
            .shape_obligations
            .proven_indexes
            .contains(&HirId(99))
    );
    assert!(checker.flow.range_flow.get(DefId(602)).is_none());
    assert!(checker.lookup_binding(DefId(602)).is_none());

    // A larger neighbouring range can reach past the tensor; its access must
    // retain a bounds check, even after the earlier reduction proved one.
    checker.shape_obligations.proven_indexes.clear();
    let HirExpressionKind::Reduction { lockstep, .. } = &mut reduction.kind else {
        panic!()
    };
    lockstep[0].source = range(0, HirRangeKind::Exclusive, false);
    let HirExpressionKind::Range { start, .. } = &mut lockstep[0].source.kind else {
        panic!()
    };
    **start = expr(HirExpressionKind::Literal(HirLiteral::Int(4)));
    checker.check_expr(&mut reduction);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    assert!(
        !checker
            .shape_obligations
            .proven_indexes
            .contains(&HirId(99))
    );
    assert!(checker.flow.range_flow.get(DefId(602)).is_none());
}

#[test]
fn refused_non_range_lockstep_checks_sources_before_binders() {
    use radix_hir::HirReductionLockstep;
    use radix_lexer::Symbol;
    use radix_target::Target;

    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let binder = DefId(801);
    let mut reduction = expr(HirExpressionKind::Reduction {
        op: HirReductionOp::Sum,
        source: Box::new(expr(HirExpressionKind::Literal(HirLiteral::Bool(true)))),
        lockstep: vec![
            HirReductionLockstep {
                source: range(3, HirRangeKind::Exclusive, true),
                binding: (binder, Symbol(1)),
                raw_binding: None,
            },
            HirReductionLockstep {
                source: expr(HirExpressionKind::Path(binder)),
                binding: (DefId(802), Symbol(2)),
                raw_binding: None,
            },
        ],
        coordinates: vec![],
        walk_coordinates: vec![],
        group: None,
        filum: None,
        binding: Some((DefId(800), Symbol(0))),
        filter: None,
        body: None,
        identity: None,
        mutable: false,
        prelude: Vec::new(),
        raw_binding: None,
    });
    checker.check_expr(&mut reduction);
    let HirExpressionKind::Reduction {
        source, lockstep, ..
    } = &reduction.kind
    else {
        panic!()
    };
    assert!(source.ty.is_some());
    assert!(lockstep.iter().all(|extra| extra.source.ty.is_some()));
    assert!(checker.errors.iter().any(|e| e.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable)));
    assert!(
        checker.errors.len() >= 2,
        "binder is not in scope in a later source: {:?}",
        checker.errors
    );
}

#[test]
fn lockstep_group_is_refused_before_source_dispatch() {
    use radix_hir::HirReductionLockstep;
    use radix_lexer::{Span, Symbol};
    use radix_target::Target;

    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let elem = types.primitive(radix_types::Primitive::Int);
    let extent = types.intern_index(crate::IndexExpr::Literal(4));
    let shape = types.intern_index(crate::IndexExpr::Tuple(vec![extent]));
    let tensor = types.intern(Type::Tensor(elem, shape));
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    for tensor_source in [false, true] {
        for (grouped, thread) in [(true, false), (true, true)] {
            let source = || {
                if tensor_source {
                    let mut source = expr(HirExpressionKind::Path(DefId(100)));
                    source.ty = Some(tensor);
                    source
                } else {
                    range(4, HirRangeKind::Exclusive, true)
                }
            };
            let mut reduction = expr(HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source()),
                lockstep: vec![HirReductionLockstep {
                    source: source(),
                    binding: (DefId(101), Symbol(1)),
                    raw_binding: None,
                }],
                coordinates: vec![],
                walk_coordinates: vec![],
                group: grouped.then(|| Box::new(expr(HirExpressionKind::Path(DefId(102))))),
                filum: thread.then_some(radix_hir::HirFilumDirective::Lane),
                binding: Some((DefId(103), Symbol(2))),
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            });
            checker.errors.clear();
            checker.check_expr(&mut reduction);
            assert_eq!(checker.errors.len(), 1, "{:?}", checker.errors);
            let error = &checker.errors[0];
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM008");
            assert_eq!(
                error.diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ReductionLockstepUnsupported)
            );
            assert_eq!(error.span, Span::default());
        }
    }
}

#[test]
fn range_lockstep_reduction_compares_full_width_lengths() {
    use crate::test_support::analyze_source_la;
    use radix_diagnostics::DiagnosticId;

    for head in [
        "ex -9223372036854775808 … 9223372036854775807 cum ante 1",
        "ante 1 cum -9223372036854775808 … 9223372036854775807",
    ] {
        let source = format!(
            "functio t() → signatus {{ redde reducta via summa {head} sit x cum y {{ redde x + y }} }}"
        );
        let result = analyze_source_la(&source);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|error| error.diagnostic_id == Some(DiagnosticId::IntLiteralOutOfRange)),
            "{head}: {:?}",
            result.diagnostics
        );
        let error = result
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .expect("length mismatch");
        let values: Vec<_> = error
            .args
            .iter()
            .map(|arg| (arg.name, arg.value.as_str()))
            .collect();
        let expected = if head.starts_with("ex ") {
            [("expected", "18446744073709551616"), ("actual", "1")]
        } else {
            [("expected", "1"), ("actual", "18446744073709551616")]
        };
        assert_eq!(values, expected);
    }
    let source = "functio t() → signatus { redde reducta via summa ex -9223372036854775808 … 9223372036854775807 cum -9223372036854775808 … 9223372036854775807 sit x cum y { redde x + y } }";
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn mixed_range_tensor_lockstep_checks_lengths_and_sources() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
    for head in ["ante 4 cum a", "ex a cum ante 4"] {
        let source = format!(
            "functio t(tensor<signatus, [4]> a) → signatus {{ redde reducta via summa {head} sit x cum y {{ redde x + y }} }}"
        );
        let _ = analyze_ok_la(&source);
        let maximum = format!(
            "functio t(tensor<signatus, [4]> a) → signatus {{ redde reducta via maxima {head} sit x cum y {{ redde x + y }} }}"
        );
        let _ = analyze_ok_la(&maximum);
    }
    for head in ["ante 3 cum a", "ex a cum ante 3"] {
        let source = format!(
            "functio t(tensor<signatus, [4]> a) → signatus {{ redde reducta via summa {head} sit x cum y {{ redde x + y }} }}"
        );
        assert_rejects_with_id_la(
            &source,
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
        );
    }
    for head in ["ante 4 cum a cum b", "ex a cum ante 4 cum b"] {
        let source = format!(
            "functio t(tensor<signatus, [4]> a, tensor<signatus, [2, 2]> b) → signatus {{ redde reducta via summa {head} sit x cum y cum z {{ redde x + y + z }} }}"
        );
        assert_rejects_with_id_la(
            &source,
            radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven,
        );
    }
    for head in ["ante 4 cum verum", "ex verum cum ante 4"] {
        let source = format!(
            "functio t() → signatus {{ redde reducta via summa {head} sit x cum y {{ redde x + y }} }}"
        );
        assert_rejects_with_id_la(
            &source,
            radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable,
        );
    }
}

#[test]
fn implied_range_nonempty_dynamic_bound_is_not_proven() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        let mut dynamic = range(0, kind, true);
        let HirExpressionKind::Range { end, .. } = &mut dynamic.kind else {
            unreachable!()
        };
        **end = expr(HirExpressionKind::Path(DefId(42)));
        assert!(!range_proven_nonempty(&dynamic));
    }
    assert!(!range_proven_nonempty(&range(
        0,
        HirRangeKind::Exclusive,
        false
    )));
    assert!(range_proven_nonempty(&range(
        0,
        HirRangeKind::Inclusive,
        false
    )));
}

#[test]
fn range_lockstep_compares_wide_tensor_extent() {
    use crate::test_support::analyze_source_la;
    use radix_diagnostics::DiagnosticId;
    for (shape, head, expected, actual) in [
        (
            "4294967296, 4294967296",
            "ante 1 cum a",
            "1",
            "18446744073709551616",
        ),
        (
            "4294967296, 4294967296",
            "ex a cum ante 1",
            "18446744073709551616",
            "1",
        ),
        (
            "4294967296, 4294967296, 4294967296, 4294967296",
            "ante 1 cum a",
            "1",
            "340282366920938463463374607431768211456",
        ),
        (
            "4294967296, 4294967296, 4294967296, 4294967296, 0",
            "ante 1 cum a",
            "1",
            "0",
        ),
    ] {
        let source = format!(
            "functio t(tensor<signatus, [{shape}]> a) → signatus {{ redde reducta via summa {head} sit x cum y {{ redde x + y }} }}"
        );
        let result = analyze_source_la(&source);
        let error = result
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .expect("tensor length mismatch");
        let args: Vec<_> = error
            .args
            .iter()
            .map(|arg| (arg.name, arg.value.as_str()))
            .collect();
        assert_eq!(
            args,
            [("expected", expected), ("actual", actual)],
            "{head}, {shape}"
        );
    }
}

#[test]
fn lockstep_reduction_compares_arbitrary_precision_lengths() {
    let bound = "(340282366920938463463374607431768211456 ↦ inf)";
    let source = format!(
        "functio t() → signatus {{ redde reducta via summa ante {bound} cum ante 1 sit a cum b {{ redde 1 }} }}"
    );
    let result = crate::test_support::analyze_source_la(&source);
    let error = result
        .diagnostics
        .iter()
        .find(|e| {
            e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        })
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    let args: Vec<_> = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect();
    assert_eq!(
        args,
        [
            ("expected", "340282366920938463463374607431768211456"),
            ("actual", "1")
        ]
    );
}
