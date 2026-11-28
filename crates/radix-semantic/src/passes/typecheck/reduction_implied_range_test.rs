use super::*;
use radix_hir::{HirId, HirLiteral, HirRangeKind, HirUnOp};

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
    expr(HirExpressionKind::Intervallum {
        start: Box::new(integer(0)),
        end: Box::new(integer(end)),
        step: None,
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
fn implied_range_direct_step_validation_is_deferred() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_issue_la};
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
        assert_rejects_with_issue_la(
            &format!("incipit {{ itera ante 2 et usque 0 per {step} sit i et j {{ }} }}"),
            "itera_range_lockstep_sources_unsupported",
        );
        assert_rejects_with_issue_la(
            &format!("incipit {{ itera ab 0 ‥ 3 per {step} sit i {{ }} }}"),
            "range_step_not_positive",
        );
    }
    assert_rejects_with_issue_la(
        "incipit { itera ante 3 per verum sit i { } }",
        "range_step_must_be_numeric",
    );
    assert_rejects_with_issue_la(
        "incipit { sit intervallum<numerus> x ← 0 ‥ 3 per 0 }",
        "range_step_not_positive",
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
            }],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: false,
            binding: Some((binder, Symbol(2))),
            filter: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(20),
                    span: Span::default(),
                    kind: HirStatementKind::Redde(Some(expr(HirExpressionKind::Path(extra)))),
                }],
                None,
                Span::default(),
            )),
            identity: None,
            mutable: false,
        })
    };
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.check_expr(&mut make(range(3, HirRangeKind::Inclusive, false)));
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    for (end, optional) in [(0, true), (3, false)] {
        let mut reduction = make(range(end, HirRangeKind::Exclusive, true));
        let HirExpressionKind::Reduction { op, .. } = &mut reduction.kind else {
            panic!()
        };
        *op = HirReductionOp::Max;
        let ty = checker.check_expr(&mut reduction);
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        assert_eq!(matches!(checker.types.get(ty), Type::Option(_)), optional);
    }
    // Every source contributes to the empty-range possibility, including a
    // later source in a head with more than two ranges.
    for (primary_end, last_end, optional) in [(4, -1, true), (0, 3, true), (4, 3, false)] {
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
        lockstep.push(HirReductionLockstep {
            source: range(last_end, HirRangeKind::Inclusive, true),
            binding: (DefId(502), Symbol(3)),
        });
        let ty = checker.check_expr(&mut reduction);
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        assert_eq!(matches!(checker.types.get(ty), Type::Option(_)), optional);
    }
    checker.check_expr(&mut make(expr(HirExpressionKind::Literal(
        HirLiteral::Bool(true),
    ))));
    assert!(
        checker
            .errors
            .iter()
            .any(|e| e.issue() == Some(ISSUE_REDUCTA_REQUIRES_SHAPED_ITERABLE)),
        "{:?}",
        checker.errors
    );
    checker.errors.clear();
    let mut broken = make(expr(HirExpressionKind::Literal(HirLiteral::Bool(true))));
    let HirExpressionKind::Reduction { source, .. } = &mut broken.kind else {
        panic!()
    };
    let HirExpressionKind::Intervallum { end, .. } = &mut source.kind else {
        panic!()
    };
    **end = expr(HirExpressionKind::Literal(HirLiteral::Bool(true)));
    checker.check_expr(&mut broken);
    assert!(
        checker
            .errors
            .iter()
            .any(|e| e.issue() == Some(ISSUE_REDUCTA_REQUIRES_SHAPED_ITERABLE)),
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
        }],
        coordinates: vec![],
        walk_coordinates: vec![],
        group: None,
        filum: false,
        binding: Some((DefId(601), Symbol(1))),
        filter: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(100),
                span: Span::default(),
                kind: HirStatementKind::Redde(Some(index)),
            }],
            None,
            Span::default(),
        )),
        identity: None,
        mutable: false,
    });
    checker.check_expr(&mut reduction);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    assert!(
        checker
            .shape_obligations
            .proven_indexes
            .contains(&HirId(99))
    );
    assert!(checker.range_flow.get(DefId(602)).is_none());
    assert!(checker.lookup_binding(DefId(602)).is_none());

    // A larger neighbouring range can reach past the tensor; its access must
    // retain a bounds check, even after the earlier reduction proved one.
    checker.shape_obligations.proven_indexes.clear();
    let HirExpressionKind::Reduction { lockstep, .. } = &mut reduction.kind else {
        panic!()
    };
    lockstep[0].source = range(5, HirRangeKind::Inclusive, false);
    checker.check_expr(&mut reduction);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    assert!(
        !checker
            .shape_obligations
            .proven_indexes
            .contains(&HirId(99))
    );
    assert!(checker.range_flow.get(DefId(602)).is_none());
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
            },
            HirReductionLockstep {
                source: expr(HirExpressionKind::Path(binder)),
                binding: (DefId(802), Symbol(2)),
            },
        ],
        coordinates: vec![],
        walk_coordinates: vec![],
        group: None,
        filum: false,
        binding: Some((DefId(800), Symbol(0))),
        filter: None,
        body: None,
        identity: None,
        mutable: false,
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
    assert!(
        checker
            .errors
            .iter()
            .any(|e| e.issue() == Some("reducta_lockstep_unsupported"))
    );
    assert!(
        checker.errors.len() >= 2,
        "binder is not in scope in a later source: {:?}",
        checker.errors
    );
}
