//! Structural pins for implied-range lockstep reductions: entry traps, empty
//! identities, and inclusive extent arithmetic at the signed carrier edge.

use super::*;

// Follow only the concrete path for these constant inputs. Unknown operations or
// unexpected side effects fail the test rather than exploring both successors.
fn concrete_path(builder: &FunctionBuilder<'_>, entry: MirBlockId, invalid_stride: Option<i64>) -> Option<MirConstant> {
    use std::collections::HashMap;
    let mut slots: HashMap<(bool, u32), MirConstant> = HashMap::new();
    let mut values: HashMap<_, MirConstant> = HashMap::new();
    let mut comparisons = Vec::new();
    let mut block = entry;
    let key = |place: &MirPlace| {
        assert!(place.projections.is_empty());
        match place.base {
            MirPlaceBase::Temp(id) => (true, id.0),
            MirPlaceBase::Local(id) => (false, id.0),
        }
    };
    for _ in 0..100 {
        let current = &builder.blocks[block.0 as usize];
        let mut panic_seen = false;
        for statement in &current.statements {
            let read = |operand: &MirOperand| -> MirConstant {
                match operand {
                    MirOperand::Constant(value) => value.clone(),
                    MirOperand::Temp(id) => slots[&(true, id.0)].clone(),
                    MirOperand::Place(place) => slots[&key(place)].clone(),
                    MirOperand::Value(id) => values[id].clone(),
                }
            };
            match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    let result = match &value.kind {
                        MirValueKind::Operand(operand) => read(operand),
                        MirValueKind::Binary { op, lhs, rhs } => {
                            let (lhs, rhs) = (read(lhs), read(rhs));
                            if matches!(op, MirBinOp::Lt | MirBinOp::LtEq | MirBinOp::Gt | MirBinOp::GtEq) {
                                comparisons.push((op.clone(), lhs.clone(), rhs.clone()));
                            }
                            match (op, lhs, rhs) {
                                (MirBinOp::Sub, MirConstant::Int(a), MirConstant::Int(b)) => {
                                    MirConstant::Int(a.checked_sub(b).expect("subtraction overflow"))
                                }
                                (MirBinOp::Lt, MirConstant::Int(a), MirConstant::Int(b)) => MirConstant::Bool(a < b),
                                (MirBinOp::Gt, MirConstant::Int(a), MirConstant::Int(b)) => MirConstant::Bool(a > b),
                                (MirBinOp::LtEq, MirConstant::Int(a), MirConstant::Int(b)) => MirConstant::Bool(a <= b),
                                (MirBinOp::GtEq, MirConstant::Int(a), MirConstant::Int(b)) => MirConstant::Bool(a >= b),
                                (op, a, b) => panic!("unexpected binary {op:?} {a:?} {b:?}"),
                            }
                        }
                        other => panic!("unexpected value {other:?}"),
                    };
                    values.insert(value.id, result.clone());
                    slots.insert(key(place), result);
                }
                MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic) => {
                    assert_eq!(
                        call.args,
                        vec![MirOperand::Constant(MirConstant::String(
                            builder.context.diagnostics.range_step_not_positive
                        ))]
                    );
                    panic_seen = true;
                }
                other => panic!("unexpected statement on concrete path: {other:?}"),
            }
        }
        if panic_seen {
            // The stride > 0 check is the only comparison on the trap path;
            // in particular, the loop's bound comparison has not run yet.
            assert_eq!(
                comparisons,
                [(
                    MirBinOp::Gt,
                    MirConstant::Int(invalid_stride.expect("unexpected trap")),
                    MirConstant::Int(0)
                )],
                "stride trap must precede the walk check"
            );
            assert!(
                matches!(
                    current.terminator.as_ref().map(|term| &term.kind),
                    Some(MirTerminatorKind::Unreachable)
                ),
                "panic block must terminate unreachable"
            );
            return None;
        }
        block = match current.terminator.as_ref().map(|term| &term.kind) {
            Some(MirTerminatorKind::Return(Some(operand))) => {
                return Some(match operand {
                    MirOperand::Temp(id) => slots[&(true, id.0)].clone(),
                    MirOperand::Place(place) => slots[&key(place)].clone(),
                    MirOperand::Constant(value) => value.clone(),
                    MirOperand::Value(id) => values[id].clone(),
                });
            }
            Some(MirTerminatorKind::Goto(next)) => *next,
            Some(MirTerminatorKind::Branch { condition, then_block, else_block }) => {
                let condition = match condition {
                    MirOperand::Temp(id) => &slots[&(true, id.0)],
                    MirOperand::Place(place) => &slots[&key(place)],
                    MirOperand::Constant(value) => value,
                    MirOperand::Value(id) => &values[id],
                };
                match condition {
                    MirConstant::Bool(true) => *then_block,
                    MirConstant::Bool(false) => *else_block,
                    other => panic!("non-boolean branch {other:?}"),
                }
            }
            other => panic!("unexpected terminator on concrete path: {other:?}"),
        };
    }
    panic!("concrete path did not terminate")
}

fn range(
    start: i64,
    end: i64,
    step: Option<i64>,
    kind: HirRangeKind,
    implied_start: bool,
    id: u32,
    numerus: TypeId,
    interval: TypeId,
) -> HirExpression {
    let bound = |value: i64, id: u32| {
        if value < 0 {
            neg_int_literal(value.unsigned_abs(), numerus, HirId(id))
        } else {
            int_literal(value.unsigned_abs(), numerus, HirId(id))
        }
    };
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(bound(start, 2 * id)),
            end: Box::new(bound(end, 2 * id + 1)),
            step: step.map(|value| Box::new(bound(value, 2 * id + 2))),
            step_fact: if step.is_some() {
                radix_hir::HirRangeStepFact::Unknown
            } else {
                radix_hir::HirRangeStepFact::Absent
            },
            kind,
            implied_start,
        },
        ty: Some(interval),
        span: Span::default(),
    }
}

fn lockstep(source: HirExpression) -> HirReductionLockstep {
    HirReductionLockstep { source, binding: (DefId(32), Symbol(8)), raw_binding: None }
}

#[test]
fn joined_range_reduction_primary_invalid_step_traps_before_empty_walk() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    for end in [-1, 0, 1] {
        for stride in [-2, 0] {
            let source = range(0, end, Some(stride), HirRangeKind::Exclusive, true, 3, numerus, interval);
            let extra = range(0, end, None, HirRangeKind::Exclusive, true, 6, numerus, interval);
            let body = HirBlock::simple(
                vec![HirStatement {
                    id: HirId(7),
                    kind: HirStatementKind::Return(Some(int_literal(0, numerus, HirId(8)))),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            );
            let expr = HirExpression {
                id: HirId(9),
                kind: HirExpressionKind::Empty,
                ty: Some(numerus),
                span: Span::default(),
            };
            let mut builder = FunctionBuilder::new(&types);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                op: radix_hir::HirReductionOp::Sum,
                source: &source,
                lockstep: &[lockstep(extra)],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&(BINDER, ITEM)),
                filter: None,
                body: Some(&body),
                identity: None,
                conversion: None,
                expr: &expr,
            });
            assert!(lowered.is_some(), "end={end}, stride={stride}: {:?}", builder.errors);
            assert!(builder.errors.is_empty(), "end={end}, stride={stride}: {:?}", builder.errors);
            builder.terminate_current(MirTerminatorKind::Return(lowered), Span::default());
            assert_eq!(
                concrete_path(&builder, entry, Some(stride)),
                None,
                "end={end}, stride={stride}: invalid primary stride must trap before the exit"
            );
        }
    }
}

#[test]
fn joined_range_reduction_empty_walk_keeps_each_operator_identity() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let interval = types.intervallum(numerus);
    let ops = [
        (radix_hir::HirReductionOp::Sum, MirConstant::Int(0), numerus, numerus, None),
        (radix_hir::HirReductionOp::Product, MirConstant::Int(1), numerus, numerus, None),
        (radix_hir::HirReductionOp::Count, MirConstant::Int(0), boolean, numerus, None),
        (radix_hir::HirReductionOp::All, MirConstant::Bool(true), boolean, boolean, None),
        (radix_hir::HirReductionOp::Any, MirConstant::Bool(false), boolean, boolean, None),
        (radix_hir::HirReductionOp::Max, MirConstant::Int(7), numerus, numerus, Some(7)),
        (radix_hir::HirReductionOp::Min, MirConstant::Int(7), numerus, numerus, Some(7)),
    ];
    for (op, identity, term_ty, result_ty, identity_value) in ops {
        for (end, kind) in [
            (0, HirRangeKind::Exclusive),
            (-1, HirRangeKind::Exclusive),
            (-1, HirRangeKind::Inclusive),
        ] {
            // Both implied heads are empty, despite having different written bounds.
            let source = range(0, end, None, kind, true, 3, numerus, interval);
            let extra = range(0, -1, None, HirRangeKind::Inclusive, true, 6, numerus, interval);
            let body = HirBlock::simple(
                vec![HirStatement {
                    id: HirId(7),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(8),
                        kind: if term_ty == boolean {
                            HirExpressionKind::Literal(HirLiteral::Bool(!matches!(op, radix_hir::HirReductionOp::All)))
                        } else {
                            HirExpressionKind::Literal(HirLiteral::Int(3))
                        },
                        ty: Some(term_ty),
                        span: Span::default(),
                    })),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            );
            let identity_expr = identity_value.map(|value| HirExpression {
                id: HirId(10),
                kind: HirExpressionKind::Literal(HirLiteral::Int(value as u64)),
                ty: Some(numerus),
                span: Span::default(),
            });
            let expr = HirExpression {
                id: HirId(9),
                kind: HirExpressionKind::Empty,
                ty: Some(result_ty),
                span: Span::default(),
            };
            let mut builder = FunctionBuilder::new(&types);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            let lowered = builder
                .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                    op,
                    source: &source,
                    lockstep: &[lockstep(extra)],
                    coordinates: &[],
                    group: None,
                    filum: None,
                    binding: Some(&(BINDER, ITEM)),
                    filter: None,
                    body: Some(&body),
                    identity: identity_expr.as_ref(),
                    conversion: None,
                    expr: &expr,
                })
                .unwrap_or_else(|| panic!("{op:?}: {:?}", builder.errors));
            let MirOperand::Temp(result) = lowered else {
                panic!("{op:?}: the empty fold yields its accumulator");
            };
            builder.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Temp(result))), Span::default());
            assert_eq!(
                concrete_path(&builder, entry, None),
                Some(identity.clone()),
                "{op:?}, end={end}: empty exit must return the identity"
            );
        }
    }
}

#[test]
fn joined_range_reduction_refuses_extra_offset_overflow_past_the_carrier() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    // The primary has i64::MAX members (fits the ordinal carrier). The extra
    // inclusive stride-2 walk has the same count but its largest scaled offset
    // is 2^64 - 4, past i64, so the extra member must refuse rather than wrap.
    let source = range(0, i64::MAX, None, HirRangeKind::Exclusive, true, 3, numerus, interval);
    let extra = range(
        i64::MIN,
        i64::MAX - 2,
        Some(2),
        HirRangeKind::Inclusive,
        false,
        6,
        numerus,
        interval,
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(numerus), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[lockstep(extra)],
        coordinates: &[],
        group: None,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &expr,
    });
    assert!(lowered.is_none(), "an overflowing inclusive member must not lower");
    assert_eq!(builder.errors.len(), 1, "{:?}", builder.errors);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_joined_reduction_extra_range_member_not_yet"
    );
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
}
