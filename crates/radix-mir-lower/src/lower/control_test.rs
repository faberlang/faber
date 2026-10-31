//! Range-walk increment lowering pins: the i64-edge walk.
//!
//! The inclusive range `9223372036854775800 … 9223372036854775807` has eight
//! values and the walk must count all eight without its counter ever
//! leaving the `i64` carrier: every native backend (clif, llvm) traps a
//! numerus `+` whose exact result does not fit, so an unguarded
//! `counter + stride` at the endpoint aborts a loop that is about to exit.
//!
//! The pins here assert the emitted CFG shape, never prose: the advance add
//! is dominated by a carrier-headroom guard per stride sign, and a guard's
//! exit edge leaves the loop without reaching the add again.

use super::*;
use radix_hir::HirId;

const BINDER: DefId = DefId(31);
const ITEM: Symbol = Symbol(7);

fn int_literal(magnitude: u64, ty: TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(magnitude)),
        ty: Some(ty),
        span: Span::default(),
    }
}

/// Lower `for range <start>…<end> [step <step>] let i { }` (one empty-body
/// axis, mode `Ab`) in a fresh builder and return the builder with the walk
/// lowered from one open entry block. `binder_ty` types the binder the way
/// an inferred kernel coordinate is typed; `None` leaves the body empty and
/// the walk on the default carrier.
fn lower_range_walk(
    types: &TypeTable,
    start: u64,
    end: u64,
    step: Option<u64>,
    kind: HirRangeKind,
    binder_ty: Option<TypeId>,
) -> FunctionBuilder<'_> {
    let numerus = types.primitive(Primitive::Numerus);
    let vacuum = types.primitive(Primitive::Vacuum);

    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    // The walk's carrier is the binder's inferred coordinate type when the
    // body reads the binder (`coordinate_type`), so a typed body path pins
    // the carrier the way a kernel coordinate read does.
    let body = binder_ty
        .map(|carrier| {
            let binder_read = HirStatement {
                id: HirId(9),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(8),
                    kind: HirExpressionKind::Path(BINDER),
                    ty: Some(carrier),
                    span: Span::default(),
                }),
                span: Span::default(),
            };
            HirBlock::simple(vec![binder_read], None, Span::default())
        })
        .unwrap_or_else(|| HirBlock::simple(Vec::new(), None, Span::default()));

    let iter = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Intervallum {
            start: Box::new(int_literal(start, numerus, HirId(1))),
            end: Box::new(int_literal(end, numerus, HirId(2))),
            step: step.map(|stride| Box::new(int_literal(stride, numerus, HirId(5)))),
            kind,
        },
        ty: Some(binder_ty.unwrap_or(numerus)),
        span: Span::default(),
    };
    let expression = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Itera {
            mode: HirIteraMode::Ab,
            coordinates: Vec::new(),
            filum: None,
            binding: BINDER,
            binding_name: ITEM,
            iter: Box::new(iter),
            body,
            mutable: false,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let HirExpressionKind::Itera { iter, body, .. } = &expression.kind else {
        panic!("fixture is an itera expression");
    };
    builder
        .lower_itera_expr(HirIteraMode::Ab, &[], BINDER, ITEM, false, iter, body, &expression)
        .expect("range walk lowers");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    builder
}

fn block_successors(block: &OpenBlock) -> Vec<MirBlockId> {
    block
        .terminator
        .as_ref()
        .map(|terminator| terminator_successors(&terminator.kind))
        .unwrap_or_default()
}

/// Whether `target` is reachable from `start` over terminator successors
/// (`start` itself counts).
fn reaches(builder: &FunctionBuilder<'_>, start: usize, target: usize) -> bool {
    let mut seen = vec![false; builder.blocks.len()];
    let mut work = vec![start];
    seen[start] = true;
    while let Some(index) = work.pop() {
        if index == target {
            return true;
        }
        for successor in block_successors(&builder.blocks[index]) {
            let next = usize::try_from(successor.0).expect("block id fits usize");
            if !seen[next] && next < builder.blocks.len() {
                seen[next] = true;
                work.push(next);
            }
        }
    }
    false
}

/// One `local + local` addition into a temp, with the stride distinguished
/// from the counter.
struct LocalAdd {
    counter: MirLocalId,
    stride: MirLocalId,
}

fn local_add(value: &MirValue) -> Option<LocalAdd> {
    let MirValueKind::Binary {
        op: MirBinOp::Add,
        lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(lhs), projections: lhs_projections }),
        rhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(rhs), projections: rhs_projections }),
    } = &value.kind
    else {
        return None;
    };
    (lhs_projections.is_empty() && rhs_projections.is_empty() && lhs != rhs)
        .then_some(LocalAdd { counter: *lhs, stride: *rhs })
}

/// The walk's advance block: the one block that adds two numerus locals into
/// a temp and stores that temp back into the counter local. Returns `(block
/// index, counter, stride)`.
fn advance_block(builder: &FunctionBuilder<'_>) -> (usize, MirLocalId, MirLocalId) {
    let mut found: Vec<(usize, MirLocalId, MirLocalId)> = Vec::new();
    for (index, block) in builder.blocks.iter().enumerate() {
        for statement in &block.statements {
            let MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Local(counter), projections: store_projections },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Temp(sum)), .. },
            } = &statement.kind
            else {
                continue;
            };
            if !store_projections.is_empty() {
                continue;
            }
            let Some(addition) = block.statements.iter().find_map(|statement| {
                let MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(reduced), projections: reduced_projections },
                    value,
                } = &statement.kind
                else {
                    return None;
                };
                (reduced_projections.is_empty() && reduced == sum).then(|| local_add(value))?
            }) else {
                continue;
            };
            if addition.counter == *counter {
                found.push((index, addition.counter, addition.stride));
            }
        }
    }
    let [(index, counter, stride)] = found[..] else {
        panic!("the walk advances its counter with exactly one plain local add, got {found:?}");
    };
    (index, counter, stride)
}

/// One guard predecessor of the advance block: its branch condition compares
/// the counter against a carrier edge reduced by the stride, and its other
/// successor leaves the loop.
#[derive(Debug)]
struct Guard {
    /// `i64::MAX` (ascending) or `i64::MIN` (descending) carrier edge.
    edge: i64,
    /// The successor that leaves the loop instead of advancing.
    exit: usize,
}

/// The carrier edge a guard reduces by the stride: the block must subtract
/// the stride local from an `i64::MAX`/`i64::MIN` constant into `headroom`.
fn reduced_edge(block: &OpenBlock, headroom: &MirTempId, stride: MirLocalId) -> Option<i64> {
    block.statements.iter().find_map(|statement| {
        let MirStatementKind::Assign {
            place: MirPlace { base: MirPlaceBase::Temp(reduced), projections: reduced_projections },
            value:
                MirValue {
                    kind:
                        MirValueKind::Binary {
                            op: MirBinOp::Sub,
                            lhs: MirOperand::Constant(MirConstant::Int(edge)),
                            rhs:
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(subtracted),
                                    projections: sub_projections,
                                }),
                        },
                    ..
                },
        } = &statement.kind
        else {
            return None;
        };
        (reduced_projections.is_empty() && reduced == headroom && sub_projections.is_empty() && *subtracted == stride)
            .then_some(*edge)
    })
}

/// Both stride-sign guards feeding the advance block.
fn guards_of(builder: &FunctionBuilder<'_>, advance: usize, counter: MirLocalId, stride: MirLocalId) -> Vec<Guard> {
    let block_id = MirBlockId(u32::try_from(advance).expect("block id fits u32"));
    let mut guards = Vec::new();
    for (index, block) in builder.blocks.iter().enumerate() {
        if !block_successors(block).contains(&block_id) {
            continue;
        }
        let Some(terminator) = block.terminator.as_ref() else {
            panic!("advance predecessor {index} must be terminated");
        };
        let MirTerminatorKind::Branch { condition, then_block, else_block } = &terminator.kind else {
            panic!("advance predecessor {index} must branch into the add");
        };
        let MirOperand::Temp(condition) = condition else {
            panic!("branch condition is a temp");
        };
        let edge = block
            .statements
            .iter()
            .find_map(|statement| {
                let MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(compared), projections: compared_projections },
                    value:
                        MirValue {
                            kind:
                                MirValueKind::Binary {
                                    op: MirBinOp::LtEq | MirBinOp::GtEq,
                                    lhs:
                                        MirOperand::Place(MirPlace {
                                            base: MirPlaceBase::Local(lhs),
                                            projections: lhs_projections,
                                        }),
                                    rhs: MirOperand::Temp(headroom),
                                },
                            ..
                        },
                } = &statement.kind
                else {
                    return None;
                };
                if compared_projections.is_empty()
                    && compared == condition
                    && lhs_projections.is_empty()
                    && *lhs == counter
                {
                    return reduced_edge(block, headroom, stride);
                }
                None
            })
            .unwrap_or_else(|| panic!("advance predecessor {index} guards the add with a headroom comparison"));
        let exit = if then_block == &block_id {
            else_block
        } else {
            then_block
        };
        guards.push(Guard { edge, exit: usize::try_from(exit.0).expect("block id fits usize") });
    }
    guards
}

fn assert_guarded_walk(builder: &FunctionBuilder<'_>) {
    let (advance, counter, stride) = advance_block(builder);
    assert_ne!(counter, stride, "the counter and stride are distinct locals");
    let guards = guards_of(builder, advance, counter, stride);
    assert_eq!(guards.len(), 2, "the add is guarded once per stride sign");
    assert!(
        guards.iter().any(|guard| guard.edge > 0),
        "one guard reduces the ascending carrier edge i64::MAX: {guards:?}"
    );
    assert!(
        guards.iter().any(|guard| guard.edge < 0),
        "one guard reduces the descending carrier edge i64::MIN: {guards:?}"
    );
    for guard in &guards {
        assert!(
            !reaches(builder, guard.exit, advance),
            "a guard exit leaves the walk without reaching the add again"
        );
    }
}

#[test]
fn range_increment_stops_before_out_of_bound() {
    // The corpus walk: eight values to the inclusive i64 endpoint with the
    // default stride. The stride sign is a run-time value in MIR, so both
    // carrier edges must guard the add.
    let types = TypeTable::new();
    let edge = lower_range_walk(
        &types,
        9_223_372_036_854_775_800,
        9_223_372_036_854_775_807,
        None,
        HirRangeKind::Inclusive,
        None,
    );
    assert_guarded_walk(&edge);

    // A written stride overshooting the endpoint needs the same guard, for
    // inclusive and exclusive bounds alike.
    let stride = lower_range_walk(&types, 0, 9_223_372_036_854_775_807, Some(4), HirRangeKind::Exclusive, None);
    assert_guarded_walk(&stride);
}

/// An `i32`-carried walk guards at its own carrier edges. A device kernel
/// coordinate counter walks an `i32` carrier, where an `i64`-edge headroom
/// constant is not representable: a backend that truncates it flips the
/// guard's sign, and the walk rejects every advance.
#[test]
fn range_increment_guards_at_the_counter_s_own_carrier_width() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let walk = lower_range_walk(&types, 0, 3, None, HirRangeKind::Exclusive, Some(i32_ty));
    let (advance, counter, stride) = advance_block(&walk);
    assert_ne!(counter, stride, "the counter and stride are distinct locals");
    let guards = guards_of(&walk, advance, counter, stride);
    assert_eq!(guards.len(), 2, "the add is guarded once per stride sign");
    assert!(
        guards.iter().any(|guard| guard.edge == i64::from(i32::MAX)),
        "the ascending guard reduces the i32 carrier edge: {guards:?}"
    );
    assert!(
        guards.iter().any(|guard| guard.edge == i64::from(i32::MIN)),
        "the descending guard reduces the i32 carrier edge: {guards:?}"
    );
    for guard in &guards {
        assert!(
            !reaches(&walk, guard.exit, advance),
            "a guard exit leaves the walk without reaching the add again"
        );
    }
}
