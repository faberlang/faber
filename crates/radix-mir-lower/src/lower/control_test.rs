#![cfg(feature = "private-tests")]
//! Range-walk increment lowering pins: the i64-edge walk.
//!
//! The inclusive range `9223372036854775800 … 9223372036854775807` has eight
//! values and the walk must count all eight without its counter ever
//! leaving the `i64` carrier: every native backend (clif, llvm) traps a
//! integer `+` whose exact result does not fit, so an unguarded
//! `counter + stride` at the endpoint aborts a loop that is about to exit.
//!
//! The pins here assert the emitted CFG shape, never prose: the advance add
//! is dominated by a carrier-headroom guard per stride sign, a guard's
//! exit edge leaves the loop without reaching the add again, and the
//! guard's loop-invariant parts (the stride's sign and each carrier edge
//! reduced by the stride) are computed once before the walk, so no back
//! edge re-derives them. A walk whose bounds prove it ascends guards only
//! the top edge, and an exclusive ascending unit walk needs no guard.

use super::*;
use radix_hir::HirId;

#[test]
fn unbounded_loop_early_return_and_break_lower() {
    let source = r#"
functio early() → numerus {
    itera ∞ { redde 7 }
}
functio exit() → numerus {
    itera ∞ { rumpe }
    redde 9
}
"#;
    super::range_lockstep_pipeline_test::with_lowered_case_allow_empty(source, "la", |validated| {
        let returns = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(_)))
            .count();
        assert!(returns >= 2, "both early return and break continuation must remain");
    });
}

#[test]
fn inbound_sermo_cursor_pulls_in_the_loop_condition_and_break_skips_the_next_pull() {
    let mut types = TypeTable::new();
    let tuus_def = DefId(41);
    let frame_def = DefId(42);
    let tuus_ty = types.intern(Type::Struct(tuus_def));
    let frame_ty = types.intern(Type::Struct(frame_def));
    let cursor_ty = types.intern(Type::Cursor(frame_ty));
    let vacuum = types.primitive(Primitive::Void);
    types.option(frame_ty);
    let mut interner = Interner::new();
    let cursor_name = interner.intern("cursor");
    let receiver_def = DefId(43);
    let binding = DefId(44);
    let item_name = Symbol(8);
    let receiver_name = Symbol(9);

    let mut builder = FunctionBuilder::new(&types);
    builder.context.interner = Some(&interner);
    builder.context.frozen_mut().channels.tuus = Some(tuus_def);
    builder.context.frozen_mut().channels.scrinium = Some(frame_def);
    builder.add_param(receiver_def, receiver_name, tuus_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(receiver_def),
        ty: Some(tuus_ty),
        span: Span::default(),
    };
    let cursor = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(Box::new(receiver), cursor_name, Vec::new(), Vec::new(), None),
        ty: Some(cursor_ty),
        span: Span::default(),
    };
    let body = HirBlock::simple(
        vec![HirStatement { id: HirId(3), kind: HirStatementKind::Break, span: Span::default() }],
        None,
        Span::default(),
    );
    let expression =
        HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    builder
        .lower_itera_expr(HirForMode::From, &[], binding, item_name, false, &cursor, &body, &expression)
        .expect("the inbound cursor walk lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);

    let pulls = builder
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(call.intrinsic, MirIntrinsic::Channel(radix_mir::MirSermoOp::Receive { .. }))
                    )
                })
                .then_some(index)
        })
        .collect::<Vec<_>>();
    let [condition] = pulls.as_slice() else {
        panic!("the loop condition contains its one receive call: {pulls:?}");
    };
    let MirTerminatorKind::Branch { then_block: body, else_block: after, .. } = &builder.blocks[*condition]
        .terminator
        .as_ref()
        .expect("receive condition terminates")
        .kind
    else {
        panic!("the receive condition branches on frame presence");
    };
    assert_eq!(
        builder.blocks[body.0 as usize]
            .terminator
            .as_ref()
            .map(|term| &term.kind),
        Some(&MirTerminatorKind::Goto(*after)),
        "the break leaves the body without reaching the next receive"
    );
}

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
/// the walk on the default carrier. `i64_edges` is the lowering's
/// [`RangeGuardI64Edges`](super::super::RangeGuardI64Edges) setting for the
/// default carrier's guard.
fn lower_range_walk(
    types: &TypeTable,
    start: u64,
    end: u64,
    step: Option<u64>,
    kind: HirRangeKind,
    binder_ty: Option<TypeId>,
    i64_edges: bool,
) -> FunctionBuilder<'_> {
    lower_range_walk_for_role(types, start, end, step, kind, binder_ty, i64_edges, Some(MirDeviceRole::Kernel))
}

fn lower_range_walk_for_role(
    types: &TypeTable,
    start: u64,
    end: u64,
    step: Option<u64>,
    kind: HirRangeKind,
    binder_ty: Option<TypeId>,
    i64_edges: bool,
    device_role: Option<MirDeviceRole>,
) -> FunctionBuilder<'_> {
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);

    let mut builder = FunctionBuilder::new(types);
    builder.device.role = device_role;
    builder.context.range_guard_i64_edges = if i64_edges {
        RangeGuardI64Edges::Guard
    } else {
        RangeGuardI64Edges::Omit
    };
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    // The walk's carrier is the binder's inferred coordinate type when the
    // body reads the binder (`coordinate_type`), so a typed body path pins
    // the carrier the way a kernel coordinate read does.
    let body = binder_ty.map_or_else(
        || HirBlock::simple(Vec::new(), None, Span::default()),
        |carrier| {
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
        },
    );

    let range_ty = binder_ty.unwrap_or(numerus);
    let iter = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(start, range_ty, HirId(1))),
            end: Box::new(int_literal(end, range_ty, HirId(2))),
            step: step.map(|stride| Box::new(int_literal(stride, range_ty, HirId(5)))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind,
            implied_start: false,
        },
        ty: Some(binder_ty.unwrap_or(numerus)),
        span: Span::default(),
    };
    let expression = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: BINDER,
            binding_name: ITEM,
            binding_ty: None,
            iter: Box::new(iter),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let HirExpressionKind::For { iter, body, .. } = &expression.kind else {
        panic!("fixture is an itera expression");
    };
    builder
        .lower_itera_expr(HirForMode::Range, &[], BINDER, ITEM, false, iter, body, &expression)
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

/// The step check must dominate admission and send a nonpositive step to the trap.
fn assert_step_check_before(builder: &FunctionBuilder<'_>, entry: usize, head: usize, trap: usize, stride: MirLocalId) {
    let checks: Vec<_> = builder
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            let MirTerminatorKind::Branch { condition: MirOperand::Temp(test), else_block, .. } =
                &block.terminator.as_ref()?.kind
            else {
                return None;
            };
            if else_block.0 as usize != trap {
                return None;
            }
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(&statement.kind,
                        MirStatementKind::Assign {
                            place: MirPlace { base: MirPlaceBase::Temp(temp), .. },
                            value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Gt,
                                lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. }),
                                rhs: MirOperand::Constant(MirConstant::Int(0)), .. }, .. },
                        } if temp == test && *local == stride
                    )
                })
                .then_some(index)
        })
        .collect();
    let [check] = checks.as_slice() else {
        panic!("expected one step positivity check: {checks:?}")
    };
    assert!(reaches(builder, entry, *check));
    let mut pending = vec![entry];
    let mut seen = vec![false; builder.blocks.len()];
    while let Some(block) = pending.pop() {
        if block == *check || seen[block] {
            continue;
        }
        seen[block] = true;
        assert_ne!(block, head, "admission must not bypass step validation");
        pending.extend(
            block_successors(&builder.blocks[block])
                .iter()
                .map(|id| id.0 as usize),
        );
    }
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

/// The walk's advance block: the one block that adds two integer locals into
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

/// One guard predecessor of the advance block: its branch condition tests
/// the counter strictly past the shared brink local (`Gt` when the stride is
/// positive, `Lt` when negative), and its other successor leaves the loop.
#[derive(Debug)]
struct Guard {
    /// The past-the-brink test the guard makes.
    op: MirBinOp,
    /// The block that guards the add.
    block: usize,
    /// The successor that leaves the loop instead of advancing.
    exit: usize,
}

/// Both stride-sign guards feeding the advance block, with the shared brink
/// local they read.
fn guards_of(builder: &FunctionBuilder<'_>, advance: usize, counter: MirLocalId) -> (Vec<Guard>, MirLocalId) {
    let block_id = MirBlockId(u32::try_from(advance).expect("block id fits u32"));
    let mut guards = Vec::new();
    let mut brink = None;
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
        let guard = block
            .statements
            .iter()
            .find_map(|statement| {
                let MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(compared), projections: compared_projections },
                    value:
                        MirValue {
                            kind:
                                MirValueKind::Binary {
                                    op: op @ (MirBinOp::Gt | MirBinOp::Lt),
                                    lhs:
                                        MirOperand::Place(MirPlace {
                                            base: MirPlaceBase::Local(lhs),
                                            projections: lhs_projections,
                                        }),
                                    rhs:
                                        MirOperand::Place(MirPlace {
                                            base: MirPlaceBase::Local(edge),
                                            projections: edge_projections,
                                        }),
                                },
                            ..
                        },
                } = &statement.kind
                else {
                    return None;
                };
                (compared_projections.is_empty()
                    && compared == condition
                    && lhs_projections.is_empty()
                    && *lhs == counter
                    && edge_projections.is_empty())
                .then_some((*op, *edge))
            })
            .unwrap_or_else(|| panic!("advance predecessor {index} guards the add with a past-the-brink comparison"));
        let (op, edge) = guard;
        match brink {
            Some(known) => assert_eq!(known, edge, "both guards read the same brink local"),
            None => brink = Some(edge),
        }
        let exit = if then_block == &block_id {
            else_block
        } else {
            then_block
        };
        guards.push(Guard { op, block: index, exit: usize::try_from(exit.0).expect("block id fits usize") });
    }
    (
        guards,
        brink.unwrap_or_else(|| panic!("the guards compare against a brink local")),
    )
}

/// The carrier-edge constants the brink local is initialized from, one per
/// stride sign, before the walk reduces it by the stride.
fn brink_edges(builder: &FunctionBuilder<'_>, brink: MirLocalId) -> Vec<i64> {
    let mut edges = Vec::new();
    for block in &builder.blocks {
        for statement in &block.statements {
            let MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Local(initialized), projections },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(edge))), .. },
            } = &statement.kind
            else {
                continue;
            };
            if projections.is_empty() && *initialized == brink {
                edges.push(*edge);
            }
        }
    }
    edges
}

/// The block reducing the brink by the stride — a temp computed as
/// `brink - stride` and stored back into the brink — when exactly one
/// statement of the walk computes that subtraction.
fn brink_reduction(builder: &FunctionBuilder<'_>, brink: MirLocalId, stride: MirLocalId) -> Option<usize> {
    let mut reductions = builder
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(_), projections: reduced_projections },
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(lhs), projections: lhs_projections }),
                                rhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(rhs), projections: rhs_projections }),
                            },
                            ..
                        },
                    } if reduced_projections.is_empty()
                        && lhs_projections.is_empty()
                        && *lhs == brink
                        && rhs_projections.is_empty()
                        && *rhs == stride
                )
            })
        });
    let first = reductions.next().map(|(index, _)| index);
    (reductions.next().is_none()).then_some(first?)
}

/// The block defining a temp, when exactly one block defines it.
fn defining_block(builder: &FunctionBuilder<'_>, temp: MirTempId) -> Option<usize> {
    let mut definers = builder.blocks.iter().enumerate().filter(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(defined), projections },
                    ..
                } if projections.is_empty() && *defined == temp
            )
        })
    });
    let first = definers.next().map(|(index, _)| index);
    (definers.next().is_none()).then_some(first?)
}

/// The walk's stride-sign branch that feeds the guards: the block whose
/// successors are exactly the two guard blocks. Returns `(branch block,
/// sign temp)`; the temp's definition must live in another block (the
/// hoisted sign), which [`assert_guarded_walk`] pins.
fn guard_sign_branch(builder: &FunctionBuilder<'_>, guards: &[Guard]) -> (usize, MirTempId) {
    let guard_blocks: Vec<usize> = guards.iter().map(|guard| guard.block).collect();
    let mut found: Vec<(usize, MirTempId)> = Vec::new();
    for (index, block) in builder.blocks.iter().enumerate() {
        let Some(terminator) = block.terminator.as_ref() else {
            continue;
        };
        let MirTerminatorKind::Branch { condition: MirOperand::Temp(temp), then_block, else_block } = &terminator.kind
        else {
            continue;
        };
        let then_index = usize::try_from(then_block.0).expect("block id fits usize");
        let else_index = usize::try_from(else_block.0).expect("block id fits usize");
        if guard_blocks.contains(&then_index) && guard_blocks.contains(&else_index) {
            found.push((index, *temp));
        }
    }
    let [(index, temp)] = found[..] else {
        panic!("exactly one sign branch feeds both guards, got {found:?}");
    };
    (index, temp)
}

fn assert_guarded_at_edges(builder: &FunctionBuilder<'_>, carrier_min: i64, carrier_max: i64) {
    let (advance, counter, stride) = advance_block(builder);
    assert_ne!(counter, stride, "the counter and stride are distinct locals");
    let (guards, brink) = guards_of(builder, advance, counter);
    assert_eq!(guards.len(), 2, "the add is guarded once per stride sign");
    assert!(
        guards.iter().any(|guard| matches!(guard.op, MirBinOp::Gt)),
        "the ascending guard tests the counter past the brink: {guards:?}"
    );
    assert!(
        guards.iter().any(|guard| matches!(guard.op, MirBinOp::Lt)),
        "the descending guard tests the counter past the brink: {guards:?}"
    );
    for guard in &guards {
        assert!(
            !reaches(builder, guard.exit, advance),
            "a guard exit leaves the walk without reaching the add again"
        );
    }
    // The guard's loop-invariant parts are computed once, before the walk:
    // the brink starts at each carrier edge (the stride's sign picks which)
    // and is reduced by the stride exactly once, in a block the loop's
    // cycle never re-enters, so the guards only read the settled brink.
    let edges = brink_edges(builder, brink);
    assert_eq!(edges.len(), 2, "the brink is initialized once per stride sign: {edges:?}");
    assert!(
        edges.contains(&carrier_max),
        "the ascending brink starts at the carrier's top edge: {edges:?}"
    );
    assert!(
        edges.contains(&carrier_min),
        "the descending brink starts at the carrier's bottom edge: {edges:?}"
    );
    let reduction = brink_reduction(builder, brink, stride)
        .unwrap_or_else(|| panic!("the brink is reduced by the stride exactly once"));
    assert!(
        !reaches(builder, advance, reduction),
        "the brink reduction sits outside the walk's cycle"
    );
    for guard in &guards {
        let statements = &builder.blocks[guard.block].statements;
        assert!(
            statements.iter().all(|statement| {
                !matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Local(assigned), .. },
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Sub, .. }, .. },
                        ..
                    } if *assigned == brink
                )
            }),
            "guard block {} only reads the settled brink, never re-derives it",
            guard.block
        );
    }
    let (sign_branch, sign_temp) = guard_sign_branch(builder, &guards);
    let sign_defined = defining_block(builder, sign_temp)
        .unwrap_or_else(|| panic!("the guard's sign temp {sign_temp:?} has exactly one definition"));
    assert_ne!(
        sign_branch, sign_defined,
        "the sign branch reads a hoisted sign, not a local test"
    );
    assert!(
        !reaches(builder, advance, sign_defined),
        "the guard's stride-sign test sits outside the walk's cycle"
    );
}

fn assert_guarded_walk(builder: &FunctionBuilder<'_>) {
    assert_guarded_at_edges(builder, i64::MIN, i64::MAX);
}

/// Whether the walk tests its stride's sign anywhere (`stride > 0` or
/// `stride < 0` against a literal zero).
fn tests_stride_sign(builder: &FunctionBuilder<'_>, stride: MirLocalId) -> bool {
    builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Gt | MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(lhs), .. }),
                            rhs: MirOperand::Constant(MirConstant::Int(0)),
                        },
                        ..
                    },
                    ..
                } if *lhs == stride
            )
        })
}

/// An ascending walk guards its add once, at the carrier's top edge, with
/// the brink settled before the walk and no stride-sign test anywhere.
fn assert_ascending_guard_at(builder: &FunctionBuilder<'_>, carrier_max: i64) {
    let (advance, counter, stride) = advance_block(builder);
    let (guards, brink) = guards_of(builder, advance, counter);
    let [guard] = &guards[..] else {
        panic!("an ascending walk guards its add once: {guards:?}");
    };
    assert!(
        matches!(guard.op, MirBinOp::Gt),
        "the guard tests the counter past the top brink"
    );
    assert!(!reaches(builder, guard.exit, advance), "the guard exit leaves the walk");
    assert_eq!(
        brink_edges(builder, brink),
        [carrier_max],
        "the brink starts at the top edge only"
    );
    let reduction = brink_reduction(builder, brink, stride).expect("the brink is reduced by the stride once");
    assert!(
        !reaches(builder, advance, reduction),
        "the brink reduction sits outside the walk's cycle"
    );
    assert!(
        !tests_stride_sign(builder, stride),
        "an ascending walk never tests its stride's sign"
    );
}

#[test]
fn range_reduction_evaluates_bounds_and_step_before_explicit_identity() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let start_call = DefId(101);
    let end_call = DefId(102);
    let step_call = DefId(103);
    let identity_call = DefId(104);
    let call = |definition, id| {
        let callee = HirExpression {
            id: HirId(id + 100),
            kind: HirExpressionKind::Path(definition),
            ty: None,
            span: Span::default(),
        };
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
            ty: Some(integer),
            span: Span::default(),
        }
    };
    let start = call(start_call, 1);
    let end = call(end_call, 2);
    let step = call(step_call, 3);
    let identity = call(identity_call, 4);
    let source = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(start),
            end: Box::new(end),
            step: Some(Box::new(step)),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span: Span::default(),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(6),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Path(BINDER),
                ty: Some(integer),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let binding = (BINDER, ITEM);
    let expression = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(integer),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Max,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: Some(&identity),
            conversion: None,
            expr: &expression,
        })
        .expect("range reduction lowers");

    let calls: Vec<_> = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } => Some(*source),
            _ => None,
        })
        .collect();
    assert_eq!(calls, [start_call, end_call, step_call, identity_call]);

    let identity_block = builder
        .blocks
        .iter()
        .position(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. }
                        if *source == identity_call
                )
            })
        })
        .expect("identity has a materialized call");
    let (advance, _, _) = advance_block(&builder);
    assert!(reaches(&builder, 0, identity_block), "source setup reaches the identity");
    assert!(reaches(&builder, identity_block, advance), "identity precedes the range walk");
    assert!(
        !reaches(&builder, advance, identity_block),
        "no back edge re-evaluates the identity"
    );
}

#[test]
fn bodyless_range_reduction_folds_the_counter_without_a_source_binder() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(4, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Inclusive,
            implied_start: false,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let reduction = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: match &reduction.kind {
                HirExpressionKind::Reduction { source, .. } => source,
                _ => unreachable!(),
            },
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &reduction,
        })
        .expect("bodyless range reduction lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(_),
                                rhs: MirOperand::Place(_),
                            },
                            ..
                        },
                        ..
                    }
                )
            }),
        "the range counter is folded into the accumulator"
    );
}

#[test]
fn range_increment_stops_before_out_of_bound() {
    // The corpus walk: eight values to the inclusive i64 endpoint with the
    // default stride. The literal bounds ascend, so the top edge guards the
    // add.
    let types = TypeTable::new();
    let edge = lower_range_walk(
        &types,
        9_223_372_036_854_775_800,
        9_223_372_036_854_775_807,
        None,
        HirRangeKind::Inclusive,
        None,
        true,
    );
    assert_ascending_guard_at(&edge, i64::MAX);

    // A written stride overshooting the endpoint needs the same guard, for
    // inclusive and exclusive bounds alike.
    let stride = lower_range_walk(
        &types,
        0,
        9_223_372_036_854_775_807,
        Some(4),
        HirRangeKind::Exclusive,
        None,
        true,
    );
    assert_ascending_guard_at(&stride, i64::MAX);

    // An inverted head is empty but retains the ascending carrier guard.
    let inverted = lower_range_walk(&types, 8, 0, None, HirRangeKind::Inclusive, None, true);
    assert_ascending_guard_at(&inverted, i64::MAX);
}

#[test]
fn ordinary_host_ranges_use_ascending_stride_walk() {
    let types = TypeTable::new();
    let walk = lower_range_walk_for_role(&types, 0, 4, None, HirRangeKind::Exclusive, None, true, None);
    let (_, _, stride) = advance_block(&walk);
    assert!(!tests_stride_sign(&walk, stride), "ordinary ranges do not split on stride sign");
}

/// An exclusive ascending unit walk admits only counters below its bound, so
/// the next counter always fits the carrier: the add is plain, and the walk
/// never tests its stride's sign.
#[test]
fn an_exclusive_ascending_unit_walk_is_unguarded() {
    let types = TypeTable::new();
    for step in [None, Some(1)] {
        let walk = lower_range_walk(&types, 0, 4, step, HirRangeKind::Exclusive, None, true);
        assert_unguarded_walk(&walk);
        let (_, _, stride) = advance_block(&walk);
        assert!(
            !tests_stride_sign(&walk, stride),
            "an ascending walk never tests its stride's sign"
        );
    }
}

/// An `i32`-carried walk guards at its own carrier edges. A device kernel
/// coordinate counter walks an `i32` carrier, where an `i64`-edge brink
/// constant is not representable: a backend that truncates it flips the
/// guard's sign, and the walk rejects every advance.
#[test]
fn range_increment_guards_at_the_counter_s_own_carrier_width() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let ascending = lower_range_walk(&types, 0, 3, None, HirRangeKind::Inclusive, Some(i32_ty), true);
    assert_ascending_guard_at(&ascending, i64::from(i32::MAX));
    let inverted = lower_range_walk(&types, 3, 0, None, HirRangeKind::Exclusive, Some(i32_ty), true);
    assert_unguarded_walk(&inverted);
}

#[test]
fn range_increment_guards_at_the_unsigned_u64_edge() {
    let mut types = TypeTable::new();
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    for step in [None, Some(2)] {
        let walk = lower_range_walk(
            &types,
            u64::MAX - 1,
            u64::MAX,
            step,
            HirRangeKind::Inclusive,
            Some(u64_ty),
            true,
        );
        let (advance, counter, stride) = advance_block(&walk);
        assert_ne!(counter, stride);
        let (guards, brink) = guards_of(&walk, advance, counter);
        assert_eq!(guards.len(), 1, "an ascending walk guards only the top edge");
        let edges = walk
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(local), projections },
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(edge))), .. },
                } if *local == brink && projections.is_empty() => Some(*edge),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut edges = edges;
        edges.sort_unstable();
        assert_eq!(edges, [u64::MAX], "the u64 top edge must use an unsigned MIR constant");
        assert!(
            !reaches(
                &walk,
                advance,
                brink_reduction(&walk, brink, stride).expect("one brink reduction")
            ),
            "the guard setup stays outside the increment cycle"
        );
    }
}

/// Whether any block of the walk materializes an `i64::MAX`/`i64::MIN`
/// constant (the hoisted brink's edge operands).
fn mentions_i64_edge(builder: &FunctionBuilder<'_>) -> bool {
    builder.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MAX | i64::MIN))),
                        ..
                    },
                    ..
                }
            )
        })
    })
}

/// Assert the walk's advance add is unguarded: every predecessor of the
/// advance block reaches it by a plain `goto` (no carrier-headroom branch).
fn assert_unguarded_walk(builder: &FunctionBuilder<'_>) {
    let (advance, counter, stride) = advance_block(builder);
    assert_ne!(counter, stride, "the counter and stride are distinct locals");
    let advance_id = MirBlockId(u32::try_from(advance).expect("block id fits u32"));
    for (index, block) in builder.blocks.iter().enumerate() {
        if !block_successors(block).contains(&advance_id) {
            continue;
        }
        let Some(terminator) = block.terminator.as_ref() else {
            panic!("advance predecessor {index} must be terminated");
        };
        assert!(
            matches!(terminator.kind, MirTerminatorKind::Goto(_)),
            "advance predecessor {index} must fall through by goto, not a guard branch"
        );
    }
    assert!(!mentions_i64_edge(builder), "no widened edge constant is materialized");
}

/// An `inf` binder never carries the increment guard (ruling 43): its `+
/// step` is exact past the 64-bit edges, so no carrier edge bounds the walk
/// and the advance is the plain add.
#[test]
fn range_increment_on_an_inf_binder_is_a_plain_add() {
    let mut types = TypeTable::new();
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let walk = lower_range_walk(&types, 0, 3, None, HirRangeKind::Exclusive, Some(inf_ty), true);
    assert_unguarded_walk(&walk);
}

/// Resource classification substitutes generic nominal fields, caches shared type graphs, and
/// treats an unresolved resource path conservatively.
#[test]
fn generic_nominal_fields_instantiate_for_resource_classification_and_cache_results() {
    let mut types = TypeTable::new();
    let resource_def = DefId(901);
    let wrapper_def = DefId(902);
    let parameter = Symbol(903);
    let resource_ty = types.intern(Type::Struct(resource_def));
    let wrapper_base = types.intern(Type::Struct(wrapper_def));
    let parameter_ty = types.intern(Type::Param(parameter));
    let wrapper_ty = types.intern(Type::Applied(wrapper_base, vec![radix_types::AppliedArg::Type(resource_ty)]));

    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    builder.context.frozen_mut().dispatch.struct_type_params = FxHashMap::from_iter([(wrapper_def, vec![parameter])]);
    builder.context.body_tables_mut().struct_field_types = FxHashMap::from_iter([(
        wrapper_def,
        FxHashMap::from_iter([(Symbol(904), MirType::semantic(parameter_ty))]),
    )]);

    assert!(builder.mir_type_bears_resource(MirType::semantic(wrapper_ty)));
    let memoized_types = builder.aux.resource_type_cache.len();
    assert!(
        memoized_types >= 2,
        "the nominal application and instantiated resource are memoized"
    );
    assert!(builder.mir_type_bears_resource(MirType::semantic(wrapper_ty)));
    assert_eq!(
        builder.aux.resource_type_cache.len(),
        memoized_types,
        "repeated queries reuse the cache"
    );
}

#[test]
fn classifier_caches_shared_type_dags_and_fails_open_for_deep_resources() {
    let mut types = TypeTable::new();
    let resource_def = DefId(905);
    let resource_ty = types.intern(Type::Struct(resource_def));
    let mut deep_resource = resource_ty;
    for _ in 0..32 {
        deep_resource = types.intern(Type::Option(deep_resource));
    }
    let mut shared_tree = types.primitive(Primitive::Int);
    for _ in 0..32 {
        shared_tree = types.intern(Type::Tuple(vec![shared_tree, shared_tree]));
    }

    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    assert!(builder.mir_type_bears_resource(MirType::semantic(deep_resource)));
    let cache_after_resource = builder.aux.resource_type_cache.len();
    assert!(!builder.mir_type_bears_resource(MirType::semantic(shared_tree)));
    let cache_after_dag = builder.aux.resource_type_cache.len();
    assert_eq!(
        cache_after_dag - cache_after_resource,
        33,
        "each unique DAG node is classified once"
    );
    assert!(!builder.mir_type_bears_resource(MirType::semantic(shared_tree)));
    assert_eq!(
        builder.aux.resource_type_cache.len(),
        cache_after_dag,
        "a repeated root is a memo hit"
    );
}

#[test]
fn loop_exit_scope_rebalancing_keeps_enclosing_resource_and_releases_inner_once() {
    for (case, exit_kind) in [HirStatementKind::Break, HirStatementKind::Continue]
        .into_iter()
        .enumerate()
    {
        let mut types = TypeTable::new();
        let resource_def = DefId(911);
        let local_def = DefId(912);
        let resource_ty = types.intern(Type::Struct(resource_def));
        let mut builder = FunctionBuilder::new(&types);
        builder.context.frozen_mut().channels.sermo = Some(resource_def);
        let entry = builder.fresh_block(Span::default());
        let target = builder.fresh_block(Span::default());
        builder.switch_to(entry);

        builder.begin_resource_scope();
        let enclosing_temp = builder.push_temp(MirType::semantic(resource_ty), Span::default());
        builder.scopes.breakables.push(BreakableContext {
            perge_target: Some(target),
            rumpe_target: target,
            rumpe_used: false,
            resource_depth: builder.scopes.resource_scopes.len(),
            hir_id: None,
        });
        let local = HirLocal {
            def_id: local_def,
            name: Symbol(913),
            ty: Some(resource_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        };
        let declaration = HirStatement { id: HirId(914), kind: HirStatementKind::Local(local), span: Span::default() };
        let exit = HirStatement { id: HirId(915), kind: exit_kind, span: Span::default() };
        let body = HirBlock::simple(vec![declaration, exit], None, Span::default());

        HirVisitor::visit_block(&mut builder, &body);

        assert_eq!(
            builder.scopes.resource_scopes.len(),
            1,
            "case {case}: loop exits must retain the outer scope"
        );
        assert_eq!(builder.scopes.resource_scopes[0].temps, vec![enclosing_temp]);
        let local_slot = builder.bindings[&local_def].local;
        let releases = builder.blocks[entry.0 as usize]
            .statements
            .iter()
            .filter(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall {
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::ReleaseStorage),
                            args,
                            ..
                        },
                        ..
                    } if args == &[MirOperand::Place(MirPlace::local(local_slot))]
                )
            })
            .count();
        assert_eq!(releases, 1, "case {case}: each loop exit releases its inner resource once");
    }
}

#[test]
fn trap_error_edge_releases_body_resources_without_popping_normal_path_state() {
    let mut types = TypeTable::new();
    let resource_def = DefId(931);
    let resource_ty = types.intern(Type::Struct(resource_def));
    let text_ty = types.primitive(Primitive::String);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    let error_block = builder.fresh_block(Span::default());
    builder.switch_to(error_block);
    builder.begin_resource_scope();
    let resource_temp = builder.push_temp(MirType::semantic(resource_ty), Span::default());
    let destination = builder.push_temp(MirType::semantic(text_ty), Span::default());
    let payload = builder.push_temp(MirType::semantic(text_ty), Span::default());
    let trap = TrapContext {
        destination: MirPlace::temp(destination),
        join_block: builder.fresh_block(Span::default()),
        error_paths: true,
        depth: 1,
        carrier: TrapCarrier::RawError,
        resource_depth: 0,
    };

    builder.store_trapped_error(&trap, MirOperand::Temp(payload), MirType::semantic(text_ty), Span::default());

    let released_at = builder.blocks[error_block.0 as usize]
        .statements
        .iter()
        .position(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::ReleaseStorage),
                        args,
                        ..
                    },
                    ..
                } if args == &[MirOperand::Temp(resource_temp)]
            )
        })
        .expect("the trap edge releases the resource");
    let stored_at = builder.blocks[error_block.0 as usize]
        .statements
        .iter()
        .position(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                    value: MirValue {
                        kind: MirValueKind::Operand(MirOperand::Temp(value)),
                        ..
                    },
                } if *temp == destination && projections.is_empty() && *value == payload
            )
        })
        .expect("the trapped payload is assigned to its destination");
    assert!(
        stored_at < released_at,
        "store the trapped payload before releasing its source storage"
    );
    assert_eq!(
        builder.scopes.resource_scopes.len(),
        1,
        "edge cleanup must preserve normal-path scope state"
    );
}

#[test]
fn trap_body_scope_releases_resource_after_storing_the_trapped_payload() {
    let mut types = TypeTable::new();
    let resource_def = DefId(941);
    let local_def = DefId(942);
    let resource_ty = types.intern(Type::Struct(resource_def));
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let destination = builder.push_temp(MirType::semantic(resource_ty), Span::default());
    let trap_join = builder.fresh_block(Span::default());
    builder.scopes.traps.push(TrapContext {
        destination: MirPlace::temp(destination),
        join_block: trap_join,
        error_paths: false,
        depth: 1,
        carrier: TrapCarrier::RawError,
        resource_depth: 0,
    });

    let local = HirLocal {
        def_id: local_def,
        name: Symbol(943),
        ty: Some(resource_ty),
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let payload = HirExpression {
        id: HirId(944),
        kind: HirExpressionKind::Path(local_def),
        ty: Some(resource_ty),
        span: Span::default(),
    };
    let thrown = HirExpression {
        id: HirId(946),
        kind: HirExpressionKind::Throw(Box::new(payload)),
        ty: Some(vacuum),
        span: Span::default(),
    };
    let body = HirBlock::simple(
        vec![
            HirStatement { id: HirId(945), kind: HirStatementKind::Local(local), span: Span::default() },
            HirStatement { id: HirId(947), kind: HirStatementKind::Expr(thrown), span: Span::default() },
        ],
        None,
        Span::default(),
    );
    let unused_destination = builder.push_temp(MirType::semantic(vacuum), Span::default());

    builder
        .lower_block_to_destination_in_resource_scope(
            &body,
            MirPlace::temp(unused_destination),
            MirType::semantic(vacuum),
            Span::default(),
        )
        .expect("trap body lowering succeeds");
    let trap = builder
        .scopes
        .traps
        .pop()
        .expect("trap context remains installed while lowering its body");
    builder.drop_inner_resource_scopes(trap.resource_depth);

    let local_slot = builder.bindings[&local_def].local;
    let statements = &builder.blocks[entry.0 as usize].statements;
    let store = statements
        .iter()
        .position(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(source), projections: source_projections })), .. },
                } if *temp == destination && projections.is_empty() && *source == local_slot && source_projections.is_empty()
            )
        })
        .expect("the resource payload is stored into the trap destination");
    let release = statements
        .iter()
        .position(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::ReleaseStorage),
                        args,
                        ..
                    },
                    ..
                } if args == &[MirOperand::Place(MirPlace::local(local_slot))]
            )
        })
        .expect("the trap edge releases its inner resource local");
    assert!(
        store < release,
        "trap-edge cleanup must not clear its payload before storing it"
    );
    assert_eq!(
        builder.scopes.resource_scopes.len(),
        0,
        "the completed capture drops body scope records"
    );
}

#[test]
fn loop_control_edges_reuse_body_resource_records_on_later_iterations() {
    let mut types = TypeTable::new();
    let resource_def = DefId(951);
    let resource_ty = types.intern(Type::Struct(resource_def));
    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    let first_iteration = builder.fresh_block(Span::default());
    let second_iteration = builder.fresh_block(Span::default());
    builder.switch_to(first_iteration);

    builder.begin_resource_scope();
    let enclosing_temp = builder.push_temp(MirType::semantic(resource_ty), Span::default());
    let loop_depth = builder.scopes.resource_scopes.len();
    builder.begin_resource_scope();
    let body_temp = builder.push_temp(MirType::semantic(resource_ty), Span::default());
    builder.scopes.breakables.push(BreakableContext {
        perge_target: Some(second_iteration),
        rumpe_target: second_iteration,
        rumpe_used: false,
        resource_depth: loop_depth,
        hir_id: None,
    });

    builder.lower_perge(Span::default());
    assert_eq!(
        builder.scopes.resource_scopes.len(),
        2,
        "continue emission must retain lexical records"
    );
    assert_eq!(builder.scopes.resource_scopes[0].temps, vec![enclosing_temp]);
    assert_eq!(builder.scopes.resource_scopes[1].temps, vec![body_temp]);

    builder.switch_to(second_iteration);
    builder.lower_rumpe(Span::default());
    assert_eq!(
        builder.scopes.resource_scopes.len(),
        2,
        "the later exit still sees the same body records"
    );
    for block in [first_iteration, second_iteration] {
        let released = builder.blocks[block.0 as usize]
            .statements
            .iter()
            .filter(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall {
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::ReleaseStorage),
                            args,
                            ..
                        },
                        ..
                    } if args == &[MirOperand::Temp(body_temp)]
                )
            })
            .count();
        assert_eq!(released, 1, "each distinct loop exit releases the body resource once");
    }
}

/// `MirLoweringOptions::default()` and `FunctionBuilder::new` pin
/// `RangeGuardI64Edges::Guard` as the single canonical observable MIR contract
/// for default `numerus` range walks.
#[test]
fn canonical_default_range_walk_guards_i64_edges() {
    assert_eq!(MirLoweringOptions::default().range_guard_i64_edges, RangeGuardI64Edges::Guard);
    assert!(FunctionBuilderContext::empty().uses_range_guard_i64_edges());

    let types = TypeTable::new();
    let walk = lower_range_walk(&types, 0, 4, None, HirRangeKind::Inclusive, None, true);
    assert_ascending_guard_at(&walk, i64::MAX);
}

/// Legacy `RangeGuardI64Edges::Omit` lowering (retained temporarily for #778
/// while protocol and cache-stamp flags are retired) leaves the default
/// `numerus` walk unguarded.
#[test]
fn range_increment_without_i64_edge_constants_walks_unguarded() {
    let types = TypeTable::new();
    // Small bounds, so the only possible `i64` edge constant in the walk is
    // the omitted guard's headroom operand (the end literal itself would be
    // one at the i64 edge).
    let walk = lower_range_walk(&types, 0, 4, None, HirRangeKind::Exclusive, None, false);
    assert_unguarded_walk(&walk);
}

/// Bodyless floating-point matrix reductions use the portable sequential fold:
/// the `FilumReduce` runtime helper only accepts tensor sources.
#[test]
fn host_kernel_bodyless_matrix_sum_uses_sequential_fold() {
    let mut types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let columns = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
    let matrix = types.matrix_with_shape(fractus, shape);
    let source_def = DefId(211);
    let source = HirExpression {
        id: HirId(212),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(matrix),
        span: Span::default(),
    };
    let result = HirExpression {
        id: HirId(213),
        kind: HirExpressionKind::Path(DefId(214)),
        ty: Some(fractus),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(matrix), false);

    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &result,
    });

    assert!(lowered.is_some(), "matrix sum should lower through the sequential fold");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

/// A field walk over a record with no instance fields unrolls to zero steps.
/// The entry block must still reach the shared exit instead of being abandoned
/// open when the frontier switches to it.
#[test]
fn empty_field_walk_terminates_its_entry_into_the_exit() {
    let mut types = TypeTable::new();
    let empty = types.record(Vec::new());
    let vacuum = types.primitive(Primitive::Void);
    let source_def = DefId(401);
    let name_binding = DefId(402);
    let value_binding = DefId(403);
    let source = HirExpression {
        id: HirId(401),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(empty),
        span: Span::default(),
    };
    let result =
        HirExpression { id: HirId(402), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(empty), false);

    let lowered = builder.lower_itera_campi_expr(&source, name_binding, value_binding, &[], &result);

    assert!(lowered.is_some(), "an empty field walk lowers to the shared exit");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let terminator = builder.blocks[entry.0 as usize]
        .terminator
        .as_ref()
        .expect("the stepping entry block is terminated even with no steps");
    let MirTerminatorKind::Goto(target) = &terminator.kind else {
        panic!("an empty walk jumps to the exit: {:?}", terminator.kind);
    };
    assert_eq!(
        Some(*target),
        builder.storage.frontier.current(),
        "the empty walk jumps to the open exit block the continuation uses"
    );
}

/// A heterogeneous record walk binds each value slot at its own field type
/// and chains every unrolled body through the shared continuation.
#[test]
fn field_walk_steps_bind_each_field_at_its_own_type() {
    let mut types = TypeTable::new();
    let textus = types.primitive(Primitive::String);
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let sym_a = Symbol(410);
    let sym_b = Symbol(411);
    let record = types.record(vec![(sym_a, textus), (sym_b, numerus)]);
    let source_def = DefId(412);
    let name_binding = DefId(413);
    let value_binding = DefId(414);
    let source = HirExpression {
        id: HirId(410),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(record),
        span: Span::default(),
    };
    let result =
        HirExpression { id: HirId(411), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let steps = [sym_a, sym_b].map(|name| radix_hir::HirFieldStep {
        name,
        body: Box::new(HirBlock::simple(Vec::new(), None, Span::default())),
    });
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(record), false);

    let lowered = builder.lower_itera_campi_expr(&source, name_binding, value_binding, &steps, &result);

    assert!(lowered.is_some(), "the two-field walk lowers");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let entry_terminator = builder.blocks[entry.0 as usize]
        .terminator
        .as_ref()
        .expect("entry terminator");
    let MirTerminatorKind::Goto(mut step_block) = entry_terminator.kind else {
        panic!("entry jumps to the first field step: {:?}", entry_terminator.kind);
    };
    for (index, (name, field_ty)) in [(sym_a, textus), (sym_b, numerus)].into_iter().enumerate() {
        let step_locals = builder
            .storage
            .locals
            .iter()
            .filter(|local| local.name == Some(name))
            .collect::<Vec<_>>();
        assert_eq!(step_locals.len(), 1, "one value local for field {name:?}");
        assert_eq!(step_locals[0].ty, MirType::semantic(field_ty));
        let terminator = builder.blocks[step_block.0 as usize]
            .terminator
            .as_ref()
            .expect("each field body ends in a terminator");
        let MirTerminatorKind::Goto(next) = terminator.kind else {
            panic!("field step jumps to the next block: {:?}", terminator.kind);
        };
        if index + 1 == steps.len() {
            assert_eq!(
                Some(next),
                builder.storage.frontier.current(),
                "the final step jumps to the shared exit"
            );
        } else {
            step_block = next;
        }
    }
    assert!(
        builder.storage.locals.iter().all(|local| !matches!(
            types.get(local.ty.semantic_id()),
            Type::Union(_) | Type::Primitive(Primitive::Value)
        )),
        "field-walk locals retain concrete semantic types"
    );
}

#[test]
fn lockstep_reduction_refuses_by_name_without_lowering_the_source() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let extra = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(4, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Inclusive,
            implied_start: false,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let source = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Path(DefId(20)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let lockstep = HirReductionLockstep { source: extra, binding: (DefId(9), Symbol(11)), raw_binding: None };
    let reduction = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: vec![lockstep],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let HirExpressionKind::Reduction { lockstep, source, .. } = &reduction.kind else {
        unreachable!()
    };
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source,
        lockstep,
        coordinates: &[],
        group: None,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &reduction,
    });
    assert!(lowered.is_none(), "a lockstep reduction does not lower");
    assert_eq!(builder.errors.len(), 1, "one named refusal: {:?}", builder.errors);
    assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
    // The single source stays unlowered: no range walk, no fold, no statements.
    let entry = &builder.blocks[entry.0 as usize];
    assert!(
        entry.statements.is_empty(),
        "the single source must not be lowered: {:?}",
        entry.statements
    );
}

// Direct-builder backstops for shapes that qualification does not admit. These
// have bodies so a bodyless-head refusal cannot mask either guard.
#[test]
fn lockstep_reduction_refuses_mixed_and_converted_extras_before_lowering() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(4, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    for converted in [false, true] {
        let extra_source = HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::Path(DefId(20)),
            ty: Some(tensor),
            span: Span::default(),
        };
        let lockstep = [HirReductionLockstep {
            source: extra_source,
            binding: (DefId(9), Symbol(11)),
            raw_binding: converted.then_some((DefId(10), Symbol(12))),
        }];
        let expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let result = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &lockstep,
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&(DefId(8), Symbol(10))),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        });
        assert!(result.is_none(), "unsupported extra must not lower (converted={converted})");
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn implied_ranges_force_direction_without_proving_an_unknown_step_positive() {
    use super::range_loop::{RangeFacts, StepFact};

    let explicit =
        RangeFacts { step: StepFact::Unknown, ascends: None, ascending_only: false, specialize_direction: false };
    assert!(!explicit.ascending_walk());

    let implied = explicit.with_ascending_only();
    assert!(implied.ascending_walk());
    assert!(!implied.positive_step());
}

/// `-{magnitude}` as a signed literal fixture (integer literals carry
/// unsigned magnitudes, so a negative bound is a negation of one).
fn neg_int_literal(magnitude: u64, ty: TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(int_literal(magnitude, ty, id))),
        ty: Some(ty),
        span: Span::default(),
    }
}

/// Lower `for exclusive/usque <end> [per <step>] let i { }` with the implied
/// zero start (`implied_start: true`) on the default carrier.
fn lower_implied_range_walk(
    types: &TypeTable,
    end: HirExpression,
    step: Option<HirExpression>,
    kind: HirRangeKind,
) -> FunctionBuilder<'_> {
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(types);
    // A signed parameter stands in for an authored dynamic stride or bound.
    builder.add_param(DefId(71), Symbol(72), numerus, HirParamMode::Owned, Span::default());
    builder.add_param(DefId(73), Symbol(74), numerus, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let iter = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, numerus, HirId(1))),
            end: Box::new(end),
            step: step.map(Box::new),
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind,
            implied_start: true,
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    let expression = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: BINDER,
            binding_name: ITEM,
            binding_ty: None,
            iter: Box::new(iter),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let HirExpressionKind::For { iter, body, .. } = &expression.kind else {
        panic!("fixture is an itera expression");
    };
    builder
        .lower_itera_expr(HirForMode::Range, &[], BINDER, ITEM, false, iter, body, &expression)
        .expect("implied range walk lowers");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    builder
}

/// Whether any block of the walk raises the run-time panic intrinsic.
fn has_panic(builder: &FunctionBuilder<'_>) -> bool {
    builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
            )
        })
}

/// Whether the walk negates its settled stride local anywhere (the
/// descending-arm orientation an implied walk must never take).
fn negates_stride(builder: &FunctionBuilder<'_>, stride: MirLocalId) -> bool {
    builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Unary {
                            op: MirUnOp::Neg,
                            operand: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. }),
                        },
                        ..
                    },
                    ..
                } if *local == stride
            )
        })
}

/// Whether any block stores the constant `-1` into a local (the descending
/// default stride an implied walk must never take).
fn stores_negative_unit_stride(builder: &FunctionBuilder<'_>) -> bool {
    builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(_), projections },
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))), .. },
                } if projections.is_empty()
            )
        })
}

/// Pin the comparison and both edges of an ascending admission for one axis.
fn assert_ascending_admission(
    builder: &FunctionBuilder<'_>,
    counter: MirLocalId,
    kind: HirRangeKind,
    advance: usize,
) -> (usize, MirLocalId) {
    let expected = match kind {
        HirRangeKind::Exclusive => MirBinOp::Lt,
        HirRangeKind::Inclusive => MirBinOp::LtEq,
    };
    let heads: Vec<_> = builder
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            let MirTerminatorKind::Branch { condition: MirOperand::Temp(test), then_block, else_block } =
                &block.terminator.as_ref()?.kind
            else {
                return None;
            };
            let bound =
                block
                    .statements
                    .iter()
                    .find_map(|statement| match &statement.kind {
                        MirStatementKind::Assign {
                            place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                            value:
                                MirValue {
                                    kind:
                                        MirValueKind::Binary {
                                            op,
                                            lhs:
                                                MirOperand::Place(MirPlace {
                                                    base: MirPlaceBase::Local(lhs),
                                                    projections: lp,
                                                }),
                                            rhs:
                                                MirOperand::Place(MirPlace {
                                                    base: MirPlaceBase::Local(rhs),
                                                    projections: rp,
                                                }),
                                        },
                                    ..
                                },
                        } if temp == test
                            && projections.is_empty()
                            && *op == expected
                            && *lhs == counter
                            && *rhs != counter
                            && lp.is_empty()
                            && rp.is_empty() =>
                        {
                            Some(*rhs)
                        }
                        _ => None,
                    })?;
            Some((index, *then_block, *else_block, bound))
        })
        .collect();
    let [(head, body, exit, bound)] = heads.as_slice() else {
        panic!("expected one ascending admission for {counter:?}: {heads:?}")
    };
    assert!(reaches(builder, body.0 as usize, advance), "true edge enters the walk");
    // For a nested axis the exit may re-enter on an outer iteration; it must
    // not reach this axis's advance without first passing its admission again.
    let mut pending = vec![exit.0 as usize];
    let mut seen = vec![false; builder.blocks.len()];
    while let Some(block) = pending.pop() {
        if block == *head || seen[block] {
            continue;
        }
        seen[block] = true;
        assert_ne!(block, advance, "false edge exits this iteration");
        pending.extend(
            block_successors(&builder.blocks[block])
                .iter()
                .map(|id| id.0 as usize),
        );
    }
    (*head, *bound)
}

/// A negative implied bound runs zero times, so its CFG must still admit
/// ascending (`index < bound` only): no descending arm, no sign-split
/// default stride, no panic, and an unguarded exclusive unit add.
#[test]
fn an_implied_walk_with_a_negative_literal_bound_admits_ascending() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        let walk = lower_implied_range_walk(&types, neg_int_literal(3, numerus, HirId(2)), None, kind);
        // An inclusive implied walk can still count past its end, so only the
        // exclusive unit form drops its carrier guard entirely.
        if kind == HirRangeKind::Exclusive {
            assert_unguarded_walk(&walk);
        } else {
            assert_ascending_guard_at(&walk, i64::MAX);
        }
        let (advance, counter, stride) = advance_block(&walk);
        assert_ascending_admission(&walk, counter, kind, advance);
        assert!(
            !tests_stride_sign(&walk, stride),
            "an implied walk never splits its stride's sign"
        );
        assert!(
            !negates_stride(&walk, stride),
            "an implied walk never orients its stride downward"
        );
        assert!(!stores_negative_unit_stride(&walk));
        assert!(!has_panic(&walk), "a unit implied walk needs no stride trap");
    }
}

#[test]
fn inverted_explicit_walks_admit_only_ascending_and_validate_steps() {
    let types = TypeTable::new();
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        for step in [None, Some(2), Some(0)] {
            let walk = lower_range_walk_for_role(&types, 8, 0, step, kind, None, true, None);
            let (advance, counter, stride) = advance_block(&walk);
            assert_ascending_admission(&walk, counter, kind, advance);
            if step != Some(0) {
                assert!(!tests_stride_sign(&walk, stride));
            }
            assert!(!negates_stride(&walk, stride));
            assert!(!stores_negative_unit_stride(&walk));
            assert_eq!(has_panic(&walk), matches!(step, Some(0)));
        }
    }
}

/// A dynamic end is captured once, before the head, for either admission law.
#[test]
fn implied_dynamic_bound_is_captured_once_before_ascending_admission() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        let end = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: Some(numerus),
            span: Span::default(),
        };
        let walk = lower_implied_range_walk(&types, end, None, kind);
        let (advance, counter, _) = advance_block(&walk);
        let (head, bound) = assert_ascending_admission(&walk, counter, kind, advance);
        let parameter = walk.bindings[&DefId(71)].local;
        let stores: Vec<_> = walk.blocks.iter().enumerate().flat_map(|(block, data)| data.statements.iter().filter_map(move |statement| {
            matches!(&statement.kind, MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Local(local), projections },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(source), projections: source_projections })), .. },
            } if *local == bound && *source == parameter && projections.is_empty() && source_projections.is_empty()).then_some(block)
        })).collect();
        assert_eq!(stores, vec![0], "the bound is captured once at entry");
        assert!(!reaches(&walk, head, 0), "a back edge never evaluates the bound again");
        assert!(walk.blocks[0].statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Local(local), .. }, value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), .. } } if *local == counter)), "the head starts at zero");
        // The pinned comparison routes these entry values to the false edge,
        // except inclusive zero, which takes the true edge once.
        for (end, admitted) in [(-3, false), (0, kind == HirRangeKind::Inclusive)] {
            let comparison = if kind == HirRangeKind::Exclusive {
                0 < end
            } else {
                0 <= end
            };
            assert_eq!(comparison, admitted);
        }
    }
}

/// Pin the explicit-step validation branch, its operands and both CFG edges.
fn assert_step_checked_before_head(builder: &FunctionBuilder<'_>, head: usize, stride: MirLocalId) {
    let checks: Vec<_> =
        builder
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(index, block)| {
                let MirTerminatorKind::Branch { condition: MirOperand::Temp(test), then_block, else_block } =
                    &block.terminator.as_ref()?.kind
                else {
                    return None;
                };
                block.statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                value: MirValue { kind: MirValueKind::Binary {
                    op: MirBinOp::Gt,
                    lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), projections: lp }),
                    rhs: MirOperand::Constant(MirConstant::Int(0)),
                }, .. },
            } if temp == test && *local == stride && projections.is_empty() && lp.is_empty()
        )).then_some((index, *then_block, *else_block))
            })
            .collect();
    let [(check, positive, invalid)] = checks.as_slice() else {
        panic!("expected step positivity check: {checks:?}")
    };
    assert!(reaches(builder, 0, *check));
    let mut pending = vec![0];
    let mut seen = vec![false; builder.blocks.len()];
    while let Some(block) = pending.pop() {
        if block == *check || seen[block] {
            continue;
        }
        seen[block] = true;
        assert_ne!(block, head, "admission cannot bypass step validation");
        assert!(
            !block_successors(&builder.blocks[block]).is_empty(),
            "entry cannot exit before validation"
        );
        pending.extend(
            block_successors(&builder.blocks[block])
                .iter()
                .map(|id| id.0 as usize),
        );
    }
    assert!(reaches(builder, positive.0 as usize, head), "positive stride reaches admission");
    let trap = &builder.blocks[invalid.0 as usize];
    assert!(trap.statements.iter().any(|statement| matches!(&statement.kind,
        MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
        && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))] if *message == builder.context.diagnostics.range_step_not_positive)
    )), "nonpositive stride raises the range-step diagnostic");
    assert!(matches!(
        trap.terminator.as_ref().map(|t| &t.kind),
        Some(MirTerminatorKind::Unreachable)
    ));
    assert!(!reaches(builder, invalid.0 as usize, head));
    assert!(!reaches(builder, head, *check), "a back edge cannot re-evaluate the step");
}

/// Find the sole capture of a parameter into a local, and ensure the walk
/// cannot return to that evaluation block.
fn assert_parameter_capture(builder: &FunctionBuilder<'_>, parameter: DefId, destination: MirLocalId, head: usize) {
    let source = builder.bindings[&parameter].local;
    let stores: Vec<_> = builder.blocks.iter().enumerate().flat_map(|(index, block)| block.statements.iter().filter_map(move |statement| {
        matches!(&statement.kind, MirStatementKind::Assign {
            place: MirPlace { base: MirPlaceBase::Local(local), projections },
            value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(from), projections: fp })), .. },
        } if *local == destination && *from == source && projections.is_empty() && fp.is_empty()).then_some(index)
    })).collect();
    let [capture] = stores.as_slice() else {
        panic!("expected one parameter capture: {stores:?}")
    };
    assert_eq!(*capture, 0, "the parameter is captured in entry");
    assert!(reaches(builder, *capture, head));
    assert!(!reaches(builder, head, *capture));
}

/// An authored stride on an implied walk keeps its unconditional run-time
/// positivity check and trap, even when the bound is zero or negative and
/// the walk can run zero times (`for exclusive 0 step -2` traps).
#[test]
fn an_implied_walk_traps_a_nonpositive_authored_stride_before_admission() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    for end in [int_literal(0, numerus, HirId(2)), neg_int_literal(3, numerus, HirId(2))] {
        for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
            for step in [
                neg_int_literal(2, numerus, HirId(5)),
                int_literal(0, numerus, HirId(5)),
                HirExpression {
                    id: HirId(5),
                    kind: HirExpressionKind::Path(DefId(71)),
                    ty: Some(numerus),
                    span: Span::default(),
                },
            ] {
                let walk = lower_implied_range_walk(&types, end.clone(), Some(step), kind);
                assert!(has_panic(&walk), "the positivity trap survives an implied range head");
                let (advance, counter, stride) = advance_block(&walk);
                let (head, _) = assert_ascending_admission(&walk, counter, kind, advance);
                assert_step_checked_before_head(&walk, head, stride);
                assert!(!negates_stride(&walk, stride), "an implied walk never negates its stride");
                assert!(!stores_negative_unit_stride(&walk));
            }
        }
    }
}

#[test]
fn implied_walk_captures_distinct_dynamic_end_and_step_once() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let path = |id, def| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(integer),
        span: Span::default(),
    };
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        let walk = lower_implied_range_walk(&types, path(2, 71), Some(path(5, 73)), kind);
        let (advance, counter, stride) = advance_block(&walk);
        let (head, bound) = assert_ascending_admission(&walk, counter, kind, advance);
        assert_ne!(bound, stride);
        assert_parameter_capture(&walk, DefId(71), bound, head);
        assert_parameter_capture(&walk, DefId(73), stride, head);
        let entry = &walk.blocks[0].statements;
        let capture = |destination| {
            entry
                .iter()
                .position(|statement| {
                    matches!(&statement.kind,
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Local(local), projections }, .. }
                if *local == destination && projections.is_empty())
                })
                .expect("capture in entry")
        };
        assert!(capture(bound) < capture(stride), "end is evaluated before step");
        assert_step_checked_before_head(&walk, head, stride);
    }
}

/// A stepped implied walk keeps the carrier-headroom guard: only its top
/// edge is guarded, and the stride's sign is never tested.
#[test]
fn an_implied_stepped_walk_guards_only_its_top_edge() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let walk = lower_implied_range_walk(
        &types,
        int_literal(5, numerus, HirId(2)),
        Some(int_literal(2, numerus, HirId(5))),
        HirRangeKind::Exclusive,
    );
    assert_ascending_guard_at(&walk, i64::MAX);
    let (_, _, stride) = advance_block(&walk);
    assert!(!tests_stride_sign(&walk, stride));
}

/// Exercise the same entry contract through product and bodyless reduction lowering.
#[test]
fn implied_product_and_reduction_validate_step_before_admission() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let interval = types.intervallum(integer);
    let path = |id, def| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(integer),
        span: Span::default(),
    };
    for product in [false, true] {
        for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
            // Dynamic captures plus zero and negative endpoints with dynamic and invalid steps.
            for case in 0..7 {
                let end = match case {
                    0 => path(2, 71),
                    1 | 3 | 5 => int_literal(0, integer, HirId(2)),
                    _ => neg_int_literal(3, integer, HirId(2)),
                };
                let step = match case {
                    3 | 4 => neg_int_literal(2, integer, HirId(5)),
                    5 | 6 => int_literal(0, integer, HirId(5)),
                    _ => path(5, 73),
                };
                let source = HirExpression {
                    id: HirId(3),
                    kind: HirExpressionKind::Range {
                        descending: false,
                        start: Box::new(int_literal(0, integer, HirId(1))),
                        end: Box::new(end),
                        step: Some(Box::new(step)),
                        step_fact: radix_hir::HirRangeStepFact::Unknown,
                        kind,
                        implied_start: true,
                    },
                    ty: Some(interval),
                    span: Span::default(),
                };
                let mut builder = FunctionBuilder::new(&types);
                builder.add_param(DefId(71), Symbol(72), integer, HirParamMode::Owned, Span::default());
                builder.add_param(DefId(73), Symbol(74), integer, HirParamMode::Owned, Span::default());
                let entry = builder.fresh_block(Span::default());
                builder.switch_to(entry);
                if product {
                    let other = HirExpression {
                        id: HirId(10),
                        kind: HirExpressionKind::Range {
                            descending: false,
                            start: Box::new(int_literal(0, integer, HirId(11))),
                            end: Box::new(int_literal(2, integer, HirId(12))),
                            step: None,
                            step_fact: radix_hir::HirRangeStepFact::Absent,
                            kind: HirRangeKind::Exclusive,
                            implied_start: true,
                        },
                        ty: Some(interval),
                        span: Span::default(),
                    };
                    let ranges = vec![source, other];
                    let bindings = vec![(BINDER, ITEM), (DefId(32), Symbol(8))];
                    let body = HirBlock::simple(Vec::new(), None, Span::default());
                    let expression = HirExpression {
                        id: HirId(20),
                        kind: HirExpressionKind::ForRange {
                            ranges: ranges.clone(),
                            bindings: bindings.clone(),
                            body: body.clone(),
                            mutable: false,
                        },
                        ty: Some(vacuum),
                        span: Span::default(),
                    };
                    builder
                        .lower_itera_range_expr(&ranges, &bindings, false, &body, &expression)
                        .expect("product lowers");
                } else {
                    let expression = HirExpression {
                        id: HirId(20),
                        kind: HirExpressionKind::Reduction {
                            op: radix_hir::HirReductionOp::Sum,
                            source: Box::new(source.clone()),
                            lockstep: Vec::new(),
                            coordinates: Vec::new(),
                            walk_coordinates: Vec::new(),
                            group: None,
                            filum: None,
                            binding: None,
                            filter: None,
                            body: None,
                            identity: None,
                            mutable: false,
                            prelude: Vec::new(),
                            raw_binding: None,
                        },
                        ty: Some(integer),
                        span: Span::default(),
                    };
                    builder
                        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                            op: radix_hir::HirReductionOp::Sum,
                            source: &source,
                            lockstep: &[],
                            coordinates: &[],
                            group: None,
                            filum: None,
                            binding: None,
                            filter: None,
                            body: None,
                            identity: None,
                            conversion: None,
                            expr: &expression,
                        })
                        .expect("reduction lowers");
                }
                assert!(builder.errors.is_empty(), "{:?}", builder.errors);
                let advances: Vec<_> = (0..builder.blocks.len())
                    .filter_map(|index| {
                        advance_block_at(&builder, index).map(|(counter, stride)| (index, counter, stride))
                    })
                    .collect();
                // The first axis is the only one with an authored step.
                let (advance, counter, stride) = advances
                    .iter()
                    .copied()
                    .find(|(_, _, stride)| {
                        builder.blocks.iter().any(|block| {
                            block.statements.iter().any(|statement| {
                                matches!(&statement.kind,
                        MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Gt,
                            lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. }),
                            rhs: MirOperand::Constant(MirConstant::Int(0)), }, .. }, .. } if local == stride)
                            })
                        })
                    })
                    .expect("authored step has a positivity check");
                let (head, bound) = assert_ascending_admission(&builder, counter, kind, advance);
                assert_step_checked_before_head(&builder, head, stride);
                if case == 0 {
                    assert_ne!(bound, stride);
                    assert_parameter_capture(&builder, DefId(71), bound, head);
                    assert_parameter_capture(&builder, DefId(73), stride, head);
                }
            }
        }
    }
}

/// A bodyless implied reduction over a negative bound lowers the same
/// ascending admission as the loop form: the identity stays, the fold is
/// present, and no descending arm exists.
#[test]
fn a_bodyless_implied_reduction_over_a_negative_bound_walks_ascending() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(neg_int_literal(3, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Inclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let reduction = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: match &reduction.kind {
                HirExpressionKind::Reduction { source, .. } => source,
                _ => unreachable!(),
            },
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &reduction,
        })
        .expect("bodyless implied range reduction lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    let (advance, counter, stride) = advance_block(&builder);
    assert_ascending_admission(&builder, counter, HirRangeKind::Inclusive, advance);
    assert!(!tests_stride_sign(&builder, stride));
    assert!(!negates_stride(&builder, stride));
    assert!(!has_panic(&builder));
}

#[test]
fn an_empty_bodyless_implied_reduction_validates_its_step() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(neg_int_literal(3, integer, HirId(2))),
            step: Some(Box::new(neg_int_literal(2, integer, HirId(9)))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Inclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let reduction = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: match &reduction.kind {
                HirExpressionKind::Reduction { source, .. } => source,
                _ => unreachable!(),
            },
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &reduction,
        })
        .expect("bodyless implied range reduction lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    let (advance, counter, stride) = advance_block(&builder);
    assert_ascending_admission(&builder, counter, HirRangeKind::Inclusive, advance);
    assert!(!negates_stride(&builder, stride));
    assert!(has_panic(&builder));
    let trap = builder
        .blocks
        .iter()
        .position(|block| {
            block.statements.iter().any(|statement| {
                matches!(&statement.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                )
            })
        })
        .expect("step trap");
    assert!(reaches(&builder, entry.0 as usize, trap));
    let (head, _) = assert_ascending_admission(&builder, counter, HirRangeKind::Inclusive, advance);
    assert_step_check_before(&builder, entry.0 as usize, head, trap, stride);
    assert!(!reaches(&builder, head, trap), "step validation is outside the fold");
}

/// A range product whose second implied axis is proven empty lowers every
/// axis as an ascending walk: no trap, no negative default stride, and no
/// carrier guard on an exclusive unit axis.
#[test]
fn a_range_product_with_a_proven_empty_implied_axis_stays_ascending() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let ranges = vec![
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(11))),
                end: Box::new(int_literal(2, numerus, HirId(12))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(numerus),
            span: Span::default(),
        },
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(21))),
                end: Box::new(neg_int_literal(3, numerus, HirId(22))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(numerus),
            span: Span::default(),
        },
    ];
    let bindings = vec![(BINDER, ITEM), (DefId(32), Symbol(8))];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expression = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::ForRange { ranges: ranges.clone(), bindings: bindings.clone(), body, mutable: false },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let HirExpressionKind::ForRange { ranges, bindings, body, .. } = &expression.kind else {
        panic!("fixture is a range product");
    };
    builder
        .lower_itera_range_expr(ranges, bindings, false, body, &expression)
        .expect("implied range product lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(!has_panic(&builder));
    assert!(!stores_negative_unit_stride(&builder));
    // Each axis's advance add is reached by plain gotos only: an implied
    // product axis never grows a carrier guard or a sign branch.
    let adds: Vec<_> = (0..builder.blocks.len())
        .filter_map(|index| advance_block_at(&builder, index).map(|(counter, stride)| (index, counter, stride)))
        .collect();
    assert_eq!(adds.len(), 2, "both product axes advance their own counter: {adds:?}");
    for (advance, counter, _) in &adds {
        assert_ascending_admission(&builder, *counter, HirRangeKind::Exclusive, *advance);
        let advance_id = MirBlockId(u32::try_from(*advance).expect("block id fits u32"));
        for (index, block) in builder.blocks.iter().enumerate() {
            if !block_successors(block).contains(&advance_id) {
                continue;
            }
            let Some(terminator) = block.terminator.as_ref() else {
                panic!("advance predecessor {index} must be terminated");
            };
            assert!(
                matches!(terminator.kind, MirTerminatorKind::Goto(_)),
                "advance predecessor {index} must fall through by goto, not a guard branch"
            );
        }
    }
}

#[test]
fn range_product_stops_evaluating_extents_after_a_return() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    for (return_position, implied_start) in [(0, false), (1, false), (1, true), (2, false), (2, true)] {
        let returning = HirExpression {
            id: HirId(10),
            kind: HirExpressionKind::Block(HirBlock::simple(
                vec![HirStatement { id: HirId(11), kind: HirStatementKind::Return(None), span: Span::default() }],
                None,
                Span::default(),
            )),
            ty: Some(integer),
            span: Span::default(),
        };
        let call = HirExpression {
            id: HirId(12),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(13),
                    kind: HirExpressionKind::Path(DefId(101)),
                    ty: None,
                    span: Span::default(),
                }),
                Vec::new(),
                Vec::new(),
                None,
            ),
            ty: Some(integer),
            span: Span::default(),
        };
        let range = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(if return_position == 0 {
                    returning.clone()
                } else {
                    int_literal(0, integer, HirId(2))
                }),
                end: Box::new(if return_position == 0 {
                    call.clone()
                } else if return_position == 1 {
                    returning.clone()
                } else {
                    int_literal(0, integer, HirId(14))
                }),
                step: Some(Box::new(if return_position == 2 { returning } else { call.clone() })),
                step_fact: radix_hir::HirRangeStepFact::Unknown,
                kind: HirRangeKind::Exclusive,
                implied_start,
            },
            ty: Some(integer),
            span: Span::default(),
        };
        let later_range = HirExpression {
            id: HirId(15),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, integer, HirId(16))),
                end: Box::new(call),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Inclusive,
                implied_start: true,
            },
            ty: Some(integer),
            span: Span::default(),
        };
        let bindings = vec![(BINDER, ITEM), (DefId(32), Symbol(8))];
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expression = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::ForRange { ranges: vec![range, later_range], bindings, body, mutable: false },
            ty: Some(vacuum),
            span: Span::default(),
        };
        let HirExpressionKind::ForRange { ranges, bindings, body, .. } = &expression.kind else {
            unreachable!()
        };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        assert!(
            builder
                .lower_itera_range_expr(ranges, bindings, false, body, &expression)
                .is_none()
        );
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        assert!(matches!(
            builder.blocks[entry.0 as usize]
                .terminator
                .as_ref()
                .map(|t| &t.kind),
            Some(MirTerminatorKind::Return(None))
        ));
        assert!(
            !builder
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .any(|s| matches!(s.kind, MirStatementKind::Call { .. }))
        );
    }
}

#[test]
fn an_empty_implied_product_still_validates_later_axis_step() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let ranges = vec![
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(11))),
                end: Box::new(int_literal(0, numerus, HirId(12))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(numerus),
            span: Span::default(),
        },
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(21))),
                end: Box::new(neg_int_literal(3, numerus, HirId(22))),
                step: Some(Box::new(neg_int_literal(2, numerus, HirId(23)))),
                step_fact: radix_hir::HirRangeStepFact::Unknown,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(numerus),
            span: Span::default(),
        },
    ];
    let bindings = vec![(BINDER, ITEM), (DefId(32), Symbol(8))];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expression = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::ForRange { ranges: ranges.clone(), bindings: bindings.clone(), body, mutable: false },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let HirExpressionKind::ForRange { ranges, bindings, body, .. } = &expression.kind else {
        panic!("fixture is a range product");
    };
    builder
        .lower_itera_range_expr(ranges, bindings, false, body, &expression)
        .expect("implied range product lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    let traps: Vec<_> = builder
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(&statement.kind,
                        MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                    )
                })
                .then_some(index)
        })
        .collect();
    assert_eq!(traps.len(), 1, "the later step has a positivity trap");
    assert!(
        reaches(&builder, entry.0 as usize, traps[0]),
        "the trap is reachable before admitting the empty outer axis"
    );
    let adds: Vec<_> = (0..builder.blocks.len())
        .filter_map(|index| advance_block_at(&builder, index).map(|(counter, stride)| (index, counter, stride)))
        .collect();
    assert_eq!(adds.len(), 2);
    let stepped_stride = adds[1].2;
    for (advance, counter, stride) in adds {
        let (head, _) = assert_ascending_admission(&builder, counter, HirRangeKind::Exclusive, advance);
        assert_step_check_before(&builder, entry.0 as usize, head, traps[0], stepped_stride);
        assert!(!reaches(&builder, head, traps[0]), "step validation is not on a loop back edge");
        assert!(!negates_stride(&builder, stride));
    }
}

/// The plain local add advancing a counter, when block `index` holds one.
fn advance_block_at(builder: &FunctionBuilder<'_>, index: usize) -> Option<(MirLocalId, MirLocalId)> {
    let block = &builder.blocks[index];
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
        if let Some(LocalAdd { counter: lhs, stride }) = block.statements.iter().find_map(|statement| {
            let MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(reduced), projections: reduced_projections },
                value,
            } = &statement.kind
            else {
                return None;
            };
            (reduced_projections.is_empty() && reduced == sum).then(|| local_add(value))?
        }) {
            if lhs == *counter {
                return Some((*counter, stride));
            }
        }
    }
    None
}

#[test]
fn mixed_lockstep_collection_then_range_is_lowered() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let collection = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(6)))]),
        ty: Some(list),
        span: Span::default(),
    };
    let range = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, numerus, HirId(3))),
            end: Box::new(int_literal(2, numerus, HirId(4))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result = builder.lower_itera_lockstep_expr(
        &[collection, range],
        &[],
        &[(BINDER, ITEM), (DefId(32), Symbol(8))],
        &body,
        &expr,
    );
    assert!(result.is_some(), "{:?}", builder.errors);
    assert!(builder.errors.is_empty());
    assert!(!builder.blocks[entry.0 as usize].statements.is_empty());
}

#[test]
fn mixed_lockstep_later_range_is_lowered() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let collection = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(6)))]),
        ty: Some(list),
        span: Span::default(),
    };
    let range = implied_lockstep_source(-3, HirRangeKind::Inclusive, HirId(2), numerus, interval);
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result = builder.lower_itera_lockstep_expr(
        &[collection.clone(), collection, range],
        &[],
        &[(BINDER, ITEM), (DefId(32), Symbol(8)), (DefId(33), Symbol(9))],
        &body,
        &expr,
    );
    assert!(result.is_some(), "{:?}", builder.errors);
    assert!(builder.errors.is_empty());
    assert!(!builder.blocks[entry.0 as usize].statements.is_empty());
}

#[test]
fn mixed_lockstep_authored_step_is_lowered() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let collection = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(6)))]),
        ty: Some(list),
        span: Span::default(),
    };
    let mut range = implied_lockstep_source(-3, HirRangeKind::Inclusive, HirId(2), numerus, interval);
    if let HirExpressionKind::Range { step, .. } = &mut range.kind {
        *step = Some(Box::new(neg_int_literal(2, numerus, HirId(7))));
    }
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result = builder.lower_itera_lockstep_expr(
        &[collection, range],
        &[],
        &[(BINDER, ITEM), (DefId(32), Symbol(8))],
        &body,
        &expr,
    );
    assert!(result.is_some(), "{:?}", builder.errors);
    assert!(builder.errors.is_empty());
    assert!(!builder.blocks[entry.0 as usize].statements.is_empty());
}

/// Build an implied-zero range source with a literal bound.
fn implied_lockstep_source(
    end: i64,
    kind: HirRangeKind,
    id: HirId,
    numerus: radix_types::TypeId,
    interval: radix_types::TypeId,
) -> HirExpression {
    let end_literal = if end < 0 {
        neg_int_literal(end.unsigned_abs(), numerus, HirId(91))
    } else {
        int_literal(end.unsigned_abs(), numerus, HirId(91))
    };
    HirExpression {
        id,
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, numerus, HirId(90))),
            end: Box::new(end_literal),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    }
}

#[test]
fn bound_lockstep_range_is_refused_before_an_earlier_collection_is_lowered() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let referenced = types.reference(radix_types::SemanticMutability::Mutable, interval);
    for range_ty in [interval, referenced] {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let collection = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(2)))]),
            ty: Some(list),
            span: Span::default(),
        };
        let range = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: Some(range_ty),
            span: Span::default(),
        };
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        let result = builder.lower_itera_lockstep_expr(
            &[collection, range],
            &[],
            &[(BINDER, ITEM), (DefId(32), Symbol(8))],
            &body,
            &expr,
        );
        assert!(result.is_none());
        assert_eq!(builder.errors.len(), 1);
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
        assert!(builder.blocks[entry.0 as usize].terminator.is_none());
    }
}

#[test]
fn implied_lockstep_ranges_walk_aligned_members() {
    // (first bound/kind, second bound/kind, shared member count): equal literal
    // lengths walk one shared index, so the body runs `count` times.
    for (first, second, count) in [
        ((0, HirRangeKind::Inclusive), (1, HirRangeKind::Exclusive), 1),
        ((5, HirRangeKind::Exclusive), (5, HirRangeKind::Exclusive), 5),
    ] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let interval = types.intervallum(numerus);
        let vacuum = types.primitive(Primitive::Void);
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let sources = [
            implied_lockstep_source(first.0, first.1, HirId(3), numerus, interval),
            implied_lockstep_source(second.0, second.1, HirId(4), numerus, interval),
        ];
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        let result =
            builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
        assert!(result.is_some(), "an aligned implied range head lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let walked = builder
            .blocks
            .iter()
            .any(|block| block.statements.len() >= sources.len() + 1);
        assert!(walked, "the shared walk assigns every binder per member");
        assert!(
            builder.blocks.iter().any(|block| {
                block
                    .terminator
                    .as_ref()
                    .is_some_and(|t| matches!(t.kind, MirTerminatorKind::Branch { .. }))
            }),
            "the shared walk has an admission branch"
        );
        assert!(
            builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                rhs: MirOperand::Constant(MirConstant::Int(length)),
                                ..
                            },
                            ..
                        },
                        ..
                    } if *length == count
                )),
            "the shared index must be compared against the exact length {count}"
        );
    }
}

#[test]
fn implied_lockstep_with_unequal_empty_axis_is_refused() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let sources = [
        implied_lockstep_source(9, HirRangeKind::Exclusive, HirId(3), numerus, interval),
        implied_lockstep_source(0, HirRangeKind::Exclusive, HirId(4), numerus, interval),
    ];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result =
        builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
}

#[test]
fn implied_lockstep_ranges_with_unequal_literal_lengths_are_refused() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let sources = [
        implied_lockstep_source(9, HirRangeKind::Exclusive, HirId(3), numerus, interval),
        implied_lockstep_source(2, HirRangeKind::Exclusive, HirId(4), numerus, interval),
    ];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result =
        builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
}

#[test]
fn implied_lockstep_dynamic_bounds_are_captured() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(71), Symbol(72), numerus, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let mut source = implied_lockstep_source(0, HirRangeKind::Exclusive, HirId(3), numerus, interval);
    if let HirExpressionKind::Range { end, step, .. } = &mut source.kind {
        **end = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: Some(numerus),
            span: Span::default(),
        };
        *step = Some(end.clone());
    }
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result = builder.lower_itera_lockstep_expr(
        &[source.clone(), source],
        &[],
        &[(BINDER, ITEM), (DefId(32), Symbol(8))],
        &body,
        &expr,
    );
    assert!(result.is_some(), "dynamic axes must lower");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.blocks.iter().any(|block| block.statements.iter().any(|stmt|
        matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic))
    )), "dynamic strides require an entry panic path");
    assert!(!builder.blocks[entry.0 as usize].statements.is_empty(), "entry captures bounds");
    assert!(
        builder.blocks.iter().any(|block| matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::Branch { .. })
        )),
        "each axis needs runtime admission"
    );
}

#[test]
fn later_dynamic_lockstep_bound_is_captured() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(71), Symbol(72), numerus, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let mut source = implied_lockstep_source(0, HirRangeKind::Exclusive, HirId(3), numerus, interval);
    if let HirExpressionKind::Range { end, .. } = &mut source.kind {
        **end = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: Some(numerus),
            span: Span::default(),
        };
    }
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let constant = implied_lockstep_source(0, HirRangeKind::Exclusive, HirId(5), numerus, interval);
    let result = builder.lower_itera_lockstep_expr(
        &[constant, source],
        &[],
        &[(BINDER, ITEM), (DefId(32), Symbol(8))],
        &body,
        &expr,
    );
    assert!(result.is_some(), "dynamic axes must lower");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(!builder.blocks[entry.0 as usize].statements.is_empty(), "entry captures bounds");
    assert!(
        builder.blocks.iter().any(|block| matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::Branch { .. })
        )),
        "each axis needs runtime admission"
    );
}

fn explicit_lockstep_source(
    start: i64,
    end: i64,
    id: u32,
    numerus: radix_types::TypeId,
    interval: radix_types::TypeId,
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
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(interval),
        span: Span::default(),
    }
}

#[test]
fn explicit_two_bound_lockstep_ranges_leave_inverted_axes_empty() {
    // Both inverted axes have length zero; in-order axes still produce members.
    for (left, right) in [((0, 3), (0, 3)), ((3, 0), (3, 0)), ((0, 3), (3, 0))] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let interval = types.intervallum(numerus);
        let vacuum = types.primitive(Primitive::Void);
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let sources = [
            explicit_lockstep_source(left.0, left.1, 3, numerus, interval),
            explicit_lockstep_source(right.0, right.1, 4, numerus, interval),
        ];
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        let result =
            builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
        if (left.0 > left.1) != (right.0 > right.1) {
            assert!(result.is_none(), "unequal lengths must not lower as aligned");
            assert!(!builder.errors.is_empty(), "unequal lengths must be refused");
            continue;
        }
        assert!(result.is_some(), "an explicit two-bound lockstep head lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        if left.0 > left.1 {
            assert_eq!(builder.blocks.len(), 1, "empty literal lockstep emits no walk");
            continue;
        }
        for (start, end) in [left, right] {
            let expected_op = MirBinOp::Add;
            assert!(
                builder
                    .blocks
                    .iter()
                    .flat_map(|block| &block.statements)
                    .any(|statement| matches!(
                        &statement.kind,
                        MirStatementKind::Assign {
                            value: MirValue {
                                kind: MirValueKind::Binary {
                                    op,
                                    lhs: MirOperand::Constant(MirConstant::Int(value)),
                                    ..
                                },
                                ..
                            },
                            ..
                        } if *op == expected_op && *value == start
                    )),
                "axis {start}..{end} must use its own direction"
            );
        }
    }
}

#[test]
fn literal_countdown_lockstep_uses_written_direction_and_safe_seed() {
    for (kind, end, step, seed) in [
        (HirRangeKind::Exclusive, 5, 2, 4),
        (HirRangeKind::Inclusive, 4, 2, 4),
        (HirRangeKind::Inclusive, 0, 1, 0),
    ] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let interval = types.intervallum(numerus);
        let vacuum = types.primitive(Primitive::Void);
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let mut sources = [
            stepped_lockstep_source(end, step, 3, numerus, interval),
            stepped_lockstep_source(end, step, 4, numerus, interval),
        ];
        for source in &mut sources {
            if let HirExpressionKind::Range { descending, kind: axis_kind, .. } = &mut source.kind {
                *descending = true;
                *axis_kind = kind;
            }
        }
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        builder
            .lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr)
            .expect("countdown lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        assert_eq!(
            builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .filter(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary {
                        op: MirBinOp::Sub, lhs: MirOperand::Constant(MirConstant::Int(value)), ..
                    }, .. }, .. } if *value == seed
                ))
                .count(),
            2,
            "each countdown starts at its admitted seed"
        );
    }
}

fn stepped_lockstep_source(
    end: i64,
    step: i64,
    id: u32,
    numerus: radix_types::TypeId,
    interval: radix_types::TypeId,
) -> HirExpression {
    let mut source = implied_lockstep_source(end, HirRangeKind::Exclusive, HirId(id), numerus, interval);
    if let HirExpressionKind::Range { step: authored, .. } = &mut source.kind {
        *authored = Some(Box::new(if step < 0 {
            neg_int_literal(step.unsigned_abs(), numerus, HirId(2 * id))
        } else {
            int_literal(step.unsigned_abs(), numerus, HirId(2 * id))
        }));
    }
    source
}

#[test]
fn implied_lockstep_authored_strides_walk_aligned_members() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let sources = [
        stepped_lockstep_source(6, 2, 3, numerus, interval),
        stepped_lockstep_source(6, 2, 4, numerus, interval),
    ];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result =
        builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
    assert!(result.is_some(), "an authored positive stride walks its members");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(
        builder.blocks[entry.0 as usize].statements.len() >= 1,
        "the shared index is initialized"
    );
}

#[test]
fn implied_lockstep_nonpositive_strides_trap_before_any_member() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let sources = [
        stepped_lockstep_source(0, -2, 3, numerus, interval),
        stepped_lockstep_source(0, -2, 4, numerus, interval),
    ];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    let result =
        builder.lower_itera_lockstep_expr(&sources, &[], &[(BINDER, ITEM), (DefId(32), Symbol(8))], &body, &expr);
    assert!(result.is_some(), "the head settles to a trapping walk");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let entry_block = &builder.blocks[entry.0 as usize];
    assert!(
        entry_block
            .statements
            .iter()
            .any(|stmt| matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Panic))),
        "a non-positive authored stride traps at entry"
    );
    assert!(
        entry_block
            .terminator
            .as_ref()
            .is_some_and(|t| matches!(t.kind, MirTerminatorKind::Unreachable))
    );
}

#[test]
fn invalid_lockstep_stride_does_not_hide_a_later_dynamic_axis() {
    for dynamic_step in [false, true] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let interval = types.intervallum(numerus);
        let vacuum = types.primitive(Primitive::Void);
        let mut builder = FunctionBuilder::new(&types);
        builder.add_param(DefId(71), Symbol(72), numerus, HirParamMode::Owned, Span::default());
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let first = stepped_lockstep_source(0, -2, 3, numerus, interval);
        let mut later = implied_lockstep_source(2, HirRangeKind::Exclusive, HirId(4), numerus, interval);
        let dynamic = HirExpression {
            id: HirId(7),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: Some(numerus),
            span: Span::default(),
        };
        if let HirExpressionKind::Range { end, step, .. } = &mut later.kind {
            if dynamic_step {
                *step = Some(Box::new(dynamic));
            } else {
                *end = Box::new(dynamic);
            }
        }
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        let result = builder.lower_itera_lockstep_expr(
            &[first, later],
            &[],
            &[(BINDER, ITEM), (DefId(32), Symbol(8))],
            &body,
            &expr,
        );
        assert!(result.is_some(), "dynamic heads must lower even after an invalid step");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        assert!(builder.blocks.iter().any(|block| block.statements.iter().any(|stmt|
            matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic))
        )), "the first step is validated before reaching later bounds");
        assert!(builder.blocks[entry.0 as usize].terminator.is_some());
    }
}

#[test]
fn range_first_lowering_builds_optional_counter_for_both_forms() {
    use radix_hir::HirReductionOp;
    use radix_mir::MirOptionOp;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let interval = types.intervallum(integer);
    let optional = types.option(integer);
    for (body_present, filter_present) in [(false, false), (true, false), (true, true)] {
        for implied_start in [false, true] {
            let source = HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Range {
                    descending: false,
                    start: Box::new(int_literal(0, integer, HirId(1))),
                    end: Box::new(neg_int_literal(3, integer, HirId(2))),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                    kind: HirRangeKind::Exclusive,
                    implied_start,
                },
                ty: Some(interval),
                span: Span::default(),
            };
            let result = HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Empty,
                ty: Some(optional),
                span: Span::default(),
            };
            let body = HirBlock::simple(
                vec![HirStatement {
                    id: HirId(5),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Literal(HirLiteral::Bool(false)),
                        ty: Some(boolean),
                        span: Span::default(),
                    })),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            );
            let binding = (BINDER, ITEM);
            let filter = HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: Some(boolean),
                span: Span::default(),
            };
            let mut builder = FunctionBuilder::new(&types);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            builder
                .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                    op: HirReductionOp::First,
                    source: &source,
                    lockstep: &[],
                    coordinates: &[],
                    group: None,
                    filum: None,
                    binding: body_present.then_some(&binding),
                    filter: filter_present.then_some(&filter),
                    body: body_present.then_some(&body),
                    identity: None,
                    conversion: None,
                    expr: &result,
                })
                .expect("first range lowering");
            assert!(builder.errors.is_empty(), "{:?}", builder.errors);
            let (_, counter, _) = advance_block(&builder);
            if filter_present {
                assert!(
                    builder.blocks.iter().any(|block| {
                        let Some(MirTerminator {
                            kind:
                                MirTerminatorKind::Branch {
                                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                                    then_block,
                                    else_block,
                                },
                            ..
                        }) = &block.terminator
                        else {
                            return false;
                        };
                        let predicate_block = &builder.blocks[then_block.0 as usize];
                        let Some(MirTerminator { kind: MirTerminatorKind::Branch { else_block: join, .. }, .. }) =
                            &predicate_block.terminator
                        else {
                            return false;
                        };
                        let skips_to_increment = matches!(
                            &builder.blocks[join.0 as usize].terminator,
                            Some(MirTerminator { kind: MirTerminatorKind::Goto(target), .. }) if target == else_block
                        );
                        skips_to_increment
                            && predicate_block.statements.iter().any(|s| {
                                matches!(
                                    &s.kind,
                                    MirStatementKind::Assign {
                                        value: MirValue {
                                            kind: MirValueKind::Binary {
                                                op: MirBinOp::And,
                                                lhs: MirOperand::Constant(MirConstant::Bool(false)),
                                                ..
                                            },
                                            ..
                                        },
                                        ..
                                    }
                                )
                            })
                    }),
                    "the filter branches around predicate evaluation"
                );
            }
            let statements = || builder.blocks.iter().flat_map(|block| &block.statements);
            assert!(
                statements().any(|s| matches!(&s.kind,
                MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary {
                    op: MirBinOp::And,
                    lhs: MirOperand::Constant(MirConstant::Bool(predicate)), ..
                }, .. }, .. } if *predicate != body_present)),
                "first folds true without a body and the predicate otherwise"
            );
            assert!(statements().any(|s| matches!(&s.kind,
                MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(_), .. },
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. })), .. }, .. }
                    if *local == counter)), "first stores the current range element");
            assert!(statements().any(|s| matches!(
                &s.kind,
                MirStatementKind::Assign {
                    value: MirValue { kind: MirValueKind::Option(MirOptionOp::Some(_)), .. },
                    ..
                }
            )));
            assert!(statements().any(|s| matches!(
                &s.kind,
                MirStatementKind::Assign {
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)), .. },
                    ..
                }
            )));
        }
    }
}

#[test]
fn nested_range_keeps_the_enclosing_first_element() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let integer_ty = MirType::semantic(integer);
    let boolean_ty = MirType::semantic(boolean);
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(90), Symbol(90), integer, HirParamMode::Owned, Span::default());
    let outer_element = builder.bindings[&DefId(90)].local;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let bucket = ReductionBucket {
        accumulator: builder.push_temp(integer_ty, Span::default()),
        score: builder.push_temp(boolean_ty, Span::default()),
        seen: builder.push_temp(boolean_ty, Span::default()),
        coordinates: Vec::new(),
    };
    builder.scopes.return_target = ReturnTarget::ReductionFold(Box::new(ReductionFoldContext {
        ordered: None,
        op: radix_hir::HirReductionOp::First,
        term_ty: boolean_ty,
        accumulator_ty: integer_ty,
        buckets: vec![bucket.clone()],
        coordinates: Vec::new(),
        coordinate_ty: integer_ty,
        group: None,
        group_dims: Vec::new(),
        error_tensor: None,
        dynamic_output: None,
        element: Some(outer_element),
    }));
    let start = int_literal(0, integer, HirId(1));
    let end = int_literal(2, integer, HirId(2));
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(3),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: Some(boolean),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    builder
        .lower_range_itera(&RangeIteraLowering {
            extras: &[],
            binding: Some(BINDER),
            name: Some(ITEM),
            mutable: false,
            start: &start,
            end: &end,
            step: None,
            identity: None,
            implied_start: true,
            descending: false,
            kind: HirRangeKind::Exclusive,
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: Some(&body),
            prelude: None,
            fold_counter: false,
            hir_id: None,
            span: Span::default(),
        })
        .expect("nested range lowers");
    assert_eq!(
        builder
            .scopes
            .return_target
            .reduction_fold()
            .unwrap()
            .element,
        Some(outer_element)
    );
    assert!(builder.blocks.iter().flat_map(|block| &block.statements).any(|s| matches!(
        &s.kind,
        MirStatementKind::Assign {
            place: MirPlace { base: MirPlaceBase::Temp(temp), .. },
            value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. })), .. }, ..
        } if *temp == bucket.accumulator && *local == outer_element
    )), "nested range must retain the enclosing reduction element");
}

#[test]
fn lockstep_range_extra_building_block_binds_signed_stride() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let start = int_literal(3, integer, HirId(1));
    let end = int_literal(0, integer, HirId(2));
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let number = MirType::semantic(integer);
    let mut extra_local = |value| {
        let id = builder.next_local_id();
        builder
            .storage
            .locals
            .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span: Span::default() });
        builder.assign(
            MirPlace::local(id),
            MirOperand::Constant(MirConstant::Int(value)),
            number,
            Span::default(),
        );
        id
    };
    let extra_start = extra_local(7);
    let extra_end = extra_local(1);
    let extra_stride = extra_local(-2);
    let extras = [RangeLockstepExtra {
        binding: DefId(91),
        name: Symbol(91),
        kind: RangeLockstepExtraKind::Range {
            start: extra_start,
            end: extra_end,
            stride: extra_stride,
            kind: HirRangeKind::Exclusive,
            implied: false,
            descending: false,
            ty: integer,
        },
    }];
    builder
        .lower_range_itera(&RangeIteraLowering {
            extras: &extras,
            binding: Some(BINDER),
            name: Some(ITEM),
            mutable: false,
            start: &start,
            end: &end,
            step: None,
            identity: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: Some(&body),
            prelude: None,
            fold_counter: false,
            hir_id: None,
            span: Span::default(),
        })
        .expect("aligned walk builds");
    let binding = builder
        .bindings
        .get(&DefId(91))
        .expect("extra binder installed");
    assert_eq!(binding.ty, MirType::semantic(integer));
    let statements: Vec<_> = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .collect();
    assert!(
        statements.iter().any(|s| matches!(
            &s.kind,
            MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(start), .. }),
                rhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(stride), .. }),
            }, .. }, .. } if *start == extra_start && *stride == extra_stride
        )),
        "the extra cursor advances by its signed stride"
    );
    assert!(
        statements.iter().any(|s| matches!(&s.kind,
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Local(local), .. }, .. }
                if *local == binding.local
        )),
        "the extra's local is assigned"
    );
}

#[test]
fn lockstep_range_extra_building_block_folds_a_bodyless_head() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let start = int_literal(0, integer, HirId(1));
    let end = int_literal(2, integer, HirId(2));
    let number = MirType::semantic(integer);
    let mut extra_local = |value| {
        let id = builder.next_local_id();
        builder
            .storage
            .locals
            .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span: Span::default() });
        builder.assign(
            MirPlace::local(id),
            MirOperand::Constant(MirConstant::Int(value)),
            number,
            Span::default(),
        );
        id
    };
    let extra_start = extra_local(0);
    let extra_end = extra_local(2);
    let extra_stride = extra_local(1);
    let extras = [RangeLockstepExtra {
        binding: DefId(91),
        name: Symbol(91),
        kind: RangeLockstepExtraKind::Range {
            start: extra_start,
            end: extra_end,
            stride: extra_stride,
            kind: HirRangeKind::Exclusive,
            implied: true,
            descending: false,
            ty: integer,
        },
    }];
    let result = builder.lower_range_itera(&RangeIteraLowering {
        extras: &extras,
        binding: None,
        name: None,
        mutable: false,
        start: &start,
        end: &end,
        step: None,
        identity: None,
        implied_start: true,
        descending: false,
        kind: HirRangeKind::Exclusive,
        guard_prelude_len: 0,
        guard: None,
        filter: None,
        body: None,
        prelude: None,
        fold_counter: true,
        hir_id: None,
        span: Span::default(),
    });
    assert!(result.is_some(), "{:?}", builder.errors);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(
        !builder
            .blocks
            .iter()
            .all(|block| block.statements.is_empty()),
        "the bodyless joined head walks its primary counter"
    );
}

#[test]
fn lockstep_reduction_lowers_sized_range_carriers_at_their_own_types() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let narrow = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let numerus_interval = types.intervallum(numerus);
    let narrow_interval = types.intervallum(narrow);
    let range_over = |interval: radix_types::TypeId, id: HirId| HirExpression {
        id,
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, numerus, HirId(90))),
            end: Box::new(int_literal(4, numerus, HirId(91))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let source = range_over(numerus_interval, HirId(3));
    let extra = range_over(narrow_interval, HirId(6));
    let lockstep = [HirReductionLockstep { source: extra, binding: (DefId(32), Symbol(8)), raw_binding: None }];
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(DefId(32)),
                ty: Some(narrow),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(narrow), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &lockstep,
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&(BINDER, ITEM)),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        })
        .expect("a sized joined carrier lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    // The primary binder keeps the default carrier; the extra keeps its own element type.
    let primary = builder
        .bindings
        .get(&BINDER)
        .expect("primary binder installed");
    assert_eq!(primary.ty, MirType::semantic(numerus));
    let joined = builder
        .bindings
        .get(&DefId(32))
        .expect("joined binder installed");
    assert_eq!(joined.ty, MirType::semantic(narrow));
    let statements = || builder.blocks.iter().flat_map(|block| &block.statements);
    // The member is computed on the default carrier and narrowed into the extra's type.
    assert!(
        statements().any(|s| matches!(&s.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if conversion.target_ty == MirType::semantic(narrow)
                        && conversion.source_ty == MirType::semantic(numerus)))),
        "the joined member is narrowed from the default carrier into its own type"
    );
    assert!(
        statements().any(|s| matches!(
            &s.kind,
            MirStatementKind::Assign {
                value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, rhs: MirOperand::Place(_), .. }, .. },
                ..
            }
        )),
        "the joined cursor advances on the default carrier"
    );
}

#[test]
fn lockstep_refuses_sized_extra_members_outside_their_carrier() {
    // The axes are length-aligned (80 members each); the extra's last member
    // (199) sits outside its `i8` carrier, so the sizing gate refuses by name
    // before any walk is emitted.
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let narrow = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let numerus_interval = types.intervallum(numerus);
    let narrow_interval = types.intervallum(narrow);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, numerus, HirId(1))),
            end: Box::new(int_literal(80, numerus, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(numerus_interval),
        span: Span::default(),
    };
    let extra = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(120, narrow, HirId(4))),
            end: Box::new(int_literal(200, narrow, HirId(5))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(narrow_interval),
        span: Span::default(),
    };
    let lockstep = [HirReductionLockstep { source: extra, binding: (DefId(32), Symbol(8)), raw_binding: None }];
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(narrow), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &lockstep,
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
    assert!(lowered.is_none(), "an oversized member must not lower");
    assert_eq!(builder.errors.len(), 1, "{:?}", builder.errors);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_joined_reduction_extra_range_member_not_yet"
    );
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
}

#[test]
fn lockstep_refuses_non_integer_range_carriers() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let numerus_interval = types.intervallum(numerus);
    let float_interval = types.intervallum(float);
    for primary_float in [false, true] {
        let source = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(1))),
                end: Box::new(int_literal(4, numerus, HirId(2))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(if primary_float {
                float_interval
            } else {
                numerus_interval
            }),
            span: Span::default(),
        };
        let extra = HirExpression {
            id: HirId(6),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, numerus, HirId(4))),
                end: Box::new(int_literal(4, numerus, HirId(5))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(if primary_float {
                numerus_interval
            } else {
                float_interval
            }),
            span: Span::default(),
        };
        let lockstep = [HirReductionLockstep { source: extra, binding: (DefId(32), Symbol(8)), raw_binding: None }];
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(numerus), span: Span::default() };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &lockstep,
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
        assert!(
            lowered.is_none(),
            "a non-integer carrier must not lower (primary={primary_float})"
        );
        assert_eq!(builder.errors.len(), 1, "{:?}", builder.errors);
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn lockstep_preflights_unsupported_and_missing_types_before_collection_evaluation() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    for second_ty in [Some(numerus), None] {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let collection = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(2)))]),
            ty: Some(list),
            span: Span::default(),
        };
        let second = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Path(DefId(71)),
            ty: second_ty,
            span: Span::default(),
        };
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        assert!(
            builder
                .lower_itera_lockstep_expr(
                    &[collection, second],
                    &[],
                    &[(BINDER, ITEM), (DefId(32), Symbol(8))],
                    &body,
                    &expr
                )
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert!(
            builder
                .blocks
                .iter()
                .all(|block| block.statements.is_empty())
        );
        assert!(builder.blocks[entry.0 as usize].terminator.is_none());
    }
}

#[test]
fn lockstep_preflights_single_source_with_matching_binder() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(2)))]),
        ty: Some(list),
        span: Span::default(),
    };
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(3), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    assert!(
        builder
            .lower_itera_lockstep_expr(&[source], &[], &[(BINDER, ITEM)], &body, &expr)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.blocks[entry.0 as usize].terminator.is_none());
}

#[test]
fn lockstep_preflights_empty_and_mismatched_heads() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    for sources in [
        vec![],
        vec![HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(vec![]),
            ty: Some(list),
            span: Span::default(),
        }],
    ] {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let body = HirBlock::simple(Vec::new(), None, Span::default());
        let expr =
            HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
        assert!(
            builder
                .lower_itera_lockstep_expr(&sources, &[], &[], &body, &expr)
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert!(
            builder
                .blocks
                .iter()
                .all(|block| block.statements.is_empty())
        );
        assert!(builder.blocks[entry.0 as usize].terminator.is_none());
    }
}

#[test]
fn lockstep_preflights_multiple_coordinates_before_collection_evaluation() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(int_literal(1, numerus, HirId(2)))]),
        ty: Some(list),
        span: Span::default(),
    };
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(3), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    assert!(
        builder
            .lower_itera_lockstep_expr(
                &[source.clone(), source],
                &[(DefId(40), Symbol(9)), (DefId(41), Symbol(10))],
                &[(BINDER, ITEM), (DefId(32), Symbol(8))],
                &body,
                &expr,
            )
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_iteration_coordinate_arity_before_mir_lowering_not_yet"
    );
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.blocks[entry.0 as usize].terminator.is_none());
}

#[test]
fn lockstep_accepts_one_coordinate_for_list_sources() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let source =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Array(vec![]), ty: Some(list), span: Span::default() };
    let body = HirBlock::simple(Vec::new(), None, Span::default());
    let expr = HirExpression { id: HirId(3), kind: HirExpressionKind::Empty, ty: Some(vacuum), span: Span::default() };
    assert!(
        builder
            .lower_itera_lockstep_expr(
                &[source.clone(), source],
                &[(DefId(40), Symbol(9))],
                &[(BINDER, ITEM), (DefId(32), Symbol(8))],
                &body,
                &expr,
            )
            .is_some()
    );
    assert!(builder.errors.is_empty());
    assert!(builder.bindings.contains_key(&DefId(40)));
}

#[test]
fn range_reduction_filter_return_does_not_lower_the_term() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let interval = types.intervallum(integer);
    for (implied_start, terminating, kind, end) in [
        (true, true, HirRangeKind::Inclusive, -3i64),
        (true, true, HirRangeKind::Exclusive, 0),
        (true, false, HirRangeKind::Inclusive, 0),
        (true, false, HirRangeKind::Exclusive, 3),
        (false, true, HirRangeKind::Inclusive, -3),
        (false, false, HirRangeKind::Exclusive, -3),
    ] {
        let source = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, integer, HirId(2))),
                end: Box::new(if end < 0 {
                    neg_int_literal(end.unsigned_abs(), integer, HirId(3))
                } else {
                    int_literal(end.unsigned_abs(), integer, HirId(3))
                }),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind,
                implied_start,
            },
            ty: Some(interval),
            span: Span::default(),
        };
        let filter = HirExpression {
            id: HirId(4),
            kind: if terminating {
                HirExpressionKind::Block(HirBlock::simple(
                    vec![HirStatement { id: HirId(5), kind: HirStatementKind::Return(None), span: Span::default() }],
                    None,
                    Span::default(),
                ))
            } else {
                HirExpressionKind::Literal(HirLiteral::Bool(true))
            },
            ty: Some(boolean),
            span: Span::default(),
        };
        let body = HirBlock::simple(
            vec![HirStatement {
                id: HirId(6),
                kind: HirStatementKind::Return(Some(int_literal(7, integer, HirId(7)))),
                span: Span::default(),
            }],
            None,
            Span::default(),
        );
        let expr =
            HirExpression { id: HirId(8), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        builder
            .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                op: radix_hir::HirReductionOp::Sum,
                source: &source,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&(BINDER, ITEM)),
                filter: Some(&filter),
                body: Some(&body),
                identity: None,
                conversion: None,
                expr: &expr,
            })
            .expect("range reduction lowers despite a terminating filter");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        assert_eq!(
            builder.blocks.iter().any(|block| matches!(
                block.terminator.as_ref().map(|t| &t.kind),
                Some(MirTerminatorKind::Return(None))
            )),
            terminating
        );
        assert_eq!(
            builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|stmt| {
                    matches!(
                        &stmt.kind,
                        MirStatementKind::Assign {
                            value: MirValue {
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    rhs: MirOperand::Constant(MirConstant::Int(7)),
                                    ..
                                },
                                ..
                            },
                            ..
                        }
                    )
                }),
            !terminating,
            "only a reachable term is lowered"
        );
    }
}

#[test]
fn bodyless_range_count_folds_true_boolean_predicate() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(2))),
            end: Box::new(neg_int_literal(3, integer, HirId(3))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Count,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &expr,
        })
        .expect("bodyless range count lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(
        builder.blocks.iter().any(|block| matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::Branch { condition: MirOperand::Constant(MirConstant::Bool(true)), .. })
        )),
        "bodyless range count must branch on a true boolean predicate"
    );
}

#[test]
fn bodyless_implied_range_reductions_lower_for_negative_and_zero_bounds() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let opt_integer = types.option(integer);
    let interval = types.intervallum(integer);

    let bounds = [
        (neg_int_literal(3, integer, HirId(2)), HirRangeKind::Exclusive),
        (neg_int_literal(1, integer, HirId(3)), HirRangeKind::Inclusive),
        (int_literal(0, integer, HirId(4)), HirRangeKind::Exclusive),
        (int_literal(0, integer, HirId(5)), HirRangeKind::Inclusive),
    ];
    let ops = [
        (radix_hir::HirReductionOp::Sum, integer),
        (radix_hir::HirReductionOp::Product, integer),
        (radix_hir::HirReductionOp::Count, integer),
        (radix_hir::HirReductionOp::Max, opt_integer),
        (radix_hir::HirReductionOp::Min, opt_integer),
    ];

    for (end, kind) in bounds {
        let source = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, integer, HirId(6))),
                end: Box::new(end),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind,
                implied_start: true,
            },
            ty: Some(interval),
            span: Span::default(),
        };
        for (op, result_ty) in ops {
            let expr = HirExpression {
                id: HirId(7),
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
                    lockstep: &[],
                    coordinates: &[],
                    group: None,
                    filum: None,
                    binding: None,
                    filter: None,
                    body: None,
                    identity: None,
                    conversion: None,
                    expr: &expr,
                })
                .unwrap_or_else(|| panic!("bodyless implied range {op:?} ({kind:?}) should lower"));
            assert!(
                builder.errors.is_empty(),
                "lowering errors for {op:?} ({kind:?}): {:?}",
                builder.errors
            );
            assert!(matches!(lowered, MirOperand::Temp(_)));
            let (advance, counter, _) = advance_block(&builder);
            assert_ascending_admission(&builder, counter, kind, advance);
            assert!(!has_panic(&builder));
        }
    }
}

#[test]
fn range_facts_use_guard_ceilings_for_widened_coordinate_starts() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let coord_def = DefId(91);

    let coord_path = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(coord_def),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let widened_start = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Widen { operand: Box::new(coord_path), from: i32_ty, to: numerus },
        ty: Some(numerus),
        span: Span::default(),
    };
    let step = int_literal(8, numerus, HirId(12));

    // When the coordinate ceiling (7) is at or below the end (96), the walk is proven ascending.
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    let coord_local = builder.next_local_id();
    builder.storage.locals.push(MirLocalDecl {
        id: coord_local,
        name: None,
        ty: MirType::semantic(i32_ty),
        mutable: true,
        span: Span::default(),
    });
    builder
        .bindings
        .insert(coord_def, LocalBinding { local: coord_local, ty: MirType::semantic(i32_ty) });
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.aux.guard_ceilings.push((coord_def, 7));

    let ascending_end = int_literal(96, numerus, HirId(13));
    let body = HirBlock {
        discipline: Default::default(),
        statements: Vec::new(),
        expr: None,
        breakable: None,
        end: None,
        span: Span::default(),
    };
    builder
        .lower_range_itera(&RangeIteraLowering {
            extras: &[],
            binding: Some(BINDER),
            name: Some(ITEM),
            mutable: false,
            start: &widened_start,
            end: &ascending_end,
            step: Some(&step),
            identity: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: Some(&body),
            prelude: None,
            fold_counter: false,
            hir_id: None,
            span: Span::default(),
        })
        .expect("stepped range with coordinate ceiling lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let (advance, counter, _) = advance_block(&builder);
    assert_ascending_admission(&builder, counter, HirRangeKind::Exclusive, advance);
    assert!(
        !builder
            .blocks
            .iter()
            .any(|block| block.statements.iter().any(|stmt| matches!(
                &stmt.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Unary { op: MirUnOp::Neg, .. })
            ))),
        "ascending range from coordinate ceiling must not emit step negation"
    );

    // When the coordinate ceiling (7) exceeds the end (4), the walk stays bidirectional.
    let mut bidirectional = FunctionBuilder::new(&types);
    bidirectional.device.role = Some(MirDeviceRole::Kernel);
    let entry = bidirectional.fresh_block(Span::default());
    bidirectional.switch_to(entry);
    bidirectional.aux.guard_ceilings.push((coord_def, 7));
    let descending_end = int_literal(4, numerus, HirId(14));
    let facts =
        bidirectional.range_facts(&widened_start, &descending_end, Some(&step), MirType::semantic(numerus), false);
    assert_eq!(facts.ascends, None);
    assert!(!facts.ascending_walk());

    let _ = interval;
}

/// A range reduction whose binder carries a conversion tail lowers on the range walk:
/// the counter copy binds the raw binder, and the per-iteration prelude initializes the
/// converted binder (typed by its conversion target) before the term body runs.
#[test]
fn range_reduction_binder_conversion_lowers_the_prelude_leaf() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let interval = types.intervallum(integer);

    let raw_def = DefId(51);
    let raw_name = Symbol(21);
    let converted_binding = (BINDER, ITEM);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(2))),
            end: Box::new(int_literal(4, integer, HirId(3))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: converted_binding.0,
            name: converted_binding.1,
            ty: Some(float),
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(raw_def),
                        ty: Some(integer),
                        span: Span::default(),
                    }),
                    target: radix_hir::HirConversionTarget::Type(float),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(float),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(converted_binding.0),
                ty: Some(float),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(float), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&converted_binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: Some((prelude.as_slice(), Some(&(raw_def, raw_name)))),
            expr: &expr,
        })
        .expect("conversion range reduction lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    // The raw binder keeps the counter carrier; the converted binder local is a float.
    assert!(
        builder
            .storage
            .locals
            .iter()
            .any(|local| local.name == Some(raw_name) && local.ty == MirType::semantic(integer)),
        "raw binder local keeps the counter carrier: {:?}",
        builder.storage.locals
    );
    assert!(
        builder
            .storage
            .locals
            .iter()
            .any(|local| local.name == Some(converted_binding.1) && local.ty == MirType::semantic(float)),
        "converted binder local carries the float target: {:?}",
        builder.storage.locals
    );
    // The term body sees the converted binder: the redde fold reads the float
    // local the prelude initialized, not the raw counter local.
    let converted_local = builder
        .storage
        .locals
        .iter()
        .find(|local| local.name == Some(converted_binding.1) && local.ty == MirType::semantic(float))
        .map(|local| local.id)
        .expect("converted binder local");
    assert!(
        builder.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|stmt| radix_mir::read_analysis::statement_reads_local(stmt, converted_local))
        }),
        "the fold must read the converted binder local: {:?}",
        converted_local
    );
}

#[test]
fn range_reduction_fallible_binder_conversion_keeps_recovery() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let narrow = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let interval = types.intervallum(integer);

    let raw_def = DefId(51);
    let raw_name = Symbol(21);
    let converted_binding = (BINDER, ITEM);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(2))),
            end: Box::new(int_literal(4, integer, HirId(3))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: converted_binding.0,
            name: converted_binding.1,
            ty: Some(narrow),
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(raw_def),
                        ty: Some(integer),
                        span: Span::default(),
                    }),
                    target: radix_hir::HirConversionTarget::Type(narrow),
                    params: Vec::new(),
                    recovery: Some(Box::new(int_literal(7, narrow, HirId(10)))),
                    route: None,
                    implicit: None,
                },
                ty: Some(narrow),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(converted_binding.0),
                ty: Some(narrow),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(narrow), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&converted_binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: Some((prelude.as_slice(), Some(&(raw_def, raw_name)))),
            expr: &expr,
        })
        .expect("conversion range reduction lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
            if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.target_ty == MirType::semantic(narrow) && conversion.recovery.is_some()))
            }),
        "the loop conversion must retain its failure recovery"
    );
}

#[test]
fn host_kernel_tensor_float_binder_conversion_uses_sequential_fold() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let float = types.primitive(Primitive::Float);

    let raw_def = DefId(51);
    let raw_name = Symbol(21);
    let converted_binding = (BINDER, ITEM);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let source_def = DefId(52);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(tensor),
        span: Span::default(),
    };
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: converted_binding.0,
            name: converted_binding.1,
            ty: Some(float),
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(raw_def),
                        ty: Some(integer),
                        span: Span::default(),
                    }),
                    target: radix_hir::HirConversionTarget::Type(float),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(float),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(converted_binding.0),
                ty: Some(float),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(float), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    builder.add_test_binding(source_def, MirType::semantic(tensor), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&converted_binding),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: Some((prelude.as_slice(), Some(&(raw_def, raw_name)))),
        expr: &expr,
    });
    assert!(lowered.is_some(), "lowering errors: {:?}", builder.errors);
    let lowered = lowered.unwrap();
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered, MirOperand::Temp(_)));
    let mut device = FunctionBuilder::new(&types);
    device.context.kernel_lowering = KernelLowering::Device;
    device.device.role = Some(MirDeviceRole::Kernel);
    device.add_test_binding(source_def, MirType::semantic(tensor), false);
    let entry = device.fresh_block(Span::default());
    device.switch_to(entry);
    let lowered = device
        .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&converted_binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: Some((prelude.as_slice(), Some(&(raw_def, raw_name)))),
            expr: &expr,
        })
        .expect("the device node form lowers the converted binder");
    assert!(device.errors.is_empty(), "device lowering errors: {:?}", device.errors);
    assert!(matches!(lowered, MirOperand::Place(_)));
    // The declared node carries the raw binder as its element local and captures the
    // conversion prelude ahead of the term, so the captured term reads the converted
    // local the prelude initializes per element.
    let node = device
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .expect("the device sum lowers a FilumReduce node");
    assert_eq!(node.form, MirFilumForm::Declared);
    assert!(
        device
            .storage
            .locals
            .iter()
            .any(|local| local.name == Some(raw_name) && local.ty == MirType::semantic(integer)),
        "the raw binder names the node's element local: {:?}",
        device.storage.locals
    );
    let converted_local = device
        .storage
        .locals
        .iter()
        .find(|local| local.name == Some(converted_binding.1) && local.ty == MirType::semantic(float))
        .map(|local| local.id)
        .expect("the prelude declares the converted binder local");
    assert!(
        node.term_body
            .iter()
            .any(|stmt| radix_mir::read_analysis::statement_reads_local(stmt, converted_local)),
        "the captured term must read the converted binder local"
    );
    assert!(
        node.term_body.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                        if conversion.target_ty == MirType::semantic(float))
            )
        }),
        "the captured prelude must carry the conversion ahead of the term"
    );
}

/// A filtered tensor fold evaluates the binder conversion once per element and shares
/// the converted local with both the filter and the term, so neither re-runs the
/// prelude and a false filter still advances the walk without folding a term.
#[test]
fn filtered_tensor_binder_conversion_runs_once_and_feeds_filter_and_term() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let float = types.primitive(Primitive::Float);

    let raw_def = DefId(51);
    let raw_name = Symbol(21);
    let converted_binding = (BINDER, ITEM);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let source_def = DefId(52);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(tensor),
        span: Span::default(),
    };
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: converted_binding.0,
            name: converted_binding.1,
            ty: Some(float),
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(raw_def),
                        ty: Some(integer),
                        span: Span::default(),
                    }),
                    target: radix_hir::HirConversionTarget::Type(float),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(float),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let filter = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Binary(
            HirBinOp::Gt,
            Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Path(converted_binding.0),
                ty: Some(float),
                span: Span::default(),
            }),
            Box::new(HirExpression {
                id: HirId(12),
                kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
                ty: Some(float),
                span: Span::default(),
            }),
        ),
        ty: Some(types.primitive(Primitive::Bool)),
        span: Span::default(),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(converted_binding.0),
                ty: Some(float),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(float), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(source_def, MirType::semantic(tensor), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&converted_binding),
        filter: Some(&filter),
        body: Some(&body),
        identity: None,
        conversion: Some((prelude.as_slice(), Some(&(raw_def, raw_name)))),
        expr: &expr,
    });
    assert!(lowered.is_some(), "lowering errors: {:?}", builder.errors);
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    let conversions = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|stmt| {
            matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if conversion.target_ty == MirType::semantic(float)))
        })
        .count();
    assert_eq!(conversions, 1, "the prelude conversion runs exactly once per element");
    let converted_local = builder
        .storage
        .locals
        .iter()
        .find(|local| local.name == Some(converted_binding.1) && local.ty == MirType::semantic(float))
        .map(|local| local.id)
        .expect("the prelude declares the converted binder local");
    let raw_local = builder
        .storage
        .locals
        .iter()
        .find(|local| local.name == Some(raw_name))
        .expect("raw element local")
        .id;
    let element_block = builder
        .blocks
        .iter()
        .find(|block| {
            block.statements.iter().any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
            if matches!(call.intrinsic, MirIntrinsic::Convert(_)))
            })
        })
        .expect("conversion block");
    let load = element_block
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        MirStatementKind::RuntimeCall { call, .. }
            if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet)))
        })
        .expect("element load in conversion block");
    let bind_raw = element_block
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        MirStatementKind::Assign { place, .. } if *place == MirPlace::local(raw_local))
        })
        .expect("raw element binding");
    let convert = element_block
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_))
            && call.args.contains(&MirOperand::Place(MirPlace::local(raw_local))))
        })
        .expect("conversion reads raw element");
    let conversion_result = match &element_block.statements[convert].kind {
        MirStatementKind::RuntimeCall {
            destination: Some(MirPlace { base: MirPlaceBase::Temp(temp), .. }), ..
        } => *temp,
        other => panic!("conversion must produce a temporary: {other:?}"),
    };
    let bind_converted = element_block
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        MirStatementKind::Assign { place, value: MirValue { kind: MirValueKind::Operand(MirOperand::Temp(temp)), .. } }
            if *place == MirPlace::local(converted_local) && *temp == conversion_result)
        })
        .expect("conversion initializes the shared binder");
    let filter_index = element_block
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Gt, .. }, .. }, .. }
            if radix_mir::read_analysis::statement_reads_local(stmt, converted_local))
        })
        .expect("filter reads converted binder");
    assert!(load < bind_raw && bind_raw < convert && convert < bind_converted && bind_converted < filter_index);
    let (filter_condition, term_id, advance_id) = match &element_block.terminator.as_ref().unwrap().kind {
        MirTerminatorKind::Branch { condition, then_block, else_block } => (condition, *then_block, *else_block),
        other => panic!("expected filter branch, got {other:?}"),
    };
    assert!(matches!(&element_block.statements[filter_index].kind,
        MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(temp), .. }, .. }
            if *filter_condition == MirOperand::Temp(*temp)));
    let block = |id| {
        builder
            .blocks
            .iter()
            .find(|block| block.id == id)
            .expect("CFG target")
    };
    let term = block(term_id);
    let accumulator = term
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign {
                place,
                value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, .. },
            } if radix_mir::read_analysis::statement_reads_local(stmt, converted_local) => Some(place),
            _ => None,
        })
        .expect("true branch folds the converted binder");
    assert!(
        matches!(term.terminator.as_ref().map(|t| &t.kind), Some(MirTerminatorKind::Goto(id)) if *id == advance_id)
    );
    let advance = block(advance_id);
    assert!(
        !advance.statements.iter().any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { place, .. } if place == accumulator)),
        "false branch must not update the accumulator"
    );
    let header_id = match advance.terminator.as_ref().map(|t| &t.kind) {
        Some(MirTerminatorKind::Goto(id)) => *id,
        other => panic!("advance must return to loop header: {other:?}"),
    };
    let header = block(header_id);
    assert!(
        matches!(header.terminator.as_ref().map(|t| &t.kind),
        Some(MirTerminatorKind::Branch { then_block, .. }) if *then_block == element_block.id),
        "loop header must re-enter the element load and conversion"
    );
    let (counter, next) = advance
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(next), .. },
                value:
                    MirValue {
                        kind:
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(counter),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                        ..
                    },
            } => Some((counter, next)),
            _ => None,
        })
        .expect("advance adds one to the walk counter");
    assert!(
        advance.statements.iter().any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { place, value: MirValue { kind: MirValueKind::Operand(MirOperand::Temp(value)), .. } }
            if place == counter && value == next)),
        "advance stores the incremented counter"
    );
    assert!(
        header.statements.iter().any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Lt,
            lhs: MirOperand::Place(place), .. }, .. }, .. } if place == counter)),
        "loop header tests the counter advanced on the false edge"
    );
}

/// An extras-only prelude converts a lockstep member while the primary binder stays
/// unconverted. The primary binder must still name and bind the fold's element local,
/// so a term or filter read of it resolves the raw element instead of an unbound path.
#[test]
fn extras_only_prelude_binds_the_primary_binder() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let float = types.primitive(Primitive::Float);

    let extra = DefId(53);
    let extra_raw = DefId(54);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let source_def = DefId(52);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(source_def),
        ty: Some(tensor),
        span: Span::default(),
    };
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: extra,
            name: Symbol(22),
            ty: Some(float),
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(extra_raw),
                        ty: Some(integer),
                        span: Span::default(),
                    }),
                    target: radix_hir::HirConversionTarget::Type(float),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(float),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(BINDER),
                ty: Some(integer),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    builder.add_test_binding(source_def, MirType::semantic(tensor), false);
    // The desugar rewrites the extra's raw member read before MIR sees it; a bound
    // raw local stands in for that rewritten read.
    builder.add_test_binding(extra_raw, MirType::semantic(integer), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&(BINDER, ITEM)),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: Some((prelude.as_slice(), None)),
        expr: &expr,
    });
    assert!(lowered.is_some(), "lowering errors: {:?}", builder.errors);
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(matches!(lowered.unwrap(), MirOperand::Temp(_)));
    assert!(
        builder
            .storage
            .locals
            .iter()
            .any(|local| local.name == Some(ITEM) && local.ty == MirType::semantic(integer)),
        "the primary binder must name the element local: {:?}",
        builder.storage.locals
    );
}

/// Conversion metadata without the term body it feeds is malformed: the range walk
/// refuses it by name instead of silently binding nothing.
#[test]
fn range_reduction_binder_conversion_without_a_body_is_refused() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);

    let raw = (DefId(51), Symbol(21));
    let prelude = vec![HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: BINDER,
            name: ITEM,
            ty: Some(integer),
            init: Some(int_literal(0, integer, HirId(5))),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    }];
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(2))),
            end: Box::new(int_literal(4, integer, HirId(3))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let expr = HirExpression { id: HirId(9), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let lowered = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: Some((prelude.as_slice(), Some(&raw))),
        expr: &expr,
    });
    assert!(lowered.is_none(), "a conversion without a term body must not lower");
    assert_eq!(builder.errors.len(), 1, "one named refusal: {:?}", builder.errors);
    assert!(
        builder.errors[0]
            .issue
            .contains("reduction_binder_conversion_without_a_term_body"),
        "refusal names the missing term body: {:?}",
        builder.errors[0]
    );
}

#[test]
fn joined_range_reduction_refuses_incompatible_carriers() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let interval = types.intervallum(integer);
    let float_interval = types.intervallum(float);
    for (primary_ty, extra_ty) in [(float_interval, interval), (interval, float_interval)] {
        let make_range = |ty| HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_literal(0, integer, HirId(1))),
                end: Box::new(int_literal(4, integer, HirId(2))),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: true,
            },
            ty: Some(ty),
            span: Span::default(),
        };
        let source = make_range(primary_ty);
        let extras =
            [
                HirReductionLockstep {
                    source: make_range(extra_ty),
                    binding: (DefId(9), Symbol(11)),
                    raw_binding: None,
                },
            ];
        let body = HirBlock::simple(
            vec![HirStatement {
                id: HirId(6),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(7),
                    kind: HirExpressionKind::Path(BINDER),
                    ty: Some(integer),
                    span: Span::default(),
                })),
                span: Span::default(),
            }],
            None,
            Span::default(),
        );
        let expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let result = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &extras,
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
        assert!(result.is_none());
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn joined_range_reduction_refuses_ordinal_larger_than_carrier() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let make_range = || HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(i64::MAX as u64, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Inclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let source = make_range();
    let extras = [HirReductionLockstep { source: make_range(), binding: (DefId(9), Symbol(11)), raw_binding: None }];
    let expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let result = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &extras,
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
    assert!(result.is_none());
    assert!(
        builder.errors[0].issue == "reducta_lockstep_unsupported",
        "{:?}",
        builder.errors
    );
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
}

#[test]
fn joined_range_reduction_invalid_extra_stride_traps_before_empty_walk() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    for end in [-1, 0, 1] {
        for stride in [-1, 0, 1] {
            let source = HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Range {
                    descending: false,
                    start: Box::new(int_literal(0, integer, HirId(1))),
                    end: Box::new(if end < 0 {
                        neg_int_literal((-end) as u64, integer, HirId(2))
                    } else {
                        int_literal(end as u64, integer, HirId(2))
                    }),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                    kind: HirRangeKind::Exclusive,
                    implied_start: true,
                },
                ty: Some(interval),
                span: Span::default(),
            };
            let mut extra_source = source.clone();
            let HirExpressionKind::Range { step, .. } = &mut extra_source.kind else {
                unreachable!()
            };
            *step = Some(Box::new(if stride < 0 {
                neg_int_literal((-stride) as u64, integer, HirId(4))
            } else {
                int_literal(stride as u64, integer, HirId(4))
            }));
            let extras =
                [HirReductionLockstep { source: extra_source, binding: (DefId(9), Symbol(11)), raw_binding: None }];
            let expr = HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Empty,
                ty: Some(integer),
                span: Span::default(),
            };
            let mut builder = FunctionBuilder::new(&types);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            let result = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                op: radix_hir::HirReductionOp::Sum,
                source: &source,
                lockstep: &extras,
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
            assert!(result.is_some(), "{:?}", builder.errors);
            let entry_block = &builder.blocks[entry.0 as usize];
            let traps = entry_block.statements.iter().any(|stmt| matches!(&stmt.kind,
                MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                    && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))] if *message == builder.context.diagnostics.range_step_not_positive)));
            assert_eq!(traps, stride <= 0, "end={end}, stride={stride}");
            if stride <= 0 {
                assert!(matches!(
                    entry_block.terminator.as_ref().map(|term| &term.kind),
                    Some(MirTerminatorKind::Unreachable)
                ));
            }
        }
    }
}

#[test]
fn joined_range_reduction_refuses_unhandled_clauses_before_source() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(1, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let extra = HirReductionLockstep { source: source.clone(), binding: (DefId(9), Symbol(11)), raw_binding: None };
    let group = int_literal(0, integer, HirId(4));
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let coordinate = [(DefId(20), Symbol(21))];
    for (coordinates, group, filum) in [
        (&coordinate[..], None, false),
        (&[][..], Some(&group), false),
        (&[][..], None, true),
    ] {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let result = builder.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: std::slice::from_ref(&extra),
            coordinates,
            group,
            filum: filum.then_some(radix_hir::HirFilumDirective::Lane),
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &expr,
        });
        assert!(result.is_none());
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[path = "joined_range_length_test.rs"]
mod joined_range_length_test;

#[path = "control/reduction_lockstep_test.rs"]
mod reduction_lockstep_test;
const BINDER: DefId = DefId(31);
const ITEM: Symbol = Symbol(7);
