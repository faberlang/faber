//! Focused internal unit tests for observation-local MIR observed-group slot lowering (`#5052`).
//!
//! Tests construct `TypeTable` and `FunctionBuilder` directly (no embedded Faber source)
//! to verify key-type refusals, input-bound slot sizing, independent `seen` flags, and
//! guarded capacity / invalid-read traps.

use super::*;
use crate::lower::*;
use radix_types::{IntPolicy, NumericWidth, TypeTable};

#[test]
fn unsupported_key_types_refuse_before_emitting_locals_or_ir() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let bool_ty = types.primitive(Primitive::Bool);
    let text_ty = types.primitive(Primitive::String);
    let opt_i64 = types.option(i64_ty);
    let union_ty = types.union_absorb_never(vec![i64_ty, text_ty]);
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let u128_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128));
    let wrapping_i64 = types.ranged_int(IntPolicy::Wrapping, NumericWidth::I64, 0, 100);
    let span = Span::default();

    for key_ty in [
        opt_i64,
        union_ty,
        inf_ty,
        u128_ty,
        f64_ty,
        bool_ty,
        text_ty,
        wrapping_i64,
    ] {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let result = builder.initialize_observed_group_state(key_ty, i64_ty, 4, &MirConstant::Int(0), span);
        assert!(result.is_none());
        assert_eq!(builder.errors.len(), 1);
        assert!(builder.storage.locals.is_empty());
        assert!(builder.temps.is_empty());
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn initialize_sizes_slots_by_input_bound_with_independent_seen_flags() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let span = Span::default();

    // Four widely separated keys require strictly four slots (never proportional to span).
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let state: ObservedGroupFoldState = builder
        .initialize_observed_group_state(u32_ty, i64_ty, 4, &MirConstant::Int(0), span)
        .expect("observed state");
    assert!(builder.errors.is_empty());
    assert_eq!(state.input_bound, 4);
    assert_eq!(state.slots.len(), 4);
    assert_eq!(state.key_width, NumericWidth::U32);
    assert_eq!(state.key_ty, MirType::semantic(u32_ty));
    assert_eq!(state.accumulator_ty, MirType::semantic(i64_ty));
    // One observation-local count local and 3 temps per slot (key, accumulator, seen).
    assert_eq!(builder.storage.locals.len(), 1);
    assert_eq!(builder.temps.len(), 12);

    // Distinct keys/accumulators/seen temps per slot.
    for slot in &state.slots {
        assert_ne!(slot.key, slot.accumulator);
        assert_ne!(slot.key, slot.seen);
        assert_ne!(slot.accumulator, slot.seen);
    }

    // Empty bound initializes zero slots and still owns a local count = 0.
    let mut empty_builder = FunctionBuilder::new(&types);
    let empty_entry = empty_builder.fresh_block(span);
    empty_builder.switch_to(empty_entry);
    let empty_state = empty_builder
        .initialize_observed_group_state(i64_ty, i64_ty, 0, &MirConstant::Int(0), span)
        .expect("empty observed state");
    assert_eq!(empty_state.slots.len(), 0);
    assert_eq!(empty_builder.temps.len(), 0);
    assert_eq!(empty_builder.storage.locals.len(), 1);
}

#[test]
fn observe_sum_and_checked_read_emit_guarded_cfg_for_bounded_and_empty_states() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let span = Span::default();

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let state = builder
        .initialize_observed_group_state(i64_ty, i64_ty, 3, &MirConstant::Int(0), span)
        .expect("state");
    builder.observed_group_observe_sum(
        &state,
        MirOperand::Constant(MirConstant::Int(2012)),
        MirOperand::Constant(MirConstant::Int(4)),
        span,
    );
    let read = builder
        .observed_group_checked_read_slot(&state, MirOperand::Constant(MirConstant::Int(0)), span)
        .expect("checked read");
    assert!(matches!(read, MirOperand::Temp(_)));
    assert!(builder.errors.is_empty());

    // Capacity trap and invalid-read trap must both emit panic calls.
    let panic_count = builder
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Panic
            )
        })
        .count();
    assert_eq!(panic_count, 2);

    // Every emitted switch guards all 3 compact slots and routes default to trap.
    let switches = builder
        .blocks
        .iter()
        .filter_map(|b| match &b.terminator {
            Some(term) => match &term.kind {
                MirTerminatorKind::Switch { cases, .. } => Some(cases.len()),
                _ => None,
            },
            None => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(switches, vec![3, 3]);

    // Empty bound observe traps unconditionally and closes the block.
    let mut empty_builder = FunctionBuilder::new(&types);
    let empty_entry = empty_builder.fresh_block(span);
    empty_builder.switch_to(empty_entry);
    let empty_state = empty_builder
        .initialize_observed_group_state(i64_ty, i64_ty, 0, &MirConstant::Int(0), span)
        .expect("empty state");
    empty_builder.observed_group_observe_sum(
        &empty_state,
        MirOperand::Constant(MirConstant::Int(2012)),
        MirOperand::Constant(MirConstant::Int(1)),
        span,
    );
    assert!(empty_builder.storage.frontier.current().is_none());
    assert!(matches!(
        empty_builder.blocks[empty_entry.0 as usize]
            .terminator
            .as_ref()
            .map(|t| &t.kind),
        Some(MirTerminatorKind::Unreachable)
    ));
}
