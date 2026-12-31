//! Bounded BFS model checks and exhaustive contract proofs for `FunctionLower`'s pure state
//! machines in `lower/state.rs`.
//!
//! Runs without Cranelift `FunctionBuilder`, JIT, or I/O by instantiating the generic handle
//! parameters with small integer IDs.

use std::collections::{BTreeSet, VecDeque};

use handroll::{FxHashMap, FxHashSet};
use radix_mir::{MirBlockId, MirLocalId, MirTempId, MirType, MirValueId};
use radix_types::{BitsWidth, NumericWidth, TypeId};

use super::{
    BodyMode, DeviceBlockRouting, DeviceLowerState, ErrorChannel, ErrorExit, FunctionAbi,
    FunctionCfg, IntCarrierState, OptionalReadMode, OptionalReadState, PendingShapeError,
    ReturnRounding, RootFrameState, SlotStorage,
};
use crate::lower::{Rep, Slot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RootPhaseModel {
    Declaring,
    Inactive,
    Active,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RootFrameModel {
    phase: RootPhaseModel,
    tensor_slots: Vec<u8>,
    tuple_slots: Vec<u8>,
    block_tensors: Vec<u8>,
    words: usize,
    shape_error: Option<u8>,
    omnia_routed: bool,
}

#[derive(Debug, Clone, Copy)]
enum DeviceOp {
    RegisterTensor(u8),
    RegisterTuple(u8),
    BeginFrame { has_device: bool },
    RecordBlockTensor(u8),
    Publish,
    ArmShapeError(u8),
    TakeShapeTryCall,
    TakeShapeTrap,
    EnableOmnia,
    BlockStart,
}

const DEVICE_OPS: [DeviceOp; 11] = [
    DeviceOp::RegisterTensor(0),
    DeviceOp::RegisterTuple(1),
    DeviceOp::BeginFrame { has_device: false },
    DeviceOp::BeginFrame { has_device: true },
    DeviceOp::RecordBlockTensor(7),
    DeviceOp::Publish,
    DeviceOp::ArmShapeError(1),
    DeviceOp::TakeShapeTryCall,
    DeviceOp::TakeShapeTrap,
    DeviceOp::EnableOmnia,
    DeviceOp::BlockStart,
];

fn apply_device_op(
    state: &mut DeviceLowerState<u8, u8, u8, u8>,
    model: &mut RootFrameModel,
    op: DeviceOp,
) {
    match op {
        DeviceOp::RegisterTensor(id) => {
            if model.tensor_slots.len() >= 2 {
                return;
            }
            let slot = Slot::Temp(MirTempId(u32::from(id)));
            state.roots.register_tensor_slot(slot);
            if model.phase != RootPhaseModel::Inactive {
                model.tensor_slots.push(id);
            }
        }
        DeviceOp::RegisterTuple(var) => {
            if model.tuple_slots.len() >= 2 {
                return;
            }
            state.roots.register_tuple_slot(var);
            if model.phase != RootPhaseModel::Inactive {
                model.tuple_slots.push(var);
            }
        }
        DeviceOp::BeginFrame { has_device } => {
            if model.phase != RootPhaseModel::Declaring {
                return;
            }
            let expected_needs =
                !model.tensor_slots.is_empty() || (has_device && !model.tuple_slots.is_empty());
            assert_eq!(state.roots.needs_frame(has_device), expected_needs);
            if expected_needs {
                state.roots.activate(10, 11, Vec::new(), 20, 21);
                model.phase = RootPhaseModel::Active;
            } else {
                state.roots.finish_declaring_inactive();
                model.phase = RootPhaseModel::Inactive;
                model.tensor_slots.clear();
                model.tuple_slots.clear();
            }
        }
        DeviceOp::RecordBlockTensor(handle) => {
            if model.block_tensors.len() >= 2 {
                return;
            }
            state.roots.record_block_tensor(handle);
            if model.phase == RootPhaseModel::Active {
                model.block_tensors.push(handle);
            }
        }
        DeviceOp::Publish => {
            let published = state
                .roots
                .active()
                .map(|active| active.tensor_slots.len() + active.block_tensors.len());
            if let Some(count) = published {
                state.roots.record_published_words(count);
                model.words = model.words.max(count);
            } else {
                state.roots.record_published_words(99);
            }
        }
        DeviceOp::ArmShapeError(err) => {
            state.shape_error.arm(err);
            model.shape_error = Some(err);
        }
        DeviceOp::TakeShapeTryCall => {
            let got = state.shape_error.take_for_try_call();
            let expected = model.shape_error.take();
            assert_eq!(got, expected);
        }
        DeviceOp::TakeShapeTrap => {
            let got = state.shape_error.take_for_trap();
            let expected = model.shape_error.take();
            assert_eq!(got, expected);
        }
        DeviceOp::EnableOmnia => {
            if !model.omnia_routed {
                state.blocks.enable_omnia(99, vec![(MirBlockId(1), 2)]);
                model.omnia_routed = true;
            }
        }
        DeviceOp::BlockStart => {
            state.on_block_start();
            model.block_tensors.clear();
            model.shape_error = None;
        }
    }
}

fn assert_device_invariants(state: &DeviceLowerState<u8, u8, u8, u8>, model: &RootFrameModel) {
    assert_eq!(state.shape_error.is_pending(), model.shape_error.is_some());
    assert_eq!(state.blocks.is_omnia_routed(), model.omnia_routed);
    if model.omnia_routed {
        assert_eq!(state.blocks.base(), Some(99));
        assert_eq!(state.blocks.sites(), Some(&[(MirBlockId(1), 2)][..]));
    } else {
        assert_eq!(state.blocks.base(), None);
        assert_eq!(state.blocks.sites(), None);
    }

    match model.phase {
        RootPhaseModel::Declaring => {
            assert!(!state.roots.is_active());
            assert!(state.roots.active().is_none());
            assert_eq!(state.roots.tuple_root_slot(1), None);
            assert_eq!(
                state.roots.tuple_slot_index(1),
                model.tuple_slots.iter().position(|v| *v == 1)
            );
        }
        RootPhaseModel::Inactive => {
            assert!(!state.roots.is_active());
            assert!(!state.roots.needs_frame(true));
            assert!(!state.roots.needs_frame(false));
            assert!(state.roots.active().is_none());
            assert_eq!(state.roots.tuple_slot_index(1), None);
            assert_eq!(state.roots.tuple_root_slot(1), None);
        }
        RootPhaseModel::Active => {
            assert!(state.roots.is_active());
            let active = state.roots.active().expect("active frame");
            let expected_tensors: Vec<Slot> = model
                .tensor_slots
                .iter()
                .map(|id| Slot::Temp(MirTempId(u32::from(*id))))
                .collect();
            assert_eq!(active.tensor_slots, expected_tensors);
            assert_eq!(active.tuple_slots, model.tuple_slots);
            assert_eq!(active.block_tensors, model.block_tensors);
            assert_eq!(active.words, model.words);
            let expected_tuple = model
                .tuple_slots
                .iter()
                .position(|v| *v == 1)
                .map(|idx| (11, idx));
            assert_eq!(state.roots.tuple_root_slot(1), expected_tuple);
        }
    }
}

fn rebuild_device_state(model: &RootFrameModel) -> DeviceLowerState<u8, u8, u8, u8> {
    let mut state = DeviceLowerState::default();
    match model.phase {
        RootPhaseModel::Declaring => {
            for &id in &model.tensor_slots {
                state
                    .roots
                    .register_tensor_slot(Slot::Temp(MirTempId(u32::from(id))));
            }
            for &var in &model.tuple_slots {
                state.roots.register_tuple_slot(var);
            }
        }
        RootPhaseModel::Inactive => {
            state.roots.finish_declaring_inactive();
        }
        RootPhaseModel::Active => {
            for &id in &model.tensor_slots {
                state
                    .roots
                    .register_tensor_slot(Slot::Temp(MirTempId(u32::from(id))));
            }
            for &var in &model.tuple_slots {
                state.roots.register_tuple_slot(var);
            }
            state.roots.activate(10, 11, Vec::new(), 20, 21);
            for &handle in &model.block_tensors {
                state.roots.record_block_tensor(handle);
            }
            state.roots.record_published_words(model.words);
        }
    }
    if let Some(err) = model.shape_error {
        state.shape_error.arm(err);
    }
    if model.omnia_routed {
        state.blocks.enable_omnia(99, vec![(MirBlockId(1), 2)]);
    }
    state
}

#[test]
fn device_lower_state_bfs_model_check() {
    let initial = RootFrameModel {
        phase: RootPhaseModel::Declaring,
        tensor_slots: Vec::new(),
        tuple_slots: Vec::new(),
        block_tensors: Vec::new(),
        words: 0,
        shape_error: None,
        omnia_routed: false,
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        let base_state = rebuild_device_state(&model);
        assert_device_invariants(&base_state, &model);

        for op in DEVICE_OPS {
            let mut next_state = rebuild_device_state(&model);
            let mut next_model = model.clone();
            apply_device_op(&mut next_state, &mut next_model, op);
            assert_device_invariants(&next_state, &next_model);
            if visited.insert(next_model.clone()) {
                queue.push_back(next_model);
            }
        }
    }

    assert!(visited.len() > 200, "BFS should explore rich state space");
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct OptionalReadModel {
    mode: u8,
    saved: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
enum OptionalOp {
    EnterRaw,
    EnterRawIfFalse,
    EnterRawIfTrue,
    Restore,
}

const OPTIONAL_OPS: [OptionalOp; 4] = [
    OptionalOp::EnterRaw,
    OptionalOp::EnterRawIfFalse,
    OptionalOp::EnterRawIfTrue,
    OptionalOp::Restore,
];

fn mode_from_tag(tag: u8) -> OptionalReadMode {
    if tag == 0 {
        OptionalReadMode::Unwrap
    } else {
        OptionalReadMode::RawBox
    }
}

fn tag_from_mode(mode: OptionalReadMode) -> u8 {
    match mode {
        OptionalReadMode::Unwrap => 0,
        OptionalReadMode::RawBox => 1,
    }
}

#[test]
fn optional_read_state_bfs_model_check() {
    let param = MirLocalId(3);
    let plain_ty = MirType::semantic(TypeId(42));
    let other_local = MirLocalId(9);

    let initial = OptionalReadModel {
        mode: 0,
        saved: Vec::new(),
    };
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        for op in OPTIONAL_OPS {
            let mut state = OptionalReadState::default();
            state.register_param(param, plain_ty);
            // Replay stack to reach exact model state.
            let mut saved_modes: Vec<OptionalReadMode> =
                model.saved.iter().copied().map(mode_from_tag).collect();
            state.restore(mode_from_tag(model.mode));

            let mut next_model = model.clone();
            match op {
                OptionalOp::EnterRaw => {
                    if next_model.saved.len() >= 4 {
                        continue;
                    }
                    let prev = state.enter_raw();
                    assert_eq!(tag_from_mode(prev), model.mode);
                    saved_modes.push(prev);
                    next_model.saved.push(tag_from_mode(prev));
                    next_model.mode = 1;
                }
                OptionalOp::EnterRawIfFalse => {
                    if next_model.saved.len() >= 4 {
                        continue;
                    }
                    // Rule 2: `enter_raw_if(false)` inherits the enclosing mode.
                    let prev = state.enter_raw_if(false);
                    assert_eq!(tag_from_mode(prev), model.mode);
                    saved_modes.push(prev);
                    next_model.saved.push(tag_from_mode(prev));
                }
                OptionalOp::EnterRawIfTrue => {
                    if next_model.saved.len() >= 4 {
                        continue;
                    }
                    let prev = state.enter_raw_if(true);
                    assert_eq!(tag_from_mode(prev), model.mode);
                    saved_modes.push(prev);
                    next_model.saved.push(tag_from_mode(prev));
                    next_model.mode = 1;
                }
                OptionalOp::Restore => {
                    let Some(prev) = saved_modes.pop() else {
                        continue;
                    };
                    let expected = next_model.saved.pop().expect("matching stack entry");
                    assert_eq!(tag_from_mode(prev), expected);
                    state.restore(prev);
                    next_model.mode = expected;
                }
            }

            assert_eq!(tag_from_mode(state.mode()), next_model.mode);
            let expected_unwrap = if next_model.mode == 0 {
                Some(plain_ty)
            } else {
                None
            };
            assert_eq!(state.unwrap_target(param), expected_unwrap);
            assert_eq!(state.unwrap_target(other_local), None);

            // Monotonicity invariant: once nested inside RawBox, inner non-raw scopes inherit
            // RawBox until restored; Unwrap never appears inside a RawBox scope.
            assert!(next_model.saved.windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(next_model.saved.last().copied().unwrap_or(0) <= next_model.mode);

            if visited.insert(next_model.clone()) {
                queue.push_back(next_model);
            }
        }
    }

    // Depth 0..=4 over monotone (0* 1*) stacks has 1 + 2 + 3 + 4 + 5 = 15 reachable states.
    assert_eq!(visited.len(), 15);
}

#[test]
fn slot_storage_override_preserves_type_and_scratch_monotonicity() {
    let mut storage: SlotStorage<u32> = SlotStorage::default();
    let local = Slot::Local(MirLocalId(0));
    let temp = Slot::Temp(MirTempId(4));
    let unit_slot = Slot::Temp(MirTempId(2));
    let ty_opt = MirType::semantic(TypeId(10));
    let ty_int = MirType::semantic(TypeId(11));
    let ty_unit = MirType::semantic(TypeId(12));

    storage.declare_value(local, 100, Rep::Opt, ty_opt);
    storage.declare_value(temp, 101, Rep::Int, ty_int);
    storage.declare_unit(unit_slot, 102, 102, ty_unit);

    assert!(storage.is_unit_variable(102));
    assert!(!storage.is_unit_variable(100));
    assert_eq!(storage.get(unit_slot), Some((102, Rep::Unit)));
    assert_eq!(storage.ty(unit_slot), Some(ty_unit));

    // Temporary physical override for optional conversion must keep semantic type intact.
    let saved = storage
        .override_binding(local, 200, Rep::Int)
        .expect("declared local");
    assert_eq!(storage.get(local), Some((200, Rep::Int)));
    assert_eq!(storage.ty(local), Some(ty_opt));
    storage.restore_binding(local, saved);
    assert_eq!(storage.get(local), Some((100, Rep::Opt)));
    assert_eq!(storage.ty(local), Some(ty_opt));

    // Scratch temps advance strictly above every declared and previously allocated temp.
    let s1 = storage.allocate_scratch_temp();
    let s2 = storage.allocate_scratch_temp();
    assert_eq!(s1, MirTempId(5));
    assert_eq!(s2, MirTempId(6));
    storage.declare_value(Slot::Temp(MirTempId(10)), 103, Rep::Int, ty_int);
    let s3 = storage.allocate_scratch_temp();
    assert_eq!(s3, MirTempId(11));
}

#[test]
fn paired_slot_binding_survives_scalar_override() {
    let mut storage: SlotStorage<u32> = SlotStorage::default();
    let slot = Slot::Local(MirLocalId(0));
    let ty = MirType::semantic(TypeId(10));
    storage.declare_pair(slot, 10, 11, Rep::List, ty);
    assert_eq!(storage.pair(slot), Some((10, 11, Rep::List)));
    let saved = storage.override_binding(slot, 12, Rep::Int).unwrap();
    assert_eq!(storage.pair(slot), None);
    assert_eq!(storage.ty(slot), Some(ty));
    storage.restore_binding(slot, saved);
    assert_eq!(storage.pair(slot), Some((10, 11, Rep::List)));
    storage.declare_value(slot, 13, Rep::Int, ty);
    assert_eq!(storage.pair(slot), None);
}

#[test]
fn error_exit_predicates_match_exhaustive_channel_matrix() {
    let reps = [
        Rep::Int,
        Rep::Float,
        Rep::Bool,
        Rep::Text,
        Rep::Opt,
        Rep::Unit,
        Rep::Record,
        Rep::Bits(BitsWidth::B64),
    ];
    let family = radix_hir::DefId(77);
    let channels = [
        ErrorChannel::OpenData,
        ErrorChannel::Other,
        ErrorChannel::Conversion(family),
    ];
    assert_eq!(ErrorExit::Infallible.conversion_family(), None);

    assert!(!ErrorExit::Infallible.is_failable());
    assert_eq!(ErrorExit::Infallible.rep(), None);
    assert!(!ErrorExit::Infallible.accepts_checked_text_failure());
    assert!(!ErrorExit::Infallible.rejects_recoverable_text_channel());
    assert!(ErrorExit::Infallible.accepts_sermo_crossing());

    for rep in reps {
        for channel in channels {
            let exit = ErrorExit::Failable { rep, channel };
            assert!(exit.is_failable());
            assert_eq!(exit.rep(), Some(rep));

            assert_eq!(
                exit.conversion_family(),
                (rep == Rep::Record && channel == ErrorChannel::Conversion(family))
                    .then_some(family)
            );
            let legacy_checked = matches!(rep, Rep::Text | Rep::Unit)
                || (rep == Rep::Opt && channel == ErrorChannel::OpenData);
            assert_eq!(exit.accepts_checked_text_failure(), legacy_checked);
            assert_eq!(
                exit.accepts_conversion_failure(),
                legacy_checked || exit.conversion_family().is_some()
            );
            assert_eq!(exit.rejects_recoverable_text_channel(), !legacy_checked);

            let legacy_sermo = matches!(rep, Rep::Opt | Rep::Text);
            assert_eq!(exit.accepts_sermo_crossing(), legacy_sermo);
        }
    }
}

#[test]
fn function_abi_and_int_carrier_invariants() {
    let ordinary = FunctionAbi::new(
        7u32,
        BodyMode::Ordinary,
        Rep::Int,
        ReturnRounding::Preserve,
        ErrorExit::Infallible,
    );
    assert_eq!(ordinary.arena(), 7);
    assert!(!ordinary.is_generator());
    assert_eq!(ordinary.collector(), None);
    assert_eq!(ordinary.user_param_offset(), 1);
    assert_eq!(ordinary.body_mode(), BodyMode::Ordinary);

    let generator = FunctionAbi::new(
        7u32,
        BodyMode::Generator { collector: 8 },
        Rep::Unit,
        ReturnRounding::F32,
        ErrorExit::Failable {
            rep: Rep::Text,
            channel: ErrorChannel::Other,
        },
    );
    assert!(generator.is_generator());
    assert_eq!(generator.collector(), Some(8));
    assert_eq!(generator.user_param_offset(), 2);

    let mut wrapping = FxHashMap::default();
    wrapping.insert(MirTempId(1), NumericWidth::U64);
    let mut ints: IntCarrierState<u32> = IntCarrierState::new(wrapping);
    let slot = Slot::Local(MirLocalId(0));

    assert!(!ints.is_bit_pattern_active());
    assert!(!ints.is_pattern_slot(slot));
    assert!(!ints.returns_u64_pattern());
    assert_eq!(ints.wrapping_width(MirTempId(1)), Some(NumericWidth::U64));

    let mut plan = FxHashSet::default();
    plan.insert(slot);
    ints.install_bit_pattern(Some(plan), true);
    assert!(ints.is_bit_pattern_active());
    assert!(ints.is_pattern_slot(slot));
    assert!(ints.returns_u64_pattern());

    // Declining clears all tracked pattern slots by construction.
    ints.install_bit_pattern(None, false);
    assert!(!ints.is_bit_pattern_active());
    assert!(!ints.is_pattern_slot(slot));
    assert!(!ints.returns_u64_pattern());

    // Wide value provenance tags are mutually exclusive.
    ints.record_narrow_wide(10);
    assert!(ints.is_narrow_wide(10));
    assert!(!ints.is_huge_value(10));
    ints.record_huge_value(11);
    assert!(ints.is_huge_value(11));
    assert!(!ints.is_narrow_wide(11));

    // FunctionCfg couples defined values and types atomically.
    let mut cfg: FunctionCfg<u32, u32> = FunctionCfg::default();
    cfg.insert_block(MirBlockId(0), 50);
    cfg.redirect_entry_body(MirBlockId(0), 50, 51);
    assert_eq!(cfg.block(MirBlockId(0)), Some(51));
    cfg.record_recovery_region(MirTempId(2), MirBlockId(0));
    assert_eq!(cfg.recovery_block(MirTempId(2)), Some(51));
    let val_ty = MirType::semantic(TypeId(5));
    cfg.define_value(MirValueId(3), Some(77), Rep::Int, val_ty);
    assert_eq!(cfg.value(MirValueId(3)), Some((Some(77), Rep::Int)));
    assert_eq!(cfg.value_ty(MirValueId(3)), Some(val_ty));
}

#[test]
fn pending_shape_error_and_device_routing_defaults() {
    let mut shape: PendingShapeError<u32> = PendingShapeError::default();
    assert!(!shape.is_pending());
    assert_eq!(shape.take_for_try_call(), None);
    shape.arm(42);
    assert!(shape.is_pending());
    assert_eq!(shape.take_for_try_call(), Some(42));
    assert!(!shape.is_pending());
    assert_eq!(shape.take_for_trap(), None);

    let mut routing: DeviceBlockRouting<u32, u32> = DeviceBlockRouting::default();
    assert!(!routing.is_omnia_routed());
    routing.enable_omnia(5, vec![(MirBlockId(1), 2)]);
    assert!(routing.is_omnia_routed());
    assert_eq!(routing.base(), Some(5));

    let mut roots: RootFrameState<u32, u32, u32> = RootFrameState::default();
    assert!(!roots.needs_frame(false));
    assert!(!roots.needs_frame(true));
    roots.register_tuple_slot(9);
    assert!(!roots.needs_frame(false));
    assert!(roots.needs_frame(true));
}
