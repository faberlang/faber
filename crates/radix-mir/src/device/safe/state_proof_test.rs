//! Bounded BFS model checks and exhaustive contract proofs for `DeviceSafeClassifier`'s pure
//! state machine (`ClassifierMachine`, `ExecutionForm`, `LaneParamTable`, `ThrowChannel`,
//! `NarrowSlots`, and `SlotExemptions`) in `device/safe/state.rs`.
//!
//! Runs without constructing `MirProgram` or `TypeTable` fixtures by instantiating the generic
//! payload parameters `(U, L, A)` with small finite model tokens.
//!
//! **Frame-stack & recursion mechanism:** `DeviceSafeClassifier` walks functions sequentially and
//! never recurses into callees, so its mode-frame discipline is strictly depth-≤-1 non-reentrant
//! (`Idle` <-> `InDeviceFunction` with `ScopeTransitionError::NestedDeviceFunction` on re-entry).
//! Nominal class-field recursion-stack tracking (`visiting: Vec<DefId>`) is owned by
//! `crate::struct_layout` (`resolve_struct_layout` / `resolve_struct_uniform_layout`), while
//! `check_genus_local_type` halts at depth 1 via `SHAPE_GENUS_LOCAL_NESTED`; both integration
//! paths are tested in `device/safe_test.rs`.

use std::collections::{BTreeSet, VecDeque};

use super::{
    ClassifierMachine, DeviceFunctionScope, ExecutionForm, FunctionHeaderFacts, LaneParam,
    LaneParamTable, NarrowSlots, ScopeTransitionError, SlotExemptions, TensorEntryPolicy,
    TerminatorEdgeDecision, TerminatorEdgeKind, ThrowChannel, WholeTensorShiftSlots,
};
use crate::device::result_aggregation::ResultAggregationSlots;
use crate::device::safe::dead_artifact::FoldArtifactSlots;
use crate::device::safe::dead_const_copy::DeadConstCopySlots;
use crate::device::safe::{
    SHAPE_ASYNC_GENERATOR_DEVICE_FN, SHAPE_DEVICE_MULTI_BLOCK_CFG, SHAPE_FAILABLE_DEVICE_FN,
    SHAPE_RETURN_ERROR_DEVICE_TERMINATOR, SHAPE_TRY_CALL,
};
use crate::literal_indexed_access::MirSlot;
use crate::{Lowerability, MirLocalId, MirTempId};

/// Compact scope preset used to span the coupled `(ExecutionForm, LaneParamTable, ThrowChannel,
/// NarrowSlots, SlotExemptions)` state space inside the BFS model check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ScopePreset {
    UnstructuredPlain,
    StructuredPlain,
    SingleLaneConstThrowEmpty,
    LaneEmpty,
    LaneClassTensorOnly,
    LaneClassWithUniformAndThrowSlot,
    LaneRecordOnly,
    LaneRecordViewAndLiteralPlan,
}

const SCOPE_PRESETS: [ScopePreset; 8] = [
    ScopePreset::UnstructuredPlain,
    ScopePreset::StructuredPlain,
    ScopePreset::SingleLaneConstThrowEmpty,
    ScopePreset::LaneEmpty,
    ScopePreset::LaneClassTensorOnly,
    ScopePreset::LaneClassWithUniformAndThrowSlot,
    ScopePreset::LaneRecordOnly,
    ScopePreset::LaneRecordViewAndLiteralPlan,
];

/// Small finite literal-access marker for generic parameter `A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SmallLiteralPlan {
    exempt_local_0: bool,
    exempt_temp_0: bool,
}

fn build_scope(preset: ScopePreset) -> DeviceFunctionScope<u8, u8, SmallLiteralPlan> {
    let mut exemptions = SlotExemptions {
        result_aggregation: ResultAggregationSlots::default(),
        dead_fold_artifacts: FoldArtifactSlots::default(),
        dead_const_copies: DeadConstCopySlots::default(),
        literal_indexed_access: None,
        shift_views: WholeTensorShiftSlots::default(),
        throw_channel: ThrowChannel::Disallowed,
    };
    let mut narrow_slots = NarrowSlots::default();
    let execution_form = match preset {
        ScopePreset::UnstructuredPlain => ExecutionForm::Unstructured,
        ScopePreset::StructuredPlain => ExecutionForm::StructuredCfg,
        ScopePreset::SingleLaneConstThrowEmpty => {
            exemptions.throw_channel = ThrowChannel::ConstantText { slots: Vec::new() };
            ExecutionForm::SingleLane
        }
        ScopePreset::LaneEmpty => ExecutionForm::LaneForm(LaneParamTable::default()),
        ScopePreset::LaneClassTensorOnly => {
            let mut params = LaneParamTable::default();
            params.insert(
                MirLocalId(0),
                LaneParam::Class {
                    use_info: 1,
                    uniform_layout: None,
                },
            );
            ExecutionForm::LaneForm(params)
        }
        ScopePreset::LaneClassWithUniformAndThrowSlot => {
            let mut params = LaneParamTable::default();
            params.insert(
                MirLocalId(0),
                LaneParam::Class {
                    use_info: 2,
                    uniform_layout: Some(10),
                },
            );
            narrow_slots.locals.insert(MirLocalId(1));
            narrow_slots.temps.insert(MirTempId(0));
            exemptions.throw_channel = ThrowChannel::ConstantText {
                slots: vec![MirSlot::Local(MirLocalId(2))],
            };
            ExecutionForm::LaneForm(params)
        }
        ScopePreset::LaneRecordOnly => {
            let mut params = LaneParamTable::default();
            params.insert(MirLocalId(0), LaneParam::Record(20));
            ExecutionForm::LaneForm(params)
        }
        ScopePreset::LaneRecordViewAndLiteralPlan => {
            let mut params = LaneParamTable::default();
            params.insert(MirLocalId(0), LaneParam::RecordView(30));
            exemptions.literal_indexed_access = Some(SmallLiteralPlan {
                exempt_local_0: false,
                exempt_temp_0: true,
            });
            ExecutionForm::LaneForm(params)
        }
    };
    DeviceFunctionScope {
        execution_form,
        narrow_slots,
        exemptions,
        pointwise_class_copy: None,
    }
}

/// Independent flat reference specification mirrored in lockstep against `ClassifierMachine`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ClassifierSpec {
    entry_policy: TensorEntryPolicy,
    active: Option<ScopePreset>,
    gap_count: u8,
}

impl ClassifierSpec {
    fn allows_lane_form(&self) -> bool {
        matches!(
            self.active,
            Some(
                ScopePreset::LaneEmpty
                    | ScopePreset::LaneClassTensorOnly
                    | ScopePreset::LaneClassWithUniformAndThrowSlot
                    | ScopePreset::LaneRecordOnly
                    | ScopePreset::LaneRecordViewAndLiteralPlan
            )
        )
    }

    fn allows_lane_scalars(&self) -> bool {
        self.allows_lane_form()
            || matches!(self.active, Some(ScopePreset::SingleLaneConstThrowEmpty))
    }

    fn allows_structured_cfg(&self) -> bool {
        self.allows_lane_scalars() || matches!(self.active, Some(ScopePreset::StructuredPlain))
    }

    fn allows_narrow_i8_u8(&self) -> bool {
        matches!(
            self.active,
            Some(
                ScopePreset::LaneClassWithUniformAndThrowSlot
                    | ScopePreset::LaneRecordViewAndLiteralPlan
            )
        )
    }

    fn allows_return_error(&self) -> bool {
        matches!(
            self.active,
            Some(
                ScopePreset::SingleLaneConstThrowEmpty
                    | ScopePreset::LaneClassWithUniformAndThrowSlot
            )
        )
    }

    fn local_0_declaration_skipped(&self) -> bool {
        match self.active {
            None
            | Some(
                ScopePreset::LaneClassTensorOnly
                | ScopePreset::LaneClassWithUniformAndThrowSlot
                | ScopePreset::LaneRecordOnly,
            ) => true,
            Some(
                ScopePreset::UnstructuredPlain
                | ScopePreset::StructuredPlain
                | ScopePreset::SingleLaneConstThrowEmpty
                | ScopePreset::LaneEmpty
                | ScopePreset::LaneRecordViewAndLiteralPlan,
            ) => false,
        }
    }

    fn temp_0_declaration_skipped(&self) -> bool {
        match self.active {
            None | Some(ScopePreset::LaneRecordViewAndLiteralPlan) => true,
            Some(
                ScopePreset::UnstructuredPlain
                | ScopePreset::StructuredPlain
                | ScopePreset::SingleLaneConstThrowEmpty
                | ScopePreset::LaneEmpty
                | ScopePreset::LaneClassTensorOnly
                | ScopePreset::LaneClassWithUniformAndThrowSlot
                | ScopePreset::LaneRecordOnly,
            ) => false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum MachineOp {
    EnterHost,
    EnterDevice(ScopePreset),
    CheckHeader {
        is_async_or_generator: bool,
        block_count: usize,
        has_error_ty: bool,
    },
    RecordPolicyGap,
    ExitDevice,
}

fn action_alphabet() -> Vec<MachineOp> {
    let mut ops = vec![
        MachineOp::EnterHost,
        MachineOp::ExitDevice,
        MachineOp::RecordPolicyGap,
    ];
    for preset in SCOPE_PRESETS {
        ops.push(MachineOp::EnterDevice(preset));
    }
    ops.push(MachineOp::CheckHeader {
        is_async_or_generator: false,
        block_count: 1,
        has_error_ty: false,
    });
    ops.push(MachineOp::CheckHeader {
        is_async_or_generator: true,
        block_count: 2,
        has_error_ty: true,
    });
    ops.push(MachineOp::CheckHeader {
        is_async_or_generator: false,
        block_count: 2,
        has_error_ty: true,
    });
    ops
}

fn rebuild_machine(spec: &ClassifierSpec) -> ClassifierMachine<u8, u8, SmallLiteralPlan> {
    let mut machine = ClassifierMachine::new(spec.entry_policy);
    for idx in 0..spec.gap_count {
        machine.record_policy(format!("gap-{idx}"));
    }
    if let Some(preset) = spec.active {
        assert_eq!(
            machine.try_enter_device_function(build_scope(preset)),
            Ok(())
        );
    }
    machine
}

fn assert_invariants(machine: &ClassifierMachine<u8, u8, SmallLiteralPlan>, spec: &ClassifierSpec) {
    assert_eq!(
        machine.allows_host_owned_tensor_entry(),
        spec.entry_policy == TensorEntryPolicy::AllowHostOwnedEntry
    );
    assert_eq!(machine.active_scope().is_some(), spec.active.is_some());
    assert_eq!(machine.allows_lane_form(), spec.allows_lane_form());
    assert_eq!(machine.allows_lane_scalars(), spec.allows_lane_scalars());
    assert_eq!(
        machine.allows_structured_cfg(),
        spec.allows_structured_cfg()
    );
    assert_eq!(machine.allows_narrow_i8_u8(), spec.allows_narrow_i8_u8());
    assert_eq!(machine.allows_return_error(), spec.allows_return_error());
    assert_eq!(machine.gaps.len(), usize::from(spec.gap_count));

    // Capability lattice monotonicity: narrow_i8_u8 => lane_form => lane_scalars => structured_cfg.
    if machine.allows_narrow_i8_u8() {
        assert!(machine.allows_lane_form());
    }
    if machine.allows_lane_form() {
        assert!(machine.allows_lane_scalars());
        assert!(machine.lane_params().is_some());
    } else {
        assert!(machine.lane_params().is_none());
    }
    if machine.allows_lane_scalars() {
        assert!(machine.allows_structured_cfg());
    }
    if machine.active_scope().is_none() {
        assert!(!machine.allows_lane_form());
        assert!(!machine.allows_lane_scalars());
        assert!(!machine.allows_structured_cfg());
        assert!(!machine.allows_narrow_i8_u8());
        assert!(!machine.allows_return_error());
        assert!(machine.lane_params().is_none());
    }

    // Declaration exemption agreement across idle, lane params, throw slots, and literal plans.
    assert_eq!(
        machine.is_local_declaration_skipped(MirLocalId(0), |plan| plan.exempt_local_0),
        spec.local_0_declaration_skipped()
    );
    assert_eq!(
        machine.is_temp_declaration_skipped(MirTempId(0), |plan| plan.exempt_temp_0),
        spec.temp_0_declaration_skipped()
    );

    // Exhaustive terminator decision table agreement at every reachable state.
    for kind in [
        TerminatorEdgeKind::ReturnOrReturnThread,
        TerminatorEdgeKind::StructuredEdge,
        TerminatorEdgeKind::TryCall,
        TerminatorEdgeKind::ReturnError,
        TerminatorEdgeKind::Switch,
    ] {
        let expected = if spec.active.is_none() {
            TerminatorEdgeDecision::Skip
        } else {
            match kind {
                TerminatorEdgeKind::ReturnOrReturnThread => TerminatorEdgeDecision::Walk,
                TerminatorEdgeKind::StructuredEdge => {
                    if spec.allows_structured_cfg() {
                        TerminatorEdgeDecision::Walk
                    } else {
                        TerminatorEdgeDecision::RecordPolicyAndWalk
                    }
                }
                TerminatorEdgeKind::TryCall => TerminatorEdgeDecision::RecordAbi(SHAPE_TRY_CALL),
                TerminatorEdgeKind::ReturnError => {
                    if spec.allows_return_error() {
                        TerminatorEdgeDecision::Skip
                    } else {
                        TerminatorEdgeDecision::RecordAbi(SHAPE_RETURN_ERROR_DEVICE_TERMINATOR)
                    }
                }
                TerminatorEdgeKind::Switch => TerminatorEdgeDecision::RecordPolicyAndWalk,
            }
        };
        assert_eq!(machine.classify_terminator_edge(kind), expected);
    }

    // `finish()` capability equivalence on a cloned machine.
    match machine.clone().finish() {
        Lowerability::Capable => assert_eq!(spec.gap_count, 0),
        Lowerability::Rejected(gaps) => assert_eq!(gaps.len(), usize::from(spec.gap_count)),
    }
}

#[test]
fn classifier_machine_bfs_lockstep_refinement_and_invariants() {
    const MAX_GAPS: u8 = 4;
    let ops = action_alphabet();

    for entry_policy in [
        TensorEntryPolicy::DeviceResidentOnly,
        TensorEntryPolicy::AllowHostOwnedEntry,
    ] {
        let initial = ClassifierSpec {
            entry_policy,
            active: None,
            gap_count: 0,
        };
        let mut visited: BTreeSet<ClassifierSpec> = BTreeSet::new();
        let mut queue: VecDeque<ClassifierSpec> = VecDeque::new();
        visited.insert(initial.clone());
        queue.push_back(initial);

        let mut transitions_checked = 0usize;
        while let Some(spec) = queue.pop_front() {
            let base_machine = rebuild_machine(&spec);
            assert_invariants(&base_machine, &spec);

            // Liveness: every active state can exit back to Idle in one step without losing gaps.
            if spec.active.is_some() {
                let mut exit_probe = base_machine.clone();
                assert_eq!(exit_probe.try_exit_device_function(), Ok(()));
                assert!(exit_probe.active_scope().is_none());
                assert_eq!(exit_probe.gaps.len(), usize::from(spec.gap_count));
            }

            for &op in &ops {
                let mut machine = base_machine.clone();
                let mut next_spec = spec.clone();
                transitions_checked += 1;

                match op {
                    MachineOp::EnterHost => {
                        let before = machine.clone();
                        let res = machine.try_enter_host_function();
                        if spec.active.is_some() {
                            assert_eq!(res, Err(ScopeTransitionError::NestedDeviceFunction));
                            assert_eq!(machine, before, "illegal EnterHost must not tear state");
                        } else {
                            assert_eq!(res, Ok(()));
                            assert_eq!(machine, before);
                        }
                    }
                    MachineOp::EnterDevice(preset) => {
                        let before = machine.clone();
                        let res = machine.try_enter_device_function(build_scope(preset));
                        if spec.active.is_some() {
                            assert_eq!(res, Err(ScopeTransitionError::NestedDeviceFunction));
                            assert_eq!(
                                machine, before,
                                "illegal nested EnterDevice must not tear state"
                            );
                        } else {
                            assert_eq!(res, Ok(()));
                            next_spec.active = Some(preset);
                        }
                    }
                    MachineOp::ExitDevice => {
                        let before = machine.clone();
                        let res = machine.try_exit_device_function();
                        if spec.active.is_none() {
                            assert_eq!(res, Err(ScopeTransitionError::NotInDeviceFunction));
                            assert_eq!(
                                machine, before,
                                "illegal ExitDevice while Idle must not tear state"
                            );
                        } else {
                            assert_eq!(res, Ok(()));
                            next_spec.active = None;
                        }
                    }
                    MachineOp::RecordPolicyGap => {
                        if spec.gap_count >= MAX_GAPS {
                            continue;
                        }
                        machine.record_policy("synthetic-gap");
                        next_spec.gap_count += 1;
                    }
                    MachineOp::CheckHeader {
                        is_async_or_generator,
                        block_count,
                        has_error_ty,
                    } => {
                        let before_len = machine.gaps.len();
                        let mut expected_shapes: Vec<&str> = Vec::new();
                        let expected_check_error = if spec.active.is_some() {
                            if is_async_or_generator {
                                expected_shapes.push(SHAPE_ASYNC_GENERATOR_DEVICE_FN);
                            }
                            if block_count != 1 && !spec.allows_structured_cfg() {
                                expected_shapes.push(SHAPE_DEVICE_MULTI_BLOCK_CFG);
                            }
                            let failable = has_error_ty && !spec.allows_return_error();
                            if failable {
                                expected_shapes.push(SHAPE_FAILABLE_DEVICE_FN);
                            }
                            failable
                        } else {
                            false
                        };
                        if usize::from(spec.gap_count) + expected_shapes.len()
                            > usize::from(MAX_GAPS)
                        {
                            continue;
                        }
                        let got_check_error = machine.check_function_header(FunctionHeaderFacts {
                            is_async_or_generator,
                            block_count,
                            has_error_ty,
                        });
                        assert_eq!(got_check_error, expected_check_error);
                        let added: Vec<&str> = machine.gaps[before_len..]
                            .iter()
                            .map(crate::CapabilityGap::shape)
                            .collect();
                        assert_eq!(added, expected_shapes);
                        next_spec.gap_count +=
                            u8::try_from(expected_shapes.len()).expect("bounded gap delta");
                    }
                }

                // Gap monotonicity: gaps never shrink across any transition.
                assert!(machine.gaps.len() >= base_machine.gaps.len());
                assert_invariants(&machine, &next_spec);

                if visited.insert(next_spec.clone()) {
                    queue.push_back(next_spec);
                }
            }
        }

        // Expect all (1 idle + 8 active) * (MAX_GAPS + 1) = 45 coupled states per entry policy.
        assert_eq!(
            visited.len(),
            (1 + SCOPE_PRESETS.len()) * (usize::from(MAX_GAPS) + 1)
        );
        assert!(transitions_checked > 500);
    }
}

#[test]
fn execution_form_from_predicates_matches_exact_boolean_truth_table() {
    for is_lane_form in [false, true] {
        for is_single_lane in [false, true] {
            for is_structurized_cfg in [false, true] {
                let mut builder_called = false;
                let form: ExecutionForm<u8, u8> = ExecutionForm::from_predicates(
                    is_lane_form,
                    is_single_lane,
                    is_structurized_cfg,
                    || {
                        builder_called = true;
                        let mut table = LaneParamTable::default();
                        table.insert(MirLocalId(0), LaneParam::RecordView(1));
                        table
                    },
                );
                assert_eq!(builder_called, is_lane_form);
                assert_eq!(form.allows_lane_form(), is_lane_form);
                assert_eq!(form.allows_lane_scalars(), is_lane_form || is_single_lane);
                assert_eq!(
                    form.allows_structured_cfg(),
                    is_lane_form || is_single_lane || is_structurized_cfg
                );
                assert_eq!(form.lane_params().is_some(), is_lane_form);
                assert_eq!(form.allows_narrow_i8_u8(), is_lane_form);
            }
        }
    }
}

#[test]
fn lane_param_table_variants_preserve_narrow_and_declaration_contracts() {
    let cases = [
        (
            LaneParam::Class {
                use_info: 1_u8,
                uniform_layout: None,
            },
            false, // has_narrow_field_source
            true,  // exempts_local_declaration
        ),
        (
            LaneParam::Class {
                use_info: 1_u8,
                uniform_layout: Some(2_u8),
            },
            true,
            true,
        ),
        (LaneParam::Record(3_u8), false, true),
        (LaneParam::RecordView(4_u8), true, false),
    ];

    for (variant, expected_narrow, expected_exempt) in cases {
        let mut table = LaneParamTable::default();
        table.insert(MirLocalId(7), variant);
        assert_eq!(table.has_narrow_field_source(), expected_narrow);
        assert_eq!(
            table.exempts_local_declaration(MirLocalId(7)),
            expected_exempt
        );
        assert!(!table.exempts_local_declaration(MirLocalId(8)));
    }
}

/// Bounded proof of the classifier's depth-≤-1 mode-frame stack discipline and pairwise
/// cross-frame isolation across all 64 ordered pairs `(A, B) ∈ SCOPE_PRESETS × SCOPE_PRESETS`.
///
/// Establishes:
/// 1. Frame depth never exceeds 1: any nested `EnterDevice(B)` or `EnterHost` while `A` is active
///    is rejected with `ScopeTransitionError::NestedDeviceFunction` without mutating `A`'s mode,
///    lane parameters, throw channel, or accumulated gaps.
/// 2. Exiting `A` drops depth `1 -> 0` (`Idle`), rejecting any subsequent `ExitDevice` with
///    `ScopeTransitionError::NotInDeviceFunction`.
/// 3. Immediately entering `B` at depth `0 -> 1` observes ONLY `B`'s capabilities and declaration
///    exemptions, with zero leakage from `A`.
#[test]
fn mode_frame_stack_depth_and_reentry_isolation_bfs() {
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct FrameStackModel {
        frames: Vec<ScopePreset>,
        prior_exited: Option<ScopePreset>,
    }

    let initial = FrameStackModel {
        frames: Vec::new(),
        prior_exited: None,
    };
    let mut visited: BTreeSet<FrameStackModel> = BTreeSet::new();
    let mut queue: VecDeque<FrameStackModel> = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    let mut reentrant_rejections = 0usize;
    let mut isolated_transitions = 0usize;

    while let Some(model) = queue.pop_front() {
        assert!(model.frames.len() <= 1, "mode-frame depth must stay <= 1");

        let mut base = ClassifierMachine::<u8, u8, SmallLiteralPlan>::new(
            TensorEntryPolicy::DeviceResidentOnly,
        );
        if let Some(prev) = model.prior_exited {
            assert_eq!(base.try_enter_device_function(build_scope(prev)), Ok(()));
            assert_eq!(base.try_exit_device_function(), Ok(()));
        }
        if let Some(&active) = model.frames.last() {
            assert_eq!(base.try_enter_device_function(build_scope(active)), Ok(()));
        }

        // Check EnterHost at current depth.
        {
            let before = base.clone();
            let res = base.try_enter_host_function();
            if model.frames.is_empty() {
                assert_eq!(res, Ok(()));
            } else {
                assert_eq!(res, Err(ScopeTransitionError::NestedDeviceFunction));
                reentrant_rejections += 1;
            }
            assert_eq!(base, before);
        }

        // Check ExitDevice at current depth.
        {
            let mut next_machine = base.clone();
            let res = next_machine.try_exit_device_function();
            if let Some(&exited) = model.frames.last() {
                assert_eq!(res, Ok(()));
                assert!(next_machine.active_scope().is_none());
                let next_model = FrameStackModel {
                    frames: Vec::new(),
                    prior_exited: Some(exited),
                };
                if visited.insert(next_model.clone()) {
                    queue.push_back(next_model);
                }
            } else {
                assert_eq!(res, Err(ScopeTransitionError::NotInDeviceFunction));
                assert_eq!(next_machine, base);
            }
        }

        // Check EnterDevice(preset) for every preset at current depth.
        for preset in SCOPE_PRESETS {
            let mut next_machine = base.clone();
            let res = next_machine.try_enter_device_function(build_scope(preset));
            if model.frames.is_empty() {
                assert_eq!(res, Ok(()));
                // Compare against a fresh machine that entered `preset` directly: proves
                // exiting `prior_exited` left zero residual frame state.
                let mut fresh = ClassifierMachine::<u8, u8, SmallLiteralPlan>::new(
                    TensorEntryPolicy::DeviceResidentOnly,
                );
                assert_eq!(fresh.try_enter_device_function(build_scope(preset)), Ok(()));
                assert_eq!(next_machine, fresh);
                if model.prior_exited.is_some() {
                    isolated_transitions += 1;
                }
                let next_model = FrameStackModel {
                    frames: vec![preset],
                    prior_exited: model.prior_exited,
                };
                if visited.insert(next_model.clone()) {
                    queue.push_back(next_model);
                }
            } else {
                assert_eq!(res, Err(ScopeTransitionError::NestedDeviceFunction));
                assert_eq!(next_machine, base);
                reentrant_rejections += 1;
            }
        }
    }

    // All 64 ordered (A -> exit -> B) isolation transitions and nested rejections were explored.
    assert_eq!(
        isolated_transitions,
        SCOPE_PRESETS.len() * SCOPE_PRESETS.len()
    );
    assert!(reentrant_rejections >= SCOPE_PRESETS.len() * (SCOPE_PRESETS.len() + 1));
}
