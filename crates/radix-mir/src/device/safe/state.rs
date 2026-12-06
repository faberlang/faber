//! Pure, I/O-free classification state machine for `device::safe`.
//!
//! Encapsulates run-wide tensor-entry policy, per-function scope lifecycle (`Idle` vs
//! `InDeviceFunction`), the capability lattice (`ExecutionForm`), mutually exclusive lane-parameter
//! entries (`LaneParamTable`), narrow-slot tracking, constant-text error channel admission
//! (`ThrowChannel`), non-runtime carrier exemptions (`SlotExemptions`), and monotone gap
//! accumulation (`ClassifierMachine`).
//!
//! Generic over parameter-use, struct-layout, and literal-access payloads so bounded BFS model
//! checks in `state_proof_test.rs` can exhaustively explore coupled transitions and invariants
//! without constructing MIR programs or type arenas.

use std::collections::{BTreeMap, BTreeSet};

use super::dead_artifact::FoldArtifactSlots;
use super::dead_const_copy::DeadConstCopySlots;
use super::{
    SHAPE_ASYNC_GENERATOR_DEVICE_FN, SHAPE_DEVICE_MULTI_BLOCK_CFG, SHAPE_FAILABLE_DEVICE_FN,
    SHAPE_RETURN_ERROR_DEVICE_TERMINATOR, SHAPE_TRY_CALL, SLUG_ABI, SLUG_LAYOUT, SLUG_POLICY,
};
use crate::device::result_aggregation::ResultAggregationSlots;
use crate::literal_indexed_access::MirSlot;
use crate::{CapabilityGap, Lowerability, MirLocalId, MirPlace, MirPlaceBase, MirTempId};

/// Run-wide layout relaxation policy for host-owned tensor views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TensorEntryPolicy {
    /// Standard device gate: only device-resident handles pass view checks.
    DeviceResidentOnly,
    /// Target-entry relaxation: host-owned views with host locus bypass density/rank/element checks.
    AllowHostOwnedEntry,
}

/// Mutually exclusive lane-form parameter classification for one local ID.
///
/// A single parameter has one semantic type, so class (`Type::Struct`), structural record
/// (`Type::Record`), and record-element device-view parameters can never coincide for the same
/// local. Storing them as variants of one enum makes conflicting entries across parallel tables
/// and orphaned uniform layouts without a class-use record unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LaneParam<U, L> {
    /// Nominal class parameter (`Type::Struct` or applied class) with live field-usage info and
    /// its optional packed uniform layout when at least one uniform field is live and resolved.
    Class {
        use_info: U,
        uniform_layout: Option<L>,
    },
    /// Resolved, non-`MutRef` structural-record parameter (`Type::Record`).
    Record(L),
    /// Resolved, non-`MutRef` record-element device-view parameter (`DeviceView(Record)`).
    RecordView(L),
}

/// Per-function lane-form parameter cache keyed deterministically by parameter local ID.
///
/// Present only as payload of [`ExecutionForm::LaneForm`], so cached struct/record parameter
/// admissions are structurally unrepresentable outside lane form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LaneParamTable<U, L> {
    params: BTreeMap<MirLocalId, LaneParam<U, L>>,
}

impl<U, L> Default for LaneParamTable<U, L> {
    fn default() -> Self {
        Self {
            params: BTreeMap::new(),
        }
    }
}

impl<U, L> LaneParamTable<U, L> {
    /// Insert one resolved parameter entry.
    pub(super) fn insert(&mut self, local: MirLocalId, param: LaneParam<U, L>) {
        self.params.insert(local, param);
    }

    /// Borrow the lane-parameter classification for `local`, if any.
    pub(super) fn get(&self, local: MirLocalId) -> Option<&LaneParam<U, L>> {
        self.params.get(&local)
    }

    /// Borrow the lane-parameter classification for `place` when rooted at a local ID.
    pub(super) fn for_place(&self, place: &MirPlace) -> Option<&LaneParam<U, L>> {
        match place.base {
            MirPlaceBase::Local(local) => self.params.get(&local),
            MirPlaceBase::Temp(_) => None,
        }
    }

    /// Whether at least one parameter carries a resolved uniform struct or record-view layout
    /// that authorizes `i8`/`u8` narrow field carriers in lane form.
    pub(super) fn has_narrow_field_source(&self) -> bool {
        self.params.values().any(|param| match param {
            LaneParam::Class {
                uniform_layout: Some(_),
                ..
            }
            | LaneParam::RecordView(_) => true,
            LaneParam::Class {
                uniform_layout: None,
                ..
            }
            | LaneParam::Record(_) => false,
        })
    }

    /// Whether `local`'s declaration is handled by parameter memory rules and skipped by
    /// `visit_local`. Record-view parameters are NOT skipped so their `DeviceView` declaration
    /// still undergoes ordinary view checks.
    pub(super) fn exempts_local_declaration(&self, local: MirLocalId) -> bool {
        match self.params.get(&local) {
            Some(LaneParam::Class { .. } | LaneParam::Record(_)) => true,
            Some(LaneParam::RecordView(_)) | None => false,
        }
    }
}

/// Execution-form capability lattice for one active device function.
///
/// Ordered strictly by capability:
/// `Unstructured < StructuredCfg < SingleLane < LaneForm`.
/// Lane parameter tables live exclusively inside `LaneForm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ExecutionForm<U, L> {
    /// Non-structurizable body: only single-block CFGs and baseline scalars pass.
    Unstructured,
    /// Structurizable non-lane body: structured CFG edges pass, without lane scalar/struct rules.
    StructuredCfg,
    /// Structurizable sequential single-lane body: permits `i64`/`u64`/`d64`, scalar conversions,
    /// and scalar extremum/ldexp, without lane-only struct admissions.
    SingleLane,
    /// Structurizable lane body, reduction/scan helper, or pointwise class copy: permits
    /// lane scalar, local struct/record, and lane-parameter admissions.
    LaneForm(LaneParamTable<U, L>),
}

impl<U, L> ExecutionForm<U, L> {
    /// Construct the strongest admitted execution form from the three independent CFG/role
    /// predicates. The `build_lane_params` closure runs only when `is_lane_form` holds.
    pub(super) fn from_predicates(
        is_lane_form: bool,
        is_single_lane: bool,
        is_structurized_cfg: bool,
        build_lane_params: impl FnOnce() -> LaneParamTable<U, L>,
    ) -> Self {
        if is_lane_form {
            Self::LaneForm(build_lane_params())
        } else if is_single_lane {
            Self::SingleLane
        } else if is_structurized_cfg {
            Self::StructuredCfg
        } else {
            Self::Unstructured
        }
    }

    /// Whether lane-form struct/record/projection admissions apply.
    pub(super) fn allows_lane_form(&self) -> bool {
        matches!(self, Self::LaneForm(_))
    }

    /// Whether `i64`/`u64`/`d64`, scalar conversions, and scalar extremum/ldexp are admitted.
    pub(super) fn allows_lane_scalars(&self) -> bool {
        matches!(self, Self::LaneForm(_) | Self::SingleLane)
    }

    /// Whether structured CFG edges (`Goto`, `Branch`, `Unreachable`) and multi-block CFGs pass.
    pub(super) fn allows_structured_cfg(&self) -> bool {
        matches!(
            self,
            Self::LaneForm(_) | Self::SingleLane | Self::StructuredCfg
        )
    }

    /// Whether `i8`/`u8` narrow scalar layouts are admitted (lane form with a resolved uniform
    /// struct or record-view parameter).
    pub(super) fn allows_narrow_i8_u8(&self) -> bool {
        match self {
            Self::LaneForm(params) => params.has_narrow_field_source(),
            Self::Unstructured | Self::StructuredCfg | Self::SingleLane => false,
        }
    }

    /// Borrow the lane parameter table when in [`Self::LaneForm`].
    pub(super) fn lane_params(&self) -> Option<&LaneParamTable<U, L>> {
        match self {
            Self::LaneForm(params) => Some(params),
            Self::Unstructured | Self::StructuredCfg | Self::SingleLane => None,
        }
    }
}

/// Declared `f16`, `i8`, and `u8` slots for one active device function, used to refuse
/// unary/binary arithmetic on narrow values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct NarrowSlots {
    pub(super) locals: BTreeSet<MirLocalId>,
    pub(super) temps: BTreeSet<MirTempId>,
}

impl NarrowSlots {
    /// Whether `local` holds a narrow scalar type.
    pub(super) fn contains_local(&self, local: MirLocalId) -> bool {
        self.locals.contains(&local)
    }

    /// Whether `temp` holds a narrow scalar type.
    pub(super) fn contains_temp(&self, temp: MirTempId) -> bool {
        self.temps.contains(&temp)
    }

    /// Whether `base` holds a narrow scalar type.
    pub(super) fn contains_base(&self, base: &MirPlaceBase) -> bool {
        match base {
            MirPlaceBase::Local(local) => self.contains_local(*local),
            MirPlaceBase::Temp(temp) => self.contains_temp(*temp),
        }
    }
}

/// Convert a [`MirPlaceBase`] into its copyable, `Eq`-implementing [`MirSlot`].
pub(super) fn place_base_slot(base: &MirPlaceBase) -> MirSlot {
    match base {
        MirPlaceBase::Local(local) => MirSlot::Local(*local),
        MirPlaceBase::Temp(temp) => MirSlot::Temp(*temp),
    }
}

/// Constant-text error channel admission for one active device function.
///
/// `ConstantText { slots }` — even when `slots` is empty — means every throw fits the constant-text
/// fault ABI, permitting `ReturnError` and exempting `error_ty` and the listed payload slots.
/// `Disallowed` means no text error channel or an unrecognized throw and grants no such allowance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ThrowChannel {
    Disallowed,
    ConstantText { slots: Vec<MirSlot> },
}

impl ThrowChannel {
    /// Whether `ReturnError` terminators and the function's `error_ty` are admitted by the
    /// constant-text fault ABI.
    pub(super) fn allows_return_error(&self) -> bool {
        matches!(self, Self::ConstantText { .. })
    }

    /// Whether `base` holds a recognized constant-text throw payload.
    pub(super) fn contains_slot(&self, base: &MirPlaceBase) -> bool {
        let slot = place_base_slot(base);
        match self {
            Self::ConstantText { slots } => slots.contains(&slot),
            Self::Disallowed => false,
        }
    }
}

/// Validated whole-tensor shift-view carrier slots for one active device function.
///
/// Populated only when `kernel_shift_view::whole_tensor_shift_views` validates
/// every shift view in the function as a single-block whole-tensor elementwise
/// view; empty for every other function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct WholeTensorShiftSlots {
    /// Dedicated constant offset-list and element slots (`Construct Array [dy, dx]`
    /// and negated constant temps like `-1`) read only by their validated `TensorShift`.
    pub(super) offset_storage: Vec<MirSlot>,
    /// Destination slots of validated `TensorShift` calls.
    pub(super) shifted_slots: Vec<MirSlot>,
    /// Destination slots of validated `TensorEdgePolicy` (`clamp`/`wrap`) calls.
    pub(super) view_slots: Vec<MirSlot>,
}

impl WholeTensorShiftSlots {
    /// Whether `place` is an unprojected dedicated shift offset-storage slot.
    pub(super) fn is_offset_storage_place(&self, place: &MirPlace) -> bool {
        place.projections.is_empty() && self.offset_storage.contains(&place_base_slot(&place.base))
    }

    /// Whether `destination` is an unprojected validated `TensorShift` destination.
    pub(super) fn is_shifted_destination(&self, destination: Option<&MirPlace>) -> bool {
        destination.is_some_and(|place| {
            place.projections.is_empty()
                && self.shifted_slots.contains(&place_base_slot(&place.base))
        })
    }

    /// Whether `destination` is an unprojected validated `TensorEdgePolicy` destination.
    pub(super) fn is_view_destination(&self, destination: Option<&MirPlace>) -> bool {
        destination.is_some_and(|place| {
            place.projections.is_empty() && self.view_slots.contains(&place_base_slot(&place.base))
        })
    }
}

/// Non-runtime carrier exemptions computed once per selected device function before walking its
/// declarations and statements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SlotExemptions<A> {
    /// Tuple carriers recognized by `kernel_decomposition` as output-set result aggregation.
    pub(super) result_aggregation: ResultAggregationSlots,
    /// Unread array/tensor declarations from `dead_artifact`.
    pub(super) dead_fold_artifacts: FoldArtifactSlots,
    /// Unread scalar declarations from `dead_const_copy`.
    pub(super) dead_const_copies: DeadConstCopySlots,
    /// Proven constant index/get carriers for literal-indexed tensor accesses, when complete.
    pub(super) literal_indexed_access: Option<A>,
    /// Validated whole-tensor shift-view carriers, when the body passes `whole_tensor_shift_views`.
    pub(super) shift_views: WholeTensorShiftSlots,
    /// Constant-text error channel state and recognized throw payload slots.
    pub(super) throw_channel: ThrowChannel,
}

impl<A> SlotExemptions<A> {
    /// Whether `base` is an output-set result-aggregation carrier.
    pub(super) fn is_result_aggregation(&self, base: &MirPlaceBase) -> bool {
        self.result_aggregation.contains(base)
    }

    /// Whether `base` holds a recognized constant-text throw payload.
    pub(super) fn is_throw_slot(&self, base: &MirPlaceBase) -> bool {
        self.throw_channel.contains_slot(base)
    }

    /// Whether `local` is exempted from ordinary declaration type checks by one of the
    /// per-function non-runtime carrier tables (excluding lane-parameter caches).
    pub(super) fn exempts_local_slot(
        &self,
        local: MirLocalId,
        is_literal_slot: impl FnOnce(&A) -> bool,
    ) -> bool {
        self.result_aggregation
            .contains(&MirPlaceBase::Local(local))
            || self.dead_fold_artifacts.locals.contains(&local)
            || self.dead_const_copies.locals.contains(&local)
            || self
                .shift_views
                .offset_storage
                .contains(&MirSlot::Local(local))
            || self
                .shift_views
                .shifted_slots
                .contains(&MirSlot::Local(local))
            || self.is_throw_slot(&MirPlaceBase::Local(local))
            || self
                .literal_indexed_access
                .as_ref()
                .is_some_and(is_literal_slot)
    }

    /// Whether `temp` is exempted from ordinary declaration type checks by one of the
    /// per-function non-runtime carrier tables.
    pub(super) fn exempts_temp_slot(
        &self,
        temp: MirTempId,
        is_literal_slot: impl FnOnce(&A) -> bool,
    ) -> bool {
        self.result_aggregation.contains(&MirPlaceBase::Temp(temp))
            || self.dead_fold_artifacts.temps.contains(&temp)
            || self.dead_const_copies.temps.contains(&temp)
            || self
                .shift_views
                .offset_storage
                .contains(&MirSlot::Temp(temp))
            || self
                .shift_views
                .shifted_slots
                .contains(&MirSlot::Temp(temp))
            || self.is_throw_slot(&MirPlaceBase::Temp(temp))
            || self
                .literal_indexed_access
                .as_ref()
                .is_some_and(is_literal_slot)
    }
}

/// Complete per-function classification facts for one selected device function.
///
/// Built atomically before entering the function and dropped on exit so stale caches can never
/// leak across bodies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DeviceFunctionScope<U, L, A> {
    pub(super) execution_form: ExecutionForm<U, L>,
    pub(super) narrow_slots: NarrowSlots,
    pub(super) exemptions: SlotExemptions<A>,
    /// The sole full-buffer store admitted in a pointwise class-copy body.
    pub(super) pointwise_class_copy: Option<(MirLocalId, radix_lexer::Symbol)>,
}

/// Lifecycle state of the classifier across a program walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ClassifierScope<U, L, A> {
    /// Outside any selected device function (between functions or inside a skipped host body).
    Idle,
    /// Actively walking one selected device function with its atomic per-function facts.
    InDeviceFunction(Box<DeviceFunctionScope<U, L, A>>),
}

/// Illegal transition rejected by [`ClassifierMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScopeTransitionError {
    /// Attempted to enter a function while already inside an active device function.
    NestedDeviceFunction,
    /// Attempted to exit a device function while idle.
    NotInDeviceFunction,
}

/// Function-level structural facts checked against the active scope before body traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FunctionHeaderFacts {
    pub(super) is_async_or_generator: bool,
    pub(super) block_count: usize,
    pub(super) has_error_ty: bool,
}

/// Abstract terminator edge family classified by [`ClassifierMachine::classify_terminator_edge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TerminatorEdgeKind {
    ReturnOrReturnThread,
    StructuredEdge,
    TryCall,
    ReturnError,
    Switch,
}

/// Pure terminator decision produced by [`ClassifierMachine::classify_terminator_edge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TerminatorEdgeDecision {
    /// No gap; walk child operands.
    Walk,
    /// No gap; do not walk child operands (admitted constant-text `ReturnError` or idle state).
    Skip,
    /// Record an ABI gap with the given shape; do not walk child operands.
    RecordAbi(&'static str),
    /// Record a terminator policy gap and still walk child operands.
    RecordPolicyAndWalk,
}

/// Pure, I/O-free state machine governing per-function scope lifecycle, capability queries, and
/// monotone gap accumulation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ClassifierMachine<U, L, A> {
    entry_policy: TensorEntryPolicy,
    scope: ClassifierScope<U, L, A>,
    pub(super) gaps: Vec<CapabilityGap>,
}

impl<U, L, A> ClassifierMachine<U, L, A> {
    /// Start an idle classification run with an empty gap log.
    pub(super) fn new(entry_policy: TensorEntryPolicy) -> Self {
        Self {
            entry_policy,
            scope: ClassifierScope::Idle,
            gaps: Vec::new(),
        }
    }

    /// Consume accumulated gaps; an empty log is the sole condition for shared-gate capability.
    pub(super) fn finish(self) -> Lowerability {
        if self.gaps.is_empty() {
            Lowerability::Capable
        } else {
            Lowerability::Rejected(self.gaps)
        }
    }

    /// Verify we are idle when skipping an unselected host function; rejects nested entry without
    /// mutating state.
    pub(super) fn try_enter_host_function(&self) -> Result<(), ScopeTransitionError> {
        match self.scope {
            ClassifierScope::Idle => Ok(()),
            ClassifierScope::InDeviceFunction(_) => Err(ScopeTransitionError::NestedDeviceFunction),
        }
    }

    /// Enter a selected device function with its complete atomic scope. Rejects nested entry
    /// without mutating existing scope or gaps.
    pub(super) fn try_enter_device_function(
        &mut self,
        scope: DeviceFunctionScope<U, L, A>,
    ) -> Result<(), ScopeTransitionError> {
        if !matches!(self.scope, ClassifierScope::Idle) {
            return Err(ScopeTransitionError::NestedDeviceFunction);
        }
        self.scope = ClassifierScope::InDeviceFunction(Box::new(scope));
        Ok(())
    }

    /// Exit the active device function, dropping every per-function cache atomically. Rejects exit
    /// when already idle without mutating state.
    pub(super) fn try_exit_device_function(&mut self) -> Result<(), ScopeTransitionError> {
        if !matches!(self.scope, ClassifierScope::InDeviceFunction(_)) {
            return Err(ScopeTransitionError::NotInDeviceFunction);
        }
        self.scope = ClassifierScope::Idle;
        Ok(())
    }

    /// Borrow the active device function's scope, or `None` when idle.
    pub(super) fn active_scope(&self) -> Option<&DeviceFunctionScope<U, L, A>> {
        match &self.scope {
            ClassifierScope::Idle => None,
            ClassifierScope::InDeviceFunction(scope) => Some(scope),
        }
    }

    /// Whether the target-entry host-owned tensor relaxation is enabled for this run.
    pub(super) fn allows_host_owned_tensor_entry(&self) -> bool {
        match self.entry_policy {
            TensorEntryPolicy::DeviceResidentOnly => false,
            TensorEntryPolicy::AllowHostOwnedEntry => true,
        }
    }

    /// Whether the active function permits lane-form struct/record/projection admissions.
    pub(super) fn allows_lane_form(&self) -> bool {
        self.active_scope()
            .is_some_and(|scope| scope.execution_form.allows_lane_form())
    }

    /// Whether the active function permits `i64`/`u64`/`d64` and scalar conversions/extrema.
    pub(super) fn allows_lane_scalars(&self) -> bool {
        self.active_scope()
            .is_some_and(|scope| scope.execution_form.allows_lane_scalars())
    }

    /// Whether the active function permits structured CFG edges and multi-block CFGs.
    #[cfg(test)]
    pub(super) fn allows_structured_cfg(&self) -> bool {
        self.active_scope()
            .is_some_and(|scope| scope.execution_form.allows_structured_cfg())
    }

    /// Whether the active function permits narrow `i8`/`u8` scalar layouts.
    pub(super) fn allows_narrow_i8_u8(&self) -> bool {
        self.active_scope()
            .is_some_and(|scope| scope.execution_form.allows_narrow_i8_u8())
    }

    /// Whether the active function permits constant-text `ReturnError` terminators.
    #[cfg(test)]
    pub(super) fn allows_return_error(&self) -> bool {
        self.active_scope()
            .is_some_and(|scope| scope.exemptions.throw_channel.allows_return_error())
    }

    /// Borrow the lane-parameter table of the active `LaneForm` function, if any.
    pub(super) fn lane_params(&self) -> Option<&LaneParamTable<U, L>> {
        self.active_scope()
            .and_then(|scope| scope.execution_form.lane_params())
    }

    /// Check function-header policy/ABI obligations against the active scope in deterministic
    /// order: async/generator posture, unstructured multi-block CFG, and non-constant-text
    /// failable channel. Returns whether the caller should also check `error_ty` as a device type.
    pub(super) fn check_function_header(&mut self, header: FunctionHeaderFacts) -> bool {
        let Some(scope) = self.active_scope() else {
            return false;
        };
        let needs_multi_block_gap =
            header.block_count != 1 && !scope.execution_form.allows_structured_cfg();
        let needs_failable_gap =
            header.has_error_ty && !scope.exemptions.throw_channel.allows_return_error();
        if header.is_async_or_generator {
            self.record_policy(SHAPE_ASYNC_GENERATOR_DEVICE_FN);
        }
        if needs_multi_block_gap {
            self.record_policy(SHAPE_DEVICE_MULTI_BLOCK_CFG);
        }
        if needs_failable_gap {
            self.record_abi(SHAPE_FAILABLE_DEVICE_FN);
        }
        needs_failable_gap
    }

    /// Classify one terminator edge family against the active scope.
    pub(super) fn classify_terminator_edge(
        &self,
        kind: TerminatorEdgeKind,
    ) -> TerminatorEdgeDecision {
        let Some(scope) = self.active_scope() else {
            return TerminatorEdgeDecision::Skip;
        };
        match kind {
            TerminatorEdgeKind::ReturnOrReturnThread => TerminatorEdgeDecision::Walk,
            TerminatorEdgeKind::StructuredEdge => {
                if scope.execution_form.allows_structured_cfg() {
                    TerminatorEdgeDecision::Walk
                } else {
                    TerminatorEdgeDecision::RecordPolicyAndWalk
                }
            }
            TerminatorEdgeKind::TryCall => TerminatorEdgeDecision::RecordAbi(SHAPE_TRY_CALL),
            TerminatorEdgeKind::ReturnError => {
                if scope.exemptions.throw_channel.allows_return_error() {
                    TerminatorEdgeDecision::Skip
                } else {
                    TerminatorEdgeDecision::RecordAbi(SHAPE_RETURN_ERROR_DEVICE_TERMINATOR)
                }
            }
            TerminatorEdgeKind::Switch => TerminatorEdgeDecision::RecordPolicyAndWalk,
        }
    }

    /// Whether a local declaration is exempted by lane-parameter rules or non-runtime carrier
    /// tables. Returns `true` (skip) when idle.
    pub(super) fn is_local_declaration_skipped(
        &self,
        local: MirLocalId,
        is_literal_slot: impl FnOnce(&A) -> bool,
    ) -> bool {
        let Some(scope) = self.active_scope() else {
            return true;
        };
        scope
            .execution_form
            .lane_params()
            .is_some_and(|params| params.exempts_local_declaration(local))
            || scope.exemptions.exempts_local_slot(local, is_literal_slot)
    }

    /// Whether a temporary declaration is exempted by non-runtime carrier tables. Returns `true`
    /// (skip) when idle.
    pub(super) fn is_temp_declaration_skipped(
        &self,
        temp: MirTempId,
        is_literal_slot: impl FnOnce(&A) -> bool,
    ) -> bool {
        let Some(scope) = self.active_scope() else {
            return true;
        };
        scope.exemptions.exempts_temp_slot(temp, is_literal_slot)
    }

    /// Record a missing or unsupported physical representation fact with the stable layout slug.
    pub(super) fn record_layout(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::MissingLayoutFact {
            shape: shape.into(),
            slug: SLUG_LAYOUT,
        });
    }

    /// Record a shape whose call/error convention is outside the shared device ABI.
    pub(super) fn record_abi(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::MissingAbiFact {
            shape: shape.into(),
            slug: SLUG_ABI,
        });
    }

    /// Record a recognized MIR shape excluded by shared device policy.
    pub(super) fn record_policy(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::TargetPolicyRejection {
            shape: shape.into(),
            slug: SLUG_POLICY,
        });
    }
}

#[cfg(test)]
#[path = "state_proof_test.rs"]
mod state_proof_test;
