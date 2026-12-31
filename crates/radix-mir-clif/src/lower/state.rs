//! Explicit per-function lowering state machines for `FunctionLower`.
//!
//! Replaces scattered flags, optional pairs, and parallel tables on `FunctionLower` with
//! self-contained state types whose invariants are enforced by enum variants and transition
//! methods. The core machines are generic over Cranelift handles (`Var`, `V`, `B`, `P`, `F`)
//! and perform no Cranelift IR emission or I/O so bounded model checks in `state_proof_test.rs`
//! can exhaustively verify their transitions.

use std::hash::Hash;

use handroll::{FxHashMap, FxHashSet};
use radix_mir_core::{MirBlockId, MirFunctionId, MirLocalId, MirTempId, MirType, MirValueId};
use radix_types::NumericWidth;

use super::{Rep, Slot, stepped};

/// Whether a scalar return needs the runner's binary32 store rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReturnRounding {
    Preserve,
    F32,
}

/// Open-data versus other alternate-exit semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ErrorChannel {
    OpenData,
    Conversion(radix_hir::DefId),
    Other,
}

/// Alternate-exit contract of a lowered function.
///
/// Couples the error carrier representation with its channel classification so a failable
/// function can never lack a channel kind and an infallible function can never carry one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ErrorExit {
    /// Infallible function (no error channel).
    Infallible,
    /// Failable function carrying an alternate-exit representation and channel classification.
    Failable { rep: Rep, channel: ErrorChannel },
}

impl ErrorExit {
    /// Only the nominal conversion channel uses the enum record ABI. Checked
    /// text operations and stream crossing keep their separate permissions.
    pub(super) fn conversion_family(self) -> Option<radix_hir::DefId> {
        match self {
            Self::Failable {
                rep: Rep::Record,
                channel: ErrorChannel::Conversion(def),
            } => Some(def),
            _ => None,
        }
    }

    /// Checked tensor narrowing also has a structured conversion error exit.
    pub(super) fn accepts_conversion_failure(self) -> bool {
        self.accepts_checked_text_failure() || self.conversion_family().is_some()
    }

    /// Whether this function declares an alternate-exit error channel.
    pub(super) fn is_failable(self) -> bool {
        matches!(self, Self::Failable { .. })
    }

    /// Physical representation of the alternate-exit error payload, if failable.
    pub(super) fn rep(self) -> Option<Rep> {
        match self {
            Self::Infallible => None,
            Self::Failable { rep, .. } => Some(rep),
        }
    }

    /// Whether checked narrowing and conversion failures can return through this channel
    /// (text, open-data `ignotum`, or unit status).
    pub(super) fn accepts_checked_text_failure(self) -> bool {
        matches!(
            self,
            Self::Failable {
                rep: Rep::Text | Rep::Unit,
                ..
            } | Self::Failable {
                rep: Rep::Opt,
                channel: ErrorChannel::OpenData,
            }
        )
    }

    /// Whether this function is failable with a channel that cannot carry recoverable
    /// conversion failure text (and therefore traps on failure).
    pub(super) fn rejects_recoverable_text_channel(self) -> bool {
        self.is_failable() && !self.accepts_checked_text_failure()
    }

    /// Whether unrecovered sermo faults can cross this function's exit boundary
    /// (infallible trap, text channel, or optional/open-data channel).
    pub(super) fn accepts_sermo_crossing(self) -> bool {
        matches!(
            self,
            Self::Infallible
                | Self::Failable {
                    rep: Rep::Opt | Rep::Text,
                    ..
                }
        )
    }
}

/// Execution mode of the lowered function body, established from entry parameters.
///
/// Couples the generator flag with its hidden sink parameter so an ordinary function can never
/// carry a collector handle and a generator can never observe a missing collector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BodyMode<V> {
    /// Ordinary function body.
    Ordinary,
    /// Generator body carrying its hidden sink parameter (eager collector list, or 0 when running
    /// as a stepped producer).
    Generator { collector: V },
}

impl<V: Copy> BodyMode<V> {
    /// Whether this function is a generator.
    pub(super) fn is_generator(self) -> bool {
        matches!(self, Self::Generator { .. })
    }

    /// Hidden generator sink handle, if this function is a generator.
    pub(super) fn collector(self) -> Option<V> {
        match self {
            Self::Ordinary => None,
            Self::Generator { collector } => Some(collector),
        }
    }

    /// Entry block parameter index of the first non-ABI parameter (environment or user parameter).
    pub(super) fn user_param_offset(self) -> usize {
        match self {
            Self::Ordinary => 1,
            Self::Generator { .. } => 2,
        }
    }
}

/// Immutable per-function ABI contract established once entry parameters are bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FunctionAbi<V> {
    arena: V,
    body_mode: BodyMode<V>,
    ret_rep: Rep,
    return_rounding: ReturnRounding,
    error_exit: ErrorExit,
    wide_sret: Option<V>,
}

impl<V: Copy> FunctionAbi<V> {
    /// Construct the immutable ABI contract for a function whose entry parameters are bound.
    pub(super) fn new(
        arena: V,
        body_mode: BodyMode<V>,
        ret_rep: Rep,
        return_rounding: ReturnRounding,
        error_exit: ErrorExit,
    ) -> Self {
        Self {
            arena,
            body_mode,
            ret_rep,
            return_rounding,
            error_exit,
            wide_sret: None,
        }
    }

    /// Attach the hidden caller-owned stack return pointer for wide fixed-width returns.
    pub(super) fn with_wide_sret(mut self, wide_sret: Option<V>) -> Self {
        self.wide_sret = wide_sret;
        self
    }

    /// Caller-owned stack return slot for wide fixed-width returns (`W > 64`), if present.
    pub(super) fn wide_sret(&self) -> Option<V> {
        self.wide_sret
    }

    /// Hidden arena parameter bound at entry parameter 0.
    pub(super) fn arena(&self) -> V {
        self.arena
    }

    /// Function body execution mode (ordinary vs. generator with sink).
    #[cfg(test)]
    pub(super) fn body_mode(&self) -> BodyMode<V> {
        self.body_mode
    }

    /// Whether this function is a generator.
    pub(super) fn is_generator(&self) -> bool {
        self.body_mode.is_generator()
    }

    /// Hidden generator sink handle, if this function is a generator.
    pub(super) fn collector(&self) -> Option<V> {
        self.body_mode.collector()
    }

    /// Entry block parameter index of the first non-ABI parameter.
    pub(super) fn user_param_offset(&self) -> usize {
        self.body_mode.user_param_offset()
    }

    /// Physical representation of the normal return value.
    pub(super) fn ret_rep(&self) -> Rep {
        self.ret_rep
    }

    /// Whether normal scalar returns need binary32 rounding.
    pub(super) fn return_rounding(&self) -> ReturnRounding {
        self.return_rounding
    }

    /// Alternate-exit error contract.
    pub(super) fn error_exit(&self) -> ErrorExit {
        self.error_exit
    }

    /// Physical representation of the error exit, if failable.
    pub(super) fn error_rep(&self) -> Option<Rep> {
        self.error_exit.rep()
    }

    /// Whether this function declares an error exit.
    pub(super) fn is_failable(&self) -> bool {
        self.error_exit.is_failable()
    }
}

/// Computed MIR SSA value paired with its physical carrier and semantic type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DefinedValue<V> {
    pub(super) value: Option<V>,
    /// Second word of a paired carrier (the backing handle for [`Rep::ByteRef`]),
    /// if the definition moved both words.
    pub(super) second: Option<V>,
    pub(super) rep: Rep,
    pub(super) ty: MirType,
}

/// Function-local CFG block map, detached recovery-region index, and defined MIR SSA values.
#[derive(Debug)]
pub(super) struct FunctionCfg<B, V> {
    blocks: FxHashMap<MirBlockId, B>,
    recovery_regions: FxHashMap<MirTempId, MirBlockId>,
    values: FxHashMap<MirValueId, DefinedValue<V>>,
}

impl<B, V> Default for FunctionCfg<B, V> {
    fn default() -> Self {
        Self {
            blocks: FxHashMap::default(),
            recovery_regions: FxHashMap::default(),
            values: FxHashMap::default(),
        }
    }
}

impl<B: Copy + PartialEq + std::fmt::Debug, V: Copy> FunctionCfg<B, V> {
    /// Record the backend block created for a MIR block ID.
    pub(super) fn insert_block(&mut self, id: MirBlockId, block: B) {
        self.blocks.insert(id, block);
    }

    /// Look up the backend block for a MIR block ID.
    pub(super) fn block(&self, id: MirBlockId) -> Option<B> {
        self.blocks.get(&id).copied()
    }

    /// Redirect the first MIR block from the entry block to a split body block when a tensor root
    /// frame prologue is inserted between entry binding and body execution.
    pub(super) fn redirect_entry_body(&mut self, first: MirBlockId, entry: B, body: B) {
        debug_assert_eq!(self.blocks.get(&first), Some(&entry));
        self.blocks.insert(first, body);
    }

    /// Record the detached recovery entry block for a recovery temporary (first root wins).
    pub(super) fn record_recovery_region(&mut self, temp: MirTempId, root: MirBlockId) {
        self.recovery_regions.entry(temp).or_insert(root);
    }

    /// Look up the MIR entry block of a detached recovery region for `temp`.
    pub(super) fn recovery_region_id(&self, temp: MirTempId) -> Option<MirBlockId> {
        self.recovery_regions.get(&temp).copied()
    }

    /// Look up the lowered backend entry block of a detached recovery region for `temp`.
    pub(super) fn recovery_block(&self, temp: MirTempId) -> Option<B> {
        let root = self.recovery_regions.get(&temp)?;
        self.blocks.get(root).copied()
    }

    /// Record a defined MIR value ID together with its carrier value, representation, and type.
    pub(super) fn define_value(&mut self, id: MirValueId, value: Option<V>, rep: Rep, ty: MirType) {
        self.values.insert(
            id,
            DefinedValue {
                value,
                second: None,
                rep,
                ty,
            },
        );
    }

    /// Record a defined MIR value ID whose carrier is two SSA words. Both words move
    /// together: neither alone represents the value, so scalar sinks must decline
    /// instead of reading `first` in isolation.
    pub(super) fn define_value_pair(
        &mut self,
        id: MirValueId,
        first: Option<V>,
        second: Option<V>,
        rep: Rep,
        ty: MirType,
    ) {
        self.values.insert(
            id,
            DefinedValue {
                value: first,
                second,
                rep,
                ty,
            },
        );
    }

    /// Look up the computed carrier value and representation of a defined MIR value ID.
    pub(super) fn value(&self, id: MirValueId) -> Option<(Option<V>, Rep)> {
        self.values
            .get(&id)
            .filter(|entry| entry.rep != Rep::ByteRef)
            .map(|entry| (entry.value, entry.rep))
    }

    /// Look up both SSA words of a defined two-word carrier. A scalar definition
    /// reports `None` for its second word, so callers can reject half carriers
    /// instead of silently reading one word.
    pub(super) fn value_pair(&self, id: MirValueId) -> Option<(Option<V>, Option<V>, Rep)> {
        self.values
            .get(&id)
            .map(|entry| (entry.value, entry.second, entry.rep))
    }

    /// Look up the semantic type of a defined MIR value ID.
    pub(super) fn value_ty(&self, id: MirValueId) -> Option<MirType> {
        self.values.get(&id).map(|entry| entry.ty)
    }
}

/// Physical variable, carrier representation, and semantic type bound to one MIR slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotBinding<Var> {
    pub(super) var: Var,
    // Second word of a paired carrier, if present.
    second: Option<Var>,
    pub(super) rep: Rep,
    pub(super) ty: MirType,
}

/// Saved physical binding returned by [`SlotStorage::override_binding`] for scoped restoration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PreviousSlotBinding<Var> {
    var: Var,
    second: Option<Var>,
    rep: Rep,
}

impl<Var: Copy> PreviousSlotBinding<Var> {
    /// Physical variable previously bound to the overridden slot.
    pub(super) fn var(self) -> Var {
        self.var
    }
}

/// Function-local slot storage mapping MIR locals and temporaries to physical variables,
/// semantic types, unit sentinels, by-address parameter writebacks, and scratch temp allocation.
#[derive(Debug)]
pub(super) struct SlotStorage<Var> {
    entries: FxHashMap<Slot, SlotBinding<Var>>,
    unit_variables: FxHashSet<u32>,
    pointer_params: Vec<(Slot, Var)>,
    scratch_floor: u32,
}

impl<Var> Default for SlotStorage<Var> {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            unit_variables: FxHashSet::default(),
            pointer_params: Vec::new(),
            scratch_floor: 0,
        }
    }
}

impl<Var: Copy> SlotStorage<Var> {
    /// Register a non-unit slot with its physical variable, representation, and semantic type.
    pub(super) fn declare_value(&mut self, slot: Slot, var: Var, rep: Rep, ty: MirType) {
        self.entries.insert(
            slot,
            SlotBinding {
                var,
                second: None,
                rep,
                ty,
            },
        );
    }

    /// Register ordered physical words for a two-word carrier.
    pub(super) fn declare_pair(
        &mut self,
        slot: Slot,
        first: Var,
        second: Var,
        rep: Rep,
        ty: MirType,
    ) {
        self.entries.insert(
            slot,
            SlotBinding {
                var: first,
                second: Some(second),
                rep,
                ty,
            },
        );
    }

    /// Look up both words of a paired slot without treating scalar slots as pairs.
    pub(super) fn pair(&self, slot: Slot) -> Option<(Var, Var, Rep)> {
        let entry = self.entries.get(&slot)?;
        Some((entry.var, entry.second?, entry.rep))
    }

    /// Register a unit slot using a dummy variable so total slot lookup still succeeds while
    /// writes are suppressed by [`Self::is_unit_variable`].
    pub(super) fn declare_unit(&mut self, slot: Slot, var: Var, var_index: u32, ty: MirType) {
        self.entries.insert(
            slot,
            SlotBinding {
                var,
                second: None,
                rep: Rep::Unit,
                ty,
            },
        );
        self.unit_variables.insert(var_index);
    }

    /// Look up the physical variable and representation of a declared slot.
    pub(super) fn get(&self, slot: Slot) -> Option<(Var, Rep)> {
        self.entries.get(&slot).map(|entry| (entry.var, entry.rep))
    }

    /// Look up the semantic type of a declared slot.
    pub(super) fn ty(&self, slot: Slot) -> Option<MirType> {
        self.entries.get(&slot).map(|entry| entry.ty)
    }

    /// Whether `var_index` belongs to a dummy unit slot whose definitions must be ignored.
    pub(super) fn is_unit_variable(&self, var_index: u32) -> bool {
        self.unit_variables.contains(&var_index)
    }

    /// Temporarily replace a slot's physical `(var, rep)` while preserving its semantic type.
    pub(super) fn override_binding(
        &mut self,
        slot: Slot,
        var: Var,
        rep: Rep,
    ) -> Option<PreviousSlotBinding<Var>> {
        let entry = self.entries.get_mut(&slot)?;
        let previous = PreviousSlotBinding {
            var: entry.var,
            second: entry.second,
            rep: entry.rep,
        };
        entry.var = var;
        entry.second = None;
        entry.rep = rep;
        Some(previous)
    }

    /// Restore a slot's physical `(var, rep)` saved by [`Self::override_binding`].
    pub(super) fn restore_binding(&mut self, slot: Slot, previous: PreviousSlotBinding<Var>) {
        if let Some(entry) = self.entries.get_mut(&slot) {
            entry.var = previous.var;
            entry.second = previous.second;
            entry.rep = previous.rep;
        }
    }

    /// Record a by-address mutable parameter slot and the variable holding its caller address.
    pub(super) fn push_pointer_param(&mut self, slot: Slot, address: Var) {
        self.pointer_params.push((slot, address));
    }

    /// Snapshot all by-address mutable parameter `(slot, address)` pairs for return writeback.
    pub(super) fn pointer_params_snapshot(&self) -> Vec<(Slot, Var)> {
        self.pointer_params.clone()
    }

    /// Snapshot all declared `(slot, var, rep)` entries for entry zero-initialization.
    pub(super) fn bindings_snapshot(&self) -> Vec<(Slot, Var, Rep)> {
        self.entries
            .iter()
            .map(|(slot, entry)| (*slot, entry.var, entry.rep))
            .collect()
    }

    /// Allocate a fresh scratch temporary ID strictly above every declared and previously
    /// synthesized temporary in this function.
    pub(super) fn allocate_scratch_temp(&mut self) -> MirTempId {
        let next = self
            .entries
            .keys()
            .filter_map(|slot| match slot {
                Slot::Temp(id) => Some(id.0 + 1),
                Slot::Local(_) => None,
            })
            .max()
            .unwrap_or(0)
            .max(self.scratch_floor);
        self.scratch_floor = next + 1;
        MirTempId(next)
    }
}

/// Function-level `b64 ↦ u64` exact bit-pattern flow plan.
///
/// Couples admission with the set of tracked exact slots so a declined plan can never retain
/// stale tracked slots.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) enum BitPatternFlow {
    /// Exact bit-pattern flow was rejected (or not installed); `b64 ↦ u64` conversions decline.
    #[default]
    Declined,
    /// Exact bit-pattern flow succeeded; owns the slots permitted to carry `u64` bit patterns.
    Active(FxHashSet<Slot>),
}

impl BitPatternFlow {
    /// Whether `b64 ↦ u64` exact bit-pattern conversions are admitted in this function.
    pub(super) fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// Whether `slot` is owned by an active exact bit-pattern flow plan.
    pub(super) fn contains(&self, slot: Slot) -> bool {
        match self {
            Self::Declined => false,
            Self::Active(slots) => slots.contains(&slot),
        }
    }
}

/// Return integer carrier mode for this function.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ReturnCarrier {
    /// Ordinary integer returns narrow to `i64`.
    #[default]
    Narrow,
    /// Function returns an exact `u64` bit pattern from a tracked pattern slot.
    U64Pattern,
}

/// Provenance of a wide (`i128`) SSA value.
///
/// A sign-extended `i64` and a literal unsigned constant above `i64::MAX` are mutually exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WideValueOrigin {
    /// Produced by sign-extending an `i64` value; mathematically within `[i64::MIN, i64::MAX]`.
    NarrowSignExt,
    /// Unsigned literal constant strictly greater than `i64::MAX`.
    HugeUnsigned,
}

/// Integer widening, wrapping-store region, and `u64` bit-pattern carrier state.
#[derive(Debug)]
pub(super) struct IntCarrierState<V> {
    bit_pattern: BitPatternFlow,
    return_carrier: ReturnCarrier,
    wide_slots: FxHashSet<Slot>,
    wrapping_temps: FxHashMap<MirTempId, NumericWidth>,
    pattern_params: FxHashSet<MirLocalId>,
    mutable_u64_params: FxHashSet<MirLocalId>,
    wide_values: FxHashMap<V, WideValueOrigin>,
}

impl<V: Copy + Eq + Hash> IntCarrierState<V> {
    /// Initialize integer carrier tracking with precomputed store-rooted wrapping regions.
    pub(super) fn new(wrapping_temps: FxHashMap<MirTempId, NumericWidth>) -> Self {
        Self {
            bit_pattern: BitPatternFlow::Declined,
            return_carrier: ReturnCarrier::Narrow,
            wide_slots: FxHashSet::default(),
            wrapping_temps,
            pattern_params: FxHashSet::default(),
            mutable_u64_params: FxHashSet::default(),
            wide_values: FxHashMap::default(),
        }
    }

    /// Install the result of `wide::bit_pattern_plan` and whether this function returns a pattern.
    pub(super) fn install_bit_pattern(
        &mut self,
        plan: Option<FxHashSet<Slot>>,
        returns_pattern: bool,
    ) {
        self.bit_pattern = match plan {
            Some(slots) => BitPatternFlow::Active(slots),
            None => BitPatternFlow::Declined,
        };
        self.return_carrier = if returns_pattern {
            ReturnCarrier::U64Pattern
        } else {
            ReturnCarrier::Narrow
        };
    }

    /// Whether `b64 ↦ u64` exact bit-pattern conversions are admitted.
    pub(super) fn is_bit_pattern_active(&self) -> bool {
        self.bit_pattern.is_active()
    }

    /// Whether `slot` is a tracked exact-value slot in an active bit-pattern plan.
    pub(super) fn is_pattern_slot(&self, slot: Slot) -> bool {
        self.bit_pattern.contains(slot)
    }

    /// Whether this function returns an exact `u64` bit pattern.
    pub(super) fn returns_u64_pattern(&self) -> bool {
        self.return_carrier == ReturnCarrier::U64Pattern
    }

    /// Mark `slot` as backed by an `i128` wide carrier variable.
    pub(super) fn mark_wide_slot(&mut self, slot: Slot) {
        self.wide_slots.insert(slot);
    }

    /// Whether `slot` is backed by an `i128` wide carrier variable.
    pub(super) fn is_wide_slot(&self, slot: Slot) -> bool {
        self.wide_slots.contains(&slot)
    }

    /// Look up the fixed-width wrapping store region width for `temp`, if any.
    pub(super) fn wrapping_width(&self, temp: MirTempId) -> Option<NumericWidth> {
        self.wrapping_temps.get(&temp).copied()
    }

    /// Mark a parameter local as receiving an exact `u64` bit pattern.
    pub(super) fn mark_pattern_param(&mut self, local: MirLocalId) {
        self.pattern_params.insert(local);
    }

    /// Whether `local` is a parameter carrying an exact `u64` bit pattern.
    pub(super) fn is_pattern_param(&self, local: MirLocalId) -> bool {
        self.pattern_params.contains(&local)
    }

    /// Mark a mutable-reference `u64` parameter that must keep its `i64` ABI carrier.
    pub(super) fn mark_mutable_u64_param(&mut self, local: MirLocalId) {
        self.mutable_u64_params.insert(local);
    }

    /// Whether `local` is a mutable-reference `u64` parameter.
    pub(super) fn is_mutable_u64_param(&self, local: MirLocalId) -> bool {
        self.mutable_u64_params.contains(&local)
    }

    /// Record a wide value produced by sign-extending an `i64`.
    pub(super) fn record_narrow_wide(&mut self, value: V) {
        self.wide_values
            .insert(value, WideValueOrigin::NarrowSignExt);
    }

    /// Record a wide unsigned literal constant strictly greater than `i64::MAX`.
    pub(super) fn record_huge_value(&mut self, value: V) {
        self.wide_values
            .insert(value, WideValueOrigin::HugeUnsigned);
    }

    /// Whether `value` is a sign-extended `i64` wide value.
    pub(super) fn is_narrow_wide(&self, value: V) -> bool {
        self.wide_values.get(&value) == Some(&WideValueOrigin::NarrowSignExt)
    }

    /// Whether `value` is an unsigned literal constant strictly greater than `i64::MAX`.
    pub(super) fn is_huge_value(&self, value: V) -> bool {
        self.wide_values.get(&value) == Some(&WideValueOrigin::HugeUnsigned)
    }
}

/// Read policy for optional-parameter locals whose backing slot holds an optional box.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum OptionalReadMode {
    /// Ordinary reads unwrap the box into the parameter's declared plain type (none traps).
    #[default]
    Unwrap,
    /// Option operations (`IsNil`, `IsNotNil`, `Unwrap`, `Coalesce`, `Chain`) read the raw box.
    RawBox,
}

/// Optional-parameter local table paired with its scoped read mode.
#[derive(Debug, Default)]
pub(super) struct OptionalReadState {
    locals: FxHashMap<MirLocalId, MirType>,
    mode: OptionalReadMode,
}

impl OptionalReadState {
    /// Register an optional-parameter local together with its declared plain type.
    pub(super) fn register_param(&mut self, local: MirLocalId, ty: MirType) {
        self.locals.insert(local, ty);
    }

    /// Enter [`OptionalReadMode::RawBox`] unconditionally, returning the previous mode to restore.
    pub(super) fn enter_raw(&mut self) -> OptionalReadMode {
        std::mem::replace(&mut self.mode, OptionalReadMode::RawBox)
    }

    /// Enter [`OptionalReadMode::RawBox`] when `raw` is true, or inherit the current mode when
    /// `raw` is false; returns the previous mode for explicit restoration.
    pub(super) fn enter_raw_if(&mut self, raw: bool) -> OptionalReadMode {
        let previous = self.mode;
        if raw {
            self.mode = OptionalReadMode::RawBox;
        }
        previous
    }

    /// Restore a mode saved by [`Self::enter_raw`] or [`Self::enter_raw_if`].
    pub(super) fn restore(&mut self, previous: OptionalReadMode) {
        self.mode = previous;
    }

    /// Return the declared plain type to unwrap into when reading `local`, or `None` when in
    /// [`OptionalReadMode::RawBox`] or when `local` is not an optional-parameter local.
    pub(super) fn unwrap_target(&self, local: MirLocalId) -> Option<MirType> {
        match self.mode {
            OptionalReadMode::RawBox => None,
            OptionalReadMode::Unwrap => self.locals.get(&local).copied(),
        }
    }

    /// Inspect the active optional-read mode.
    #[cfg(test)]
    pub(super) fn mode(&self) -> OptionalReadMode {
        self.mode
    }
}

/// Open shadow-stack root frame data for a function holding tensors or tensor-bearing tuples.
///
/// A bridged tensor is a registry handle in a variable, which the collector cannot see. A tuple
/// variable is a runtime list whose tensor cells are likewise invisible unless its list pointer is
/// published with the aggregate tag. Functions with either kind of slot open a frame, update tuple
/// roots on assignment, and publish tensor roots before collecting calls. The prologue is emitted
/// last because the frame size is known only once the body has been lowered.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ActiveTensorRoots<Var, V, B> {
    /// The frame address, defined by the prologue.
    pub(super) base: Var,
    /// Base of the assignment-updated tuple region, after the transient tensor words.
    pub(super) tuples: Var,
    /// Tuple arguments bound in the entry block, published once by the prologue.
    pub(super) tuple_params: Vec<(usize, V)>,
    /// The block that opens the frame and enters the body.
    pub(super) prologue: B,
    /// The body's first block.
    pub(super) body: B,
    /// The most transient tensor words any publication needed.
    pub(super) words: usize,
    /// Tensor-typed slots in declaration order.
    pub(super) tensor_slots: Vec<Slot>,
    /// Tensor-bearing tuple slots, published as tagged roots.
    pub(super) tuple_slots: Vec<Var>,
    /// Tensor values computed so far in the current block.
    pub(super) block_tensors: Vec<V>,
}

/// Shadow-stack root frame lifecycle for a lowered function.
///
/// Starts in [`Self::Declaring`] while function slots are registered, then transitions once to
/// either [`Self::Inactive`] (no frame needed) or [`Self::Active`] (frame open for body lowering).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RootFrameState<Var, V, B> {
    /// Slot-declaration phase before frame activation.
    Declaring {
        tensor_slots: Vec<Slot>,
        tuple_slots: Vec<Var>,
    },
    /// Function needs no tensor/tuple root frame.
    Inactive,
    /// Root frame is open for body lowering and will emit its prologue at finalization.
    Active(ActiveTensorRoots<Var, V, B>),
}

impl<Var, V, B> Default for RootFrameState<Var, V, B> {
    fn default() -> Self {
        Self::Declaring {
            tensor_slots: Vec::new(),
            tuple_slots: Vec::new(),
        }
    }
}

impl<Var: Copy + PartialEq, V: Copy, B: Copy> RootFrameState<Var, V, B> {
    /// Record a declared tensor slot. Synthetic scratch slots declared during body lowering are
    /// appended when active and ignored when inactive.
    pub(super) fn register_tensor_slot(&mut self, slot: Slot) {
        match self {
            Self::Declaring { tensor_slots, .. } => tensor_slots.push(slot),
            Self::Active(active) => active.tensor_slots.push(slot),
            Self::Inactive => {}
        }
    }

    /// Record a declared tensor-bearing tuple slot. Synthetic scratch slots declared during body
    /// lowering are appended when active and ignored when inactive.
    pub(super) fn register_tuple_slot(&mut self, var: Var) {
        match self {
            Self::Declaring { tuple_slots, .. } => tuple_slots.push(var),
            Self::Active(active) => active.tuple_slots.push(var),
            Self::Inactive => {}
        }
    }

    /// Whether the slots declared so far require opening a shadow-stack root frame.
    pub(super) fn needs_frame(&self, has_device: bool) -> bool {
        match self {
            Self::Declaring {
                tensor_slots,
                tuple_slots,
            } => !tensor_slots.is_empty() || (has_device && !tuple_slots.is_empty()),
            Self::Inactive => false,
            Self::Active(_) => true,
        }
    }

    /// Find the tuple-region word index for `var` during declaration or active lowering.
    pub(super) fn tuple_slot_index(&self, var: Var) -> Option<usize> {
        let tuple_slots = match self {
            Self::Declaring { tuple_slots, .. } => tuple_slots,
            Self::Active(active) => &active.tuple_slots,
            Self::Inactive => return None,
        };
        tuple_slots.iter().position(|root| *root == var)
    }

    /// Finalize slot declaration with no root frame.
    pub(super) fn finish_declaring_inactive(&mut self) {
        if matches!(self, Self::Declaring { .. }) {
            *self = Self::Inactive;
        }
    }

    /// Transition from [`Self::Declaring`] to [`Self::Active`], moving the registered tensor and
    /// tuple slots into the open frame.
    pub(super) fn activate(
        &mut self,
        base: Var,
        tuples: Var,
        tuple_params: Vec<(usize, V)>,
        prologue: B,
        body: B,
    ) {
        let (tensor_slots, tuple_slots) = match std::mem::replace(self, Self::Inactive) {
            Self::Declaring {
                tensor_slots,
                tuple_slots,
            } => (tensor_slots, tuple_slots),
            other => {
                *self = other;
                return;
            }
        };
        *self = Self::Active(ActiveTensorRoots {
            base,
            tuples,
            tuple_params,
            prologue,
            body,
            words: 0,
            tensor_slots,
            tuple_slots,
            block_tensors: Vec::new(),
        });
    }

    /// Whether an active root frame is open for this function.
    pub(super) fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// Borrow the active root frame, if open.
    pub(super) fn active(&self) -> Option<&ActiveTensorRoots<Var, V, B>> {
        match self {
            Self::Active(active) => Some(active),
            Self::Declaring { .. } | Self::Inactive => None,
        }
    }

    /// Clear block-local transient tensor handles when entering a new MIR block.
    pub(super) fn on_block_start(&mut self) {
        if let Self::Active(active) = self {
            active.block_tensors.clear();
        }
    }

    /// Record a transient tensor value computed in the current block.
    pub(super) fn record_block_tensor(&mut self, handle: V) {
        if let Self::Active(active) = self {
            active.block_tensors.push(handle);
        }
    }

    /// Update the high-water mark of published transient tensor words.
    pub(super) fn record_published_words(&mut self, words: usize) {
        if let Self::Active(active) = self {
            active.words = active.words.max(words);
        }
    }

    /// If `var` is a tracked tuple root in an active frame, return `(tuples_base_var, word_index)`.
    pub(super) fn tuple_root_slot(&self, var: Var) -> Option<(Var, usize)> {
        let active = self.active()?;
        let word = active.tuple_slots.iter().position(|root| *root == var)?;
        Some((active.tuples, word))
    }
}

/// Pending shape-check error handle waiting for an adjacent `TryCall`.
///
/// A shape obligation is recoverable only when immediately followed by `TryCall`. Any intervening
/// statement or non-`TryCall` terminator traps it, and entering a new block clears it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PendingShapeError<V> {
    #[default]
    Clear,
    Pending(V),
}

impl<V: Copy> PendingShapeError<V> {
    /// Arm a pending shape-check error handle produced by `TensorShapeCheck`.
    pub(super) fn arm(&mut self, error: V) {
        *self = Self::Pending(error);
    }

    /// Whether a shape-check error handle is currently pending.
    pub(super) fn is_pending(&self) -> bool {
        matches!(self, Self::Pending(_))
    }

    /// Consume the pending error handle for an immediately following `TryCall`.
    pub(super) fn take_for_try_call(&mut self) -> Option<V> {
        match std::mem::replace(self, Self::Clear) {
            Self::Clear => None,
            Self::Pending(error) => Some(error),
        }
    }

    /// Consume the pending error handle to emit a fatal trap before a non-`TryCall` instruction.
    pub(super) fn take_for_trap(&mut self) -> Option<V> {
        match std::mem::replace(self, Self::Clear) {
            Self::Clear => None,
            Self::Pending(error) => Some(error),
        }
    }

    /// Reset any pending error handle at the start of a new MIR block.
    pub(super) fn reset_for_block(&mut self) {
        *self = Self::Clear;
    }
}

/// Handled-block routing mode for device launches within a function.
///
/// Functions that open an omnia device block on a device route read the bridge's block-stack
/// depth once at entry (`base`) and record each handler site `(handler_block, error_place)` so
/// queued faults can be routed to their enclosing `cape` handler.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) enum DeviceBlockRouting<Var, P> {
    /// No omnia device block is opened in this function on a device route.
    #[default]
    Direct,
    /// Function opens at least one omnia device block and routes queued faults through the bridge.
    AllRouted {
        base: Var,
        sites: Vec<(MirBlockId, P)>,
    },
}

impl<Var: Copy, P> DeviceBlockRouting<Var, P> {
    /// Activate omnia handled-block routing with its entry stack base and collected sites.
    pub(super) fn enable_omnia(&mut self, base: Var, sites: Vec<(MirBlockId, P)>) {
        *self = Self::AllRouted { base, sites };
    }

    /// Whether this function routes device launches under an omnia block stack.
    pub(super) fn is_omnia_routed(&self) -> bool {
        matches!(self, Self::AllRouted { .. })
    }

    /// Variable holding this function's entry block-stack depth, when omnia-routed.
    pub(super) fn base(&self) -> Option<Var> {
        match self {
            Self::Direct => None,
            Self::AllRouted { base, .. } => Some(*base),
        }
    }

    /// Handler sites `(handler_block, error_place)` collected for omnia fault routing.
    pub(super) fn sites(&self) -> Option<&[(MirBlockId, P)]> {
        match self {
            Self::Direct => None,
            Self::AllRouted { sites, .. } => Some(sites),
        }
    }
}

/// Device-execution lowering state for a single function: shadow-stack roots, adjacent
/// shape-obligation handoff, and omnia device-block fault routing.
#[derive(Debug)]
pub(super) struct DeviceLowerState<Var, V, B, P> {
    pub(super) roots: RootFrameState<Var, V, B>,
    pub(super) shape_error: PendingShapeError<V>,
    pub(super) blocks: DeviceBlockRouting<Var, P>,
}

impl<Var, V, B, P> Default for DeviceLowerState<Var, V, B, P> {
    fn default() -> Self {
        Self {
            roots: RootFrameState::default(),
            shape_error: PendingShapeError::default(),
            blocks: DeviceBlockRouting::default(),
        }
    }
}

impl<Var: Copy + PartialEq, V: Copy, B: Copy, P> DeviceLowerState<Var, V, B, P> {
    /// Reset all block-scoped device lowering state upon entering a new MIR block.
    pub(super) fn on_block_start(&mut self) {
        self.roots.on_block_start();
        self.shape_error.reset_for_block();
    }
}

/// Function-local cache of imported runtime symbols and direct MIR callee references.
#[derive(Debug)]
pub(super) struct CallRefCache<F> {
    pub(super) runtime: FxHashMap<&'static str, F>,
    pub(super) functions: FxHashMap<MirFunctionId, F>,
}

impl<F> Default for CallRefCache<F> {
    fn default() -> Self {
        Self {
            runtime: FxHashMap::default(),
            functions: FxHashMap::default(),
        }
    }
}

/// Lazy stepped-cursor walks and static conversation (`sermo`) protocol facts for a function.
#[derive(Default)]
pub(super) struct ProtocolState {
    /// Consumer state of the stepped cursor walks this function lowers lazily.
    pub(super) stepped: FxHashMap<MirTempId, stepped::SteppedCursor>,
    /// Static conversation route → handler function IDs known to this function.
    pub(super) sermo_handlers: FxHashMap<Slot, MirFunctionId>,
    /// Slots holding a `valor` box whose static source type is a byte list.
    pub(super) byte_list_valors: FxHashSet<Slot>,
    /// Conversation handles opened once and consumed by a single `sermo_convert`.
    pub(super) one_shot_sermo: FxHashSet<Slot>,
    /// Clock conversations from async bodies eligible for an explicitly admitted host timer.
    pub(super) async_timer_sermo: FxHashSet<Slot>,
}

#[cfg(test)]
#[path = "state_proof_test.rs"]
mod state_proof_test;
