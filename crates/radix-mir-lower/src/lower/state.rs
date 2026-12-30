//! Pure state machines for per-function MIR body lowering.
//!
//! This module extracts the stateful control-flow, capture-boundary, resource-scope,
//! eligibility-scope, device-block, return-redirection, element-writeback, pattern-binding,
//! witness-call, and CFG-frontier transitions out of `FunctionBuilder`. Every type here is pure
//! data with no I/O, FFI, or `TypeTable`/`Interner` dependency, so companion bounded BFS model
//! checks in `state_proof_test.rs` can exhaustively verify coupled invariants and transition
//! legality without constructing a full compiler pipeline.

use super::{
    BreakableContext, CallWitnessSubstitution, CarriedReduceContext, DefId, DeviceBlockContext, ElementWriteback,
    EligibilityScopeContext, FilumCapture, FxHashMap, FxHashSet, HandlerContext, HirId, IndexId, MirBlockId,
    MirClosureCallee, MirClosureEnvironment, MirDeviceFunctionMetadataMap, MirDeviceRole, MirFunction, MirFunctionId,
    MirKernelShaderStage, MirLocalDecl, MirLocalId, MirParam, MirPlace, MirTempId, MirType, PendingWitnessArg,
    ReductionFoldContext, ResourceScope, ShapeRelation, Span, Symbol, SyntheticHelperKey, TrapCarrier, TrapContext,
    TypeId, lane_form, place,
};

/// Active block emission frontier and most-recently-terminated block tracker.
///
/// `current == None` means no open emission frontier; `last_terminated` remembers the block
/// sealed by the most recent terminator (surviving `switch_to` so diverging handled bodies can
/// inspect whether their last block ended in `Unreachable`), and resets only when blocks are
/// drained by `finish_blocks`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CfgFrontier {
    current: Option<MirBlockId>,
    last_terminated: Option<MirBlockId>,
}

impl CfgFrontier {
    /// Current open emission frontier, if any.
    pub(super) const fn current(&self) -> Option<MirBlockId> {
        self.current
    }

    /// Most recently terminated block since construction or last `reset`.
    pub(super) const fn last_terminated(&self) -> Option<MirBlockId> {
        self.last_terminated
    }

    /// Select `block` as the frontier if open, or clear the frontier if `block` is already
    /// terminated (never reopening a sealed block).
    pub(super) fn switch_to(&mut self, block: MirBlockId, is_terminated: bool) {
        self.current = if is_terminated { None } else { Some(block) };
    }

    /// Restore a saved frontier snapshot directly (used by temporary sub-block captures that
    /// truncate their own scratch blocks afterward).
    pub(super) fn restore_current(&mut self, saved: Option<MirBlockId>) {
        self.current = saved;
    }

    /// Clear only the active frontier without altering `last_terminated` (used when an invalid
    /// append/terminate notices an already-sealed block).
    pub(super) fn clear_current(&mut self) {
        self.current = None;
    }

    /// Record that `block` received a terminator, sealing the frontier and updating
    /// `last_terminated`.
    pub(super) fn on_terminated(&mut self, block: MirBlockId) {
        self.current = None;
        self.last_terminated = Some(block);
    }

    /// If `block` is the current frontier, clear it after sealing it as unreachable.
    pub(super) fn on_sealed(&mut self, block: MirBlockId) {
        if self.current == Some(block) {
            self.current = None;
        }
    }

    /// Clear both frontier pointers when blocks are drained.
    pub(super) fn reset(&mut self) {
        self.current = None;
        self.last_terminated = None;
    }
}

/// Argument-lowering frame for one call. Frames nest because an argument can contain a call.
///
/// An `InProgress` frame tracks the current argument ordinal and collects deferred witness-ended
/// stores; once all arguments have been lowered, `end_frame` transitions it to `Completed` so
/// inner conversions ignore it while the enclosing call's shape check drains `pending`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum WitnessCallFrame<T> {
    InProgress { current: u32, pending: Vec<T> },
    Completed { pending: Vec<T> },
}

impl<T> WitnessCallFrame<T> {
    const fn is_in_progress(&self) -> bool {
        matches!(self, Self::InProgress { .. })
    }
}

/// Stack of active and awaiting-drain call-argument witness frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WitnessCallStack<T> {
    frames: Vec<WitnessCallFrame<T>>,
}

impl<T> Default for WitnessCallStack<T> {
    fn default() -> Self {
        Self { frames: Vec::new() }
    }
}

impl<T> WitnessCallStack<T> {
    /// Start an argument-lowering frame, discarding any completed frames whose call never
    /// drained and returning their undrained entries so the caller can diagnose each one.
    pub(super) fn begin_frame(&mut self) -> Vec<T> {
        let undrained = self.discard_completed_from(0);
        self.frames
            .push(WitnessCallFrame::InProgress { current: 0, pending: Vec::new() });
        undrained
    }

    /// Drop completed frames at or above `start` (in reverse frame order), returning every
    /// undrained pending entry so no deferred witness store is silently lost.
    pub(super) fn discard_completed_from(&mut self, start: usize) -> Vec<T> {
        let mut undrained = Vec::new();
        let mut index = self.frames.len();
        while index > start {
            index -= 1;
            if self.frames[index].is_in_progress() {
                continue;
            }
            if let WitnessCallFrame::Completed { pending } = self.frames.remove(index) {
                undrained.extend(pending);
            }
        }
        undrained
    }

    /// Transition the innermost `InProgress` frame to `Completed` without dropping its pending
    /// stores. Any completed frames above it belong to inner calls that returned without draining
    /// and are discarded and returned for diagnosis.
    pub(super) fn end_frame(&mut self) -> Vec<T> {
        let Some(index) = self.active_frame_index() else {
            return Vec::new();
        };
        let undrained = self.discard_completed_from(index + 1);
        let pending = match &mut self.frames[index] {
            WitnessCallFrame::InProgress { pending, .. } => std::mem::take(pending),
            WitnessCallFrame::Completed { .. } => return undrained,
        };
        self.frames[index] = WitnessCallFrame::Completed { pending };
        undrained
    }

    /// Index of the innermost `InProgress` frame; completed frames awaiting a drain are inert.
    pub(super) fn active_frame_index(&self) -> Option<usize> {
        self.frames
            .iter()
            .rposition(WitnessCallFrame::is_in_progress)
    }

    /// Whether an `InProgress` frame is currently active.
    #[cfg(test)]
    pub(super) fn has_active_frame(&self) -> bool {
        self.active_frame_index().is_some()
    }

    /// Current argument ordinal of the innermost `InProgress` frame, if any.
    pub(super) fn active_argument_ordinal(&self) -> Option<u32> {
        self.frames.iter().rev().find_map(|frame| match frame {
            WitnessCallFrame::InProgress { current, .. } => Some(*current),
            WitnessCallFrame::Completed { .. } => None,
        })
    }

    /// Record the argument position the innermost `InProgress` frame is lowering.
    pub(super) fn set_argument(&mut self, ordinal: u32) {
        for frame in self.frames.iter_mut().rev() {
            if let WitnessCallFrame::InProgress { current, .. } = frame {
                *current = ordinal;
                return;
            }
        }
    }

    /// Append a deferred store entry to the innermost `InProgress` frame.
    /// Returns `true` if an `InProgress` frame accepted the entry, `false` otherwise.
    pub(super) fn push_pending(&mut self, entry: T) -> bool {
        for frame in self.frames.iter_mut().rev() {
            if let WitnessCallFrame::InProgress { pending, .. } = frame {
                pending.push(entry);
                return true;
            }
        }
        false
    }

    /// Borrow pending entries of the top frame if and only if it is `Completed`.
    pub(super) fn peek_completed_top(&self) -> Option<&[T]> {
        match self.frames.last() {
            Some(WitnessCallFrame::Completed { pending }) => Some(pending.as_slice()),
            Some(WitnessCallFrame::InProgress { .. }) | None => None,
        }
    }

    /// Pop the top frame if and only if it is `Completed`.
    pub(super) fn pop_completed_top(&mut self) -> Option<Vec<T>> {
        if matches!(self.frames.last(), Some(WitnessCallFrame::Completed { .. })) {
            match self.frames.pop() {
                Some(WitnessCallFrame::Completed { pending }) => Some(pending),
                Some(WitnessCallFrame::InProgress { .. }) | None => None,
            }
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(super) fn frames(&self) -> &[WitnessCallFrame<T>] {
        &self.frames
    }
}

/// Whether `casu A aut B` pattern alternatives reuse locals across alternatives or allocate fresh
/// locals per binding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PatternBindingMode {
    #[default]
    Fresh,
    SharedAcrossAlternatives,
}

impl PatternBindingMode {
    pub(super) const fn from_shared(shared: bool) -> Self {
        if shared {
            Self::SharedAcrossAlternatives
        } else {
            Self::Fresh
        }
    }

    pub(super) const fn is_shared(self) -> bool {
        matches!(self, Self::SharedAcrossAlternatives)
    }
}

/// Writeback collection mode for host record-tensor elements reached by an assignment target.
///
/// Outside an assignment target, collection is `Inactive`. Entering an assignment target pushes a
/// `Collecting` list; lowering receiver/index inputs temporarily suspends collection to `Inactive`
/// so unrelated reads are not written back.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) enum ElementWritebackState<W> {
    #[default]
    Inactive,
    Collecting(Vec<W>),
}

impl<W> ElementWritebackState<W> {
    /// Start collecting writebacks, returning the previous outer state to restore on exit.
    pub(super) fn begin_collection(&mut self) -> Self {
        std::mem::replace(self, Self::Collecting(Vec::new()))
    }

    /// Finish collecting writebacks, restoring `outer` and returning the collected entries.
    pub(super) fn finish_collection(&mut self, outer: Self) -> Vec<W> {
        match std::mem::replace(self, outer) {
            Self::Collecting(entries) => entries,
            Self::Inactive => Vec::new(),
        }
    }

    /// Temporarily suspend collection (switching to `Inactive`), returning the saved state.
    pub(super) fn suspend(&mut self) -> Self {
        std::mem::replace(self, Self::Inactive)
    }

    /// Restore a previously suspended state.
    pub(super) fn restore(&mut self, previous: Self) {
        *self = previous;
    }

    /// Record a writeback entry if collection is currently active.
    pub(super) fn record(&mut self, entry: W) -> bool {
        match self {
            Self::Collecting(entries) => {
                entries.push(entry);
                true
            }
            Self::Inactive => false,
        }
    }

    #[cfg(test)]
    pub(super) const fn is_collecting(&self) -> bool {
        matches!(self, Self::Collecting(_))
    }
}

/// Where a valued or valueless `redde` statement routes inside the current body.
///
/// Replaces the previously separate `reduction_fold: Option<...>` and `filum_capture: Option<...>`
/// fields, making it unrepresentable for both redirection targets to be active simultaneously.
#[derive(Clone, Default)]
pub(super) enum ReturnTarget<Fold, Capture> {
    /// Ordinary function return.
    #[default]
    Function,
    /// Inline reduction fold: valued `redde` updates the fold accumulator and jumps to the loop
    /// continuation instead of returning from the enclosing function.
    ReductionFold(Box<Fold>),
    /// Captured `filum` or `scan` term body: valued `redde` stores into `term_result` and exits
    /// the term; valueless `redde` is rejected.
    ThreadCapture(Capture),
}

impl<Fold, Capture> ReturnTarget<Fold, Capture> {
    pub(super) fn replace(&mut self, next: Self) -> Self {
        std::mem::replace(self, next)
    }

    pub(super) fn reduction_fold(&self) -> Option<&Fold> {
        match self {
            Self::ReductionFold(fold) => Some(fold),
            Self::Function | Self::ThreadCapture(_) => None,
        }
    }

    pub(super) fn reduction_fold_mut(&mut self) -> Option<&mut Fold> {
        match self {
            Self::ReductionFold(fold) => Some(fold),
            Self::Function | Self::ThreadCapture(_) => None,
        }
    }

    pub(super) const fn filum_capture(&self) -> Option<&Capture> {
        match self {
            Self::ThreadCapture(capture) => Some(capture),
            Self::Function | Self::ReductionFold(_) => None,
        }
    }
}

/// Coupled lexical control-flow, capture-boundary, resource-scope, device-block, and eligibility
/// state for one function body under construction.
///
/// Key invariants proven in `state_proof_test.rs`:
/// - `handlers` and `traps` share the monotonic `capture_depth` counter and therefore have
///   strictly increasing, pairwise-disjoint depths in `1..=capture_depth`.
/// - `take_innermost_trap` selects a trap if and only if its depth exceeds the innermost handler's
///   depth, atomically latching `trap.error_paths = true`.
/// - `record_resource_local` and `record_resource_temp` deduplicate and mirror into both the
///   innermost `resource_scopes` frame and the innermost `handlers` frame.
/// - `eligibility_scopes` snapshot `(breakables.len(), capture_depth)` so break/continue exits
///   and capture-boundary exits never drift from the stacks they cross.
/// - `device_blocks` snapshot `breakables.len()` so break/continue/return exits match enclosing
///   handled regions.
#[derive(Clone, Default)]
pub(super) struct ControlScopeState {
    pub(super) breakables: Vec<BreakableContext>,
    /// Active `(filum.domain, lane_owner)` pairs for resolving shared comma-head lane destinations.
    pub(super) lane_owners: Vec<(u32, HirId)>,
    pub(super) carried_reduces: Vec<CarriedReduceContext>,
    pub(super) carried_ranges: Vec<radix_mir::validate::MirCarriedRange>,
    pub(super) handlers: Vec<HandlerContext>,
    pub(super) traps: Vec<TrapContext>,
    capture_depth: usize,
    pub(super) resource_scopes: Vec<ResourceScope>,
    pub(super) device_blocks: Vec<DeviceBlockContext>,
    pub(super) eligibility_scopes: Vec<EligibilityScopeContext>,
    pub(super) return_target: ReturnTarget<ReductionFoldContext, FilumCapture>,
    pub(super) writebacks: ElementWritebackState<ElementWriteback>,
    pub(super) pattern_binding_mode: PatternBindingMode,
    pub(super) witness_calls: WitnessCallStack<PendingWitnessArg>,
    /// Identity of the call whose shape check is running, for substituting callee
    /// generic size terms. Set only for the duration of that check and its
    /// deferred witness drains; restored to the saved outer value afterwards.
    pub(super) call_witness_substitution: Option<CallWitnessSubstitution>,
}

impl ControlScopeState {
    /// Open a new lexical resource scope.
    pub(super) fn begin_resource_scope(&mut self) {
        self.resource_scopes.push(ResourceScope::default());
    }

    /// Current lexical resource-scope depth.
    pub(super) fn resource_scope_depth(&self) -> usize {
        self.resource_scopes.len()
    }

    /// Record a resource-bearing local in the innermost lexical scope and innermost handler,
    /// avoiding duplicate release records in either.
    pub(super) fn record_resource_local(&mut self, local: MirLocalId) {
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.locals.contains(&local)
        {
            scope.locals.push(local);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_locals.contains(&local)
        {
            handler.resource_locals.push(local);
        }
    }

    /// Record a resource-bearing temporary in the innermost lexical scope and innermost handler,
    /// avoiding duplicate release records in either.
    pub(super) fn record_resource_temp(&mut self, temp: MirTempId) {
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.temps.contains(&temp)
        {
            scope.temps.push(temp);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_temps.contains(&temp)
        {
            handler.resource_temps.push(temp);
        }
    }

    /// Pop all resource scopes deeper than `depth`, returning them in innermost-first release
    /// order.
    pub(super) fn pop_inner_resource_scopes(&mut self, depth: usize) -> Vec<ResourceScope> {
        let mut released = Vec::new();
        while self.resource_scopes.len() > depth {
            let Some(scope) = self.resource_scopes.pop() else {
                break;
            };
            released.push(scope);
        }
        released
    }

    /// Clone scopes deeper than `depth` in innermost-first release order without popping the
    /// normal-path scope stack (for trap error edges).
    pub(super) fn peek_inner_resource_scopes(&self, depth: usize) -> Vec<ResourceScope> {
        self.resource_scopes
            .get(depth..)
            .unwrap_or_default()
            .iter()
            .rev()
            .cloned()
            .collect()
    }

    /// Rebalance the resource scope stack to `depth` without returning scopes for release.
    pub(super) fn drop_inner_resource_scopes(&mut self, depth: usize) {
        if self.resource_scopes.len() > depth {
            self.resource_scopes.truncate(depth);
        }
    }

    /// Current monotonic capture counter (shared by handlers and traps).
    #[cfg(test)]
    pub(super) const fn capture_depth(&self) -> usize {
        self.capture_depth
    }

    /// Whether any handler or trap capture boundary is currently open.
    pub(super) fn has_active_capture(&self) -> bool {
        !self.handlers.is_empty() || !self.traps.is_empty()
    }

    /// Allocate the next monotonic capture depth and push a `HandlerContext`.
    pub(super) fn push_handler(&mut self, error_place: MirPlace, error_ty: MirType, error_block: MirBlockId) -> usize {
        self.capture_depth += 1;
        let depth = self.capture_depth;
        self.handlers.push(HandlerContext {
            error_place,
            error_ty,
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth,
        });
        depth
    }

    /// Pop the innermost `HandlerContext`.
    pub(super) fn pop_handler(&mut self) -> Option<HandlerContext> {
        self.handlers.pop()
    }

    /// Allocate the next monotonic capture depth and construct a `TrapContext` capturing the
    /// current `resource_depth`.
    pub(super) fn next_trap_context(
        &mut self,
        destination: MirPlace,
        join_block: MirBlockId,
        carrier: TrapCarrier,
        resource_depth: usize,
    ) -> TrapContext {
        self.capture_depth += 1;
        TrapContext { destination, join_block, error_paths: false, depth: self.capture_depth, carrier, resource_depth }
    }

    /// Push a `TrapContext`, returning `(base_len, expected_depth)` for `pop_trap_checked`.
    pub(super) fn push_trap(&mut self, trap: TrapContext) -> (usize, usize) {
        let expected_depth = trap.depth;
        let base_len = self.traps.len();
        self.traps.push(trap);
        (base_len, expected_depth)
    }

    /// Pop the trap pushed at `(base_len, expected_depth)`. If a nested scope left the trap stack
    /// unbalanced, truncate back to `base_len` and return `None`.
    pub(super) fn pop_trap_checked(&mut self, base_len: usize, expected_depth: usize) -> Option<TrapContext> {
        if self.traps.len() == base_len + 1
            && self
                .traps
                .last()
                .is_some_and(|top| top.depth == expected_depth)
        {
            self.traps.pop()
        } else {
            self.traps.truncate(base_len);
            None
        }
    }

    /// Select the innermost active `capta` trap if it is deeper than any active `cape` handler,
    /// atomically marking `trap.error_paths = true`.
    pub(super) fn take_innermost_trap(&mut self) -> Option<TrapContext> {
        let handler_depth = self.handlers.last().map_or(0, |handler| handler.depth);
        let trap = self.traps.last_mut()?;
        if trap.depth <= handler_depth {
            return None;
        }
        let snapshot = trap.clone();
        trap.error_paths = true;
        Some(snapshot)
    }

    /// Push a breakable scope capturing the current resource-scope depth.
    pub(super) fn push_breakable(
        &mut self,
        perge_target: Option<MirBlockId>,
        rumpe_target: MirBlockId,
        hir_id: Option<HirId>,
        target_id: Option<radix_hir::ControlTargetId>,
    ) {
        self.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target,
            rumpe_target,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
            hir_id,
            target_id,
        });
    }

    /// Pop the innermost breakable scope.
    pub(super) fn pop_breakable(&mut self) -> Option<BreakableContext> {
        self.breakables.pop()
    }

    /// Push an authored eligibility permission scope snapshotting `(breakables.len(), capture_depth)`.
    pub(super) fn push_eligibility_scope(&mut self) {
        self.eligibility_scopes
            .push(EligibilityScopeContext { breakables_len: self.breakables.len(), capture_depth: self.capture_depth });
    }

    /// Pop the innermost eligibility permission scope.
    pub(super) fn pop_eligibility_scope(&mut self) -> Option<EligibilityScopeContext> {
        self.eligibility_scopes.pop()
    }

    /// Count eligibility scopes exited when leaving down to `breakables_len`.
    pub(super) fn eligibility_exits_to(&self, breakables_len: usize) -> usize {
        self.eligibility_scopes
            .iter()
            .rev()
            .take_while(|scope| scope.breakables_len >= breakables_len)
            .count()
    }

    /// Count eligibility scopes crossed by an error edge targeting a known handler or trap block.
    pub(super) fn eligibility_capture_exits(&self, target: MirBlockId) -> usize {
        let depth = self
            .handlers
            .iter()
            .find(|handler| handler.error_block == target)
            .map(|handler| handler.depth)
            .or_else(|| {
                self.traps
                    .iter()
                    .find(|trap| trap.join_block == target)
                    .map(|trap| trap.depth)
            });
        depth.map_or(0, |depth| {
            self.eligibility_scopes
                .iter()
                .rev()
                .take_while(|scope| scope.capture_depth >= depth)
                .count()
        })
    }

    /// Push a handled device-block scope snapshotting `breakables.len()`.
    pub(super) fn push_device_block(&mut self, omnia: bool) {
        self.device_blocks
            .push(DeviceBlockContext { breakables_len: self.breakables.len(), omnia });
    }

    /// Pop the innermost device-block scope.
    pub(super) fn pop_device_block(&mut self) -> Option<DeviceBlockContext> {
        self.device_blocks.pop()
    }

    /// Count device-block regions exited when leaving down to `breakables_len`.
    pub(super) fn device_exits_to(&self, breakables_len: usize) -> usize {
        self.device_blocks
            .iter()
            .rev()
            .take_while(|block| block.breakables_len >= breakables_len)
            .count()
    }

    /// Whether the innermost open device block is an `omnia` deferred-delivery region.
    pub(super) fn in_omnia_device_block(&self) -> bool {
        self.device_blocks.last().is_some_and(|block| block.omnia)
    }
}

/// Function-local parameter, local, value-id, copy-entry, and CFG-frontier storage.
#[derive(Clone, Default)]
pub(in crate::lower) struct FunctionStorage {
    pub(in crate::lower) params: Vec<MirParam>,
    pub(in crate::lower) locals: Vec<MirLocalDecl>,
    pub(in crate::lower) frontier: CfgFrontier,
    pub(in crate::lower) next_value: u32,
    /// `copy` parameters: `(param local, owned duplicate local, type, span)`. The body binds the
    /// duplicate; entry emits the deep copy.
    pub(in crate::lower) copy_param_entries: Vec<(MirLocalId, MirLocalId, MirType, Span)>,
}

/// Per-callable signature, generic parameter, and shape-relation facts populated before body
/// visitation.
#[derive(Clone)]
pub(in crate::lower) struct CallableSignatureFacts {
    pub(in crate::lower) error_ty: Option<MirType>,
    /// Declared return type in MIR storage form (access wrappers peeled), used to reconcile
    /// transparent return spellings; `None` in detached builder tests.
    pub(in crate::lower) declared_return: Option<MirType>,
    pub(in crate::lower) parent_function_id: MirFunctionId,
    pub(in crate::lower) formal_parameter_offset: u32,
    /// First compiler-added size carrier, indexed in MIR parameter space.
    pub(in crate::lower) hidden_size_start: Option<u32>,
    pub(in crate::lower) function_shape_relations: Vec<ShapeRelation>,
    /// Enclosing callable's `magnitudo` parameters, def → name. A body path to one of these defs
    /// lowers to the symbolic size operand, never a runtime local.
    pub(in crate::lower) size_params: FxHashMap<DefId, Symbol>,
    /// Numeric-constrained generic parameters (`float F`, `signed I`, `unsigned U`, `bits B`) of
    /// the enclosing callable, which are always scalar values.
    pub(in crate::lower) numeric_params: FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Immutable locals that directly preserve a size parameter's extent value.
    pub(in crate::lower) size_parameter_aliases: FxHashMap<DefId, DefId>,
    pub(in crate::lower) size_param_sources: FxHashMap<DefId, IndexId>,
    /// Enclosing callable's contract-bound methods, keyed by `(type parameter, method)`: the
    /// contract method a `T` receiver call targets until monomorphization picks the witness's own
    /// method.
    pub(in crate::lower) bound_methods: FxHashMap<(Symbol, Symbol), DefId>,
}

impl CallableSignatureFacts {
    pub(in crate::lower) fn new(error_ty: Option<MirType>, parent_function_id: MirFunctionId) -> Self {
        Self {
            error_ty,
            declared_return: None,
            parent_function_id,
            formal_parameter_offset: 0,
            hidden_size_start: None,
            function_shape_relations: Vec::new(),
            size_params: FxHashMap::default(),
            numeric_params: FxHashMap::default(),
            size_parameter_aliases: FxHashMap::default(),
            size_param_sources: FxHashMap::default(),
            bound_methods: FxHashMap::default(),
        }
    }
}

/// Device-role, shader-stage, lane-region, and kernel-slice state for one lowered body.
#[derive(Clone)]
pub(in crate::lower) struct DeviceBodyState {
    pub(in crate::lower) role: Option<MirDeviceRole>,
    /// Execution stage, or `None` for an unstaged body; distinct from device role.
    pub(in crate::lower) shader_stage: Option<MirKernelShaderStage>,
    /// The checker admitted kernel slice aliases only for source bodies with this entry context.
    pub(in crate::lower) kernel_slice_aliases_admitted: bool,
    /// AIR's shape-derived coordinate carrier takes precedence over the portable kernel carrier, as
    /// it does during semantic checking.
    pub(in crate::lower) air_coordinates: bool,
    /// Kernel-local tensor range slices, keyed by binding. A slice is an alias:
    /// it has no local storage, and an access composes into its base's address.
    pub(in crate::lower) slice_views: FxHashMap<DefId, place::DeviceSliceView>,
    /// Scalarized coordinates of point binders in a virtual space lane.
    pub(in crate::lower) lane_point_fields: FxHashMap<(DefId, Symbol), MirLocalId>,
    /// Scalarized nested coordinates of point binders in a virtual space lane,
    /// keyed by `(binding, path)` (e.g. `(p, [sender, team])`).
    pub(in crate::lower) lane_point_nested_fields: FxHashMap<(DefId, Vec<Symbol>), MirLocalId>,
    /// The pre-scanned top-level `thread lane` region of a device kernel body. Owns
    /// `returned_grid_reduction` so a grid-reduction flag cannot exist without a lane region.
    pub(in crate::lower) lane: Option<lane_form::LaneRegion>,
    /// Size parameters known positive while lowering a lane body over a domain
    /// carrying that extent.
    pub(in crate::lower) lane_positive_size_params: FxHashSet<DefId>,
}

impl DeviceBodyState {
    pub(in crate::lower) fn new(role: Option<MirDeviceRole>, shader_stage: Option<MirKernelShaderStage>) -> Self {
        Self {
            role,
            shader_stage,
            kernel_slice_aliases_admitted: false,
            air_coordinates: false,
            slice_views: FxHashMap::default(),
            lane_point_fields: FxHashMap::default(),
            lane_point_nested_fields: FxHashMap::default(),
            lane: None,
            lane_positive_size_params: FxHashSet::default(),
        }
    }
}

/// Closure environment, capture, and shared-cell tracking for one function body.
#[derive(Clone, Default)]
pub(in crate::lower) struct ClosureLoweringState {
    pub(in crate::lower) environments: Vec<MirClosureEnvironment>,
    pub(in crate::lower) temp_callees: FxHashMap<MirTempId, MirClosureCallee>,
    pub(in crate::lower) local_callees: FxHashMap<MirLocalId, MirClosureCallee>,
    pub(in crate::lower) captured_bindings: FxHashMap<DefId, MirPlace>,
    pub(in crate::lower) captured_binding_metadata: FxHashMap<DefId, (Symbol, MirType)>,
    /// `var` locals of this body that closures capture and that are rebound somewhere: their
    /// storage is a shared cell because unmarked closures share the enclosing scope.
    pub(in crate::lower) shared_bindings: FxHashSet<DefId>,
    /// In-scope shared bindings → the place holding the cell itself (the declaring local, or a
    /// closure-environment capture slot). Paths read and write the content through
    /// `captured_bindings` (`cell.SharedCell`); nested closures capture the cell from here.
    pub(in crate::lower) shared_cells: FxHashMap<DefId, MirPlace>,
}

/// Synthesized companion functions, deduplicated check helpers, and device metadata produced
/// while lowering one body.
#[derive(Clone, Default)]
pub(in crate::lower) struct SyntheticBodyOutput {
    pub(in crate::lower) functions: Vec<MirFunction>,
    /// Synthesized check helpers keyed by signature: byte-identical helpers are emitted once per
    /// lowering instead of once per call site.
    pub(in crate::lower) helpers: FxHashMap<SyntheticHelperKey, MirFunctionId>,
    pub(in crate::lower) device_metadata: MirDeviceFunctionMetadataMap,
}

/// Per-body auxiliary memos, cycle guards, asserted receivers, and flow-narrowed bound facts.
#[derive(Clone, Default)]
pub(in crate::lower) struct LoweringAuxState {
    /// Per-body memo for owned-resource classification; reused across locals and temporaries.
    pub(in crate::lower) resource_type_cache: FxHashMap<TypeId, bool>,
    /// Reusable DFS stack set paired with the resource-type memo.
    pub(in crate::lower) resource_type_visiting: FxHashSet<TypeId>,
    pub(in crate::lower) materializing_consts: FxHashSet<DefId>,
    /// Class constants whose initializers are being lowered inline, innermost last. A constant
    /// that reaches itself through its own initializer is refused instead of recursing forever.
    pub(in crate::lower) static_field_stack: Vec<(DefId, Symbol)>,
    /// `object!` method receivers lowered inside the call being lowered: `(storage place, asserted
    /// payload temp, storage type)`. A receiver write lands on the payload temp, so a mutating call
    /// stores the payload back into the storage afterwards (`lower_method_call`).
    pub(in crate::lower) asserted_receivers: Vec<(MirPlace, MirPlace, MirType)>,
    /// Least values that enclosing `si` conditions prove for immutable bindings
    /// while their then-blocks lower; range lowering reads them as bound facts.
    pub(in crate::lower) guard_floors: Vec<(DefId, i128)>,
    /// Greatest values that enclosing shaped-loop coordinate bounds prove for
    /// coordinate bindings while their bodies lower; range lowering reads them
    /// as bound facts.
    pub(in crate::lower) guard_ceilings: Vec<(DefId, i128)>,
    /// Candidate proven finite `i128` intervals collected while lowering this body.
    pub(in crate::lower) proven_int_ranges: super::proven_int_ranges::ProvenIntRangeCandidates,
}

#[cfg(test)]
#[path = "state_proof_test.rs"]
mod proof_tests;
