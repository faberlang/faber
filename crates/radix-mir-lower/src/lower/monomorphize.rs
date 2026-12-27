//! Specialization of generic callables within one lowered MIR module.
//!
//! The parent `lower` module builds MIR from analyzed HIR, then calls
//! `MirLowerer::monomorphize` before shape finalization, layout construction, and
//! validation. This module owns call-witness inference, instance reuse, call
//! rewrites, contract dispatch, and deferred tensor edge-policy selection. The
//! shared type/shape substitution algorithms live in `radix_mir::generic`;
//! cross-module instantiation lives in the sibling `package_instantiate` module.
//!
//! Input functions, HIR declarations, resolver/interner identities, retained
//! struct-field types, shape obligations, and tensor edge-policy providers must
//! come from the same analysis/lowering context. Type and index handles address
//! the lowering-owned arena; its analyzed prefix keeps the input identities.
//! Function IDs are program-local; locals/temporaries belong to their function,
//! and value uses are block-local. The discovery pass borrows the type arena
//! read-only, clones templates under fresh function IDs, and records keys with
//! separate declaration-ordered type and shape arguments. Runtime size keys use
//! formal carrier identities, not the values or local origins at individual
//! calls; the calls keep their own runtime shape checks. New instances enter a
//! worklist so nested generic calls are discovered without rescanning the entire
//! program. Param-bearing callers are not seeds; templates still reached by
//! definition calls are retained.
//!
//! The returned side tables preserve original templates, parameter order, and
//! deferred `limes` selectors for later package specialization. Discovery alone
//! is not a validation proof: `finalize_monomorphized_shapes` subsequently writes
//! deferred substitutions into the lowering-owned type arena, rejects surviving
//! shape-size constants, and expands deferred vector operations. The parent
//! builds layouts and the `ValidatedMir` boundary after these steps succeed.
//!
//! Failures accumulate as `MirError` values, not emitted diagnostics. Errors
//! stop the next worklist iteration; individual instance admissions are staged
//! and committed atomically so a failed specialization never consumes function
//! IDs, publishes partial registry rows, or appends orphaned synthetic helpers.
//! Earlier completed worklist iterations are kept for the parent to discard.
//! This is not an input-sanitizing boundary: arena access assumes valid handles
//! and substitution assumes acyclic structural graphs. Shape-size folding can
//! panic on an overflowing dimension product when overflow checks are enabled.
//! These passes mutate only in-memory lowering data and do not read files,
//! launch tools, or execute the program. The orchestration and
//! layout/validation handoff are in `lower.rs`; consumers must use its
//! validated result, not a discovery snapshot.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::projection_carrier::bind_assoc_size_projections;
use super::*;
use radix_mir::generic::{
    ExistingTypeIndex, MirPolicyBindings, MirShapeBindings, bind_generic_type_witness_with_policies, canonical_index,
    function_contains_shape_size, instantiate_existing_generic_type_with_index, instantiate_generic_type_with_policies,
    substitute_shape_size_constants, substitute_tensor_from_flat_shape_size_constants,
};
use radix_mir::ty::index_projection_result_ty;
use radix_mir::{
    MirFunctionIndex, MirGenericBindings, MirMonomorphization, MirMonomorphizationKey, MirPlaceBase, MirProgram,
    type_contains_param,
};
use radix_semantic::IndexId;

/// Bound worklist growth from distinct generic keys, including recursive calls
/// that request ever-changing arguments. Synthetic helper clones are not counted.
/// Shared with package admission in `package_instantiate`, which counts the same
/// published-key population (`instance_index`) instead of its helper-bearing
/// `created` vector, so both specialization paths admit the same breadth.
pub(super) const MAX_MONOMORPHIZATIONS: usize = 1024;

/// Deferred callee patch; vector positions remain valid while discovery only
/// appends functions. Template removal must wait until all patches are applied.
#[derive(Debug, Clone)]
struct Rewrite {
    /// Caller ID, resolved through the function index rather than as a vector index.
    function: MirFunctionId,
    /// Position in the caller's block vector, not a `MirBlockId`.
    block_index: usize,
    /// Statement/terminator position captured before any caller is patched.
    location: CallLocation,
    /// Reused or newly minted concrete callee.
    target: MirFunctionId,
    /// Runtime size values appended after the authored arguments.
    shape_carriers: Vec<CarrierOperand>,
    span: Span,
}

#[derive(Debug, Clone)]
enum CarrierOperand {
    Direct(MirOperand),
    Axis { tensor: MirOperand, axis: u32 },
}

/// Outcome of searching a generic parent instance for an existing formal
/// carrying a runtime projection witness.
enum ForwardedCarrier {
    NotForwarded,
    Found(CarrierOperand),
    Failed,
}

/// Positional address of a call within a block; this does not identify a CFG edge.
#[derive(Debug, Clone)]
enum CallLocation {
    /// Zero-based statement position, also used for a cursor-stream intrinsic.
    Statement(usize),
    /// The block's failable `TryCall` terminator.
    Terminator,
}

/// Owned destination places for a generic call site. Encoding normal versus
/// failable calls in one enum makes a statement call with an `error_place` or a
/// `TryCall` without an `error_place` unrepresentable.
enum CallResultPlaces {
    Normal {
        destination: Option<MirPlace>,
    },
    Failable {
        destination: Option<MirPlace>,
        error_place: MirPlace,
    },
}

impl CallResultPlaces {
    fn as_witness(&self) -> CallResultWitness<'_> {
        match self {
            Self::Normal { destination } => CallResultWitness::Normal { destination: destination.as_ref() },
            Self::Failable { destination, error_place } => {
                CallResultWitness::Failable { destination: destination.as_ref(), error_place }
            }
        }
    }
}

/// Borrowed destination places for call-witness inference.
#[derive(Clone, Copy)]
enum CallResultWitness<'a> {
    Normal {
        destination: Option<&'a MirPlace>,
    },
    Failable {
        destination: Option<&'a MirPlace>,
        error_place: &'a MirPlace,
    },
}

impl<'a> CallResultWitness<'a> {
    fn destination(self) -> Option<&'a MirPlace> {
        match self {
            Self::Normal { destination } | Self::Failable { destination, .. } => destination,
        }
    }

    fn error_place(self) -> Option<&'a MirPlace> {
        match self {
            Self::Normal { .. } => None,
            Self::Failable { error_place, .. } => Some(error_place),
        }
    }
}

/// Snapshot of one call site that targets a generic definition. The scan
/// phase holds the borrow into `lowerer.functions` while building these; the
/// instantiate phase replays the owned records with `&mut self`.
struct CallSite {
    /// Owner resolved by function ID after discovery has released its borrow.
    function: MirFunctionId,
    /// Vector position, independent of the block's CFG identity.
    block_index: usize,
    /// Address valid while rewriting does not insert or remove statements.
    location: CallLocation,
    /// Normal and optional alternate-exit result witnesses for this call.
    results: CallResultPlaces,
    /// Definition identity and explicit arguments, before instance selection.
    callee: MirCallee,
    /// Runtime operands in parameter order; inference does not evaluate them.
    args: Vec<MirOperand>,
    /// Original call span used for inference and instantiation errors.
    span: Span,
    /// Types visible at this traversal position, not a borrow of the caller.
    scope: FunctionTypeScope,
    /// Immediately preceding check with a matching argument prefix, if any.
    shape_check: Option<MirShapeCheck>,
}

/// Declaration types plus assignment-result types available to witness inference.
/// `collect_call_sites` accumulates `values` across blocks in traversal order;
/// this table is not itself a validator or a control-flow dominance analysis.
#[derive(Clone)]
struct FunctionTypeScope {
    /// Includes parameter slots through the function's local declarations.
    locals: FxHashMap<MirLocalId, MirType>,
    /// Declared temporary types, independent of whether a slot has been written.
    temps: FxHashMap<MirTempId, MirType>,
    /// Assignment result types seen so far, not inferred constant values.
    values: FxHashMap<MirValueId, MirType>,
}

/// Borrowed inference inputs for one call. `None` on a destination means that
/// exit supplies no type witness; `caller_source == None` denotes a synthetic
/// caller. Shape evidence is optional and only authorizes the checked conflicts.
struct CallWitness<'a> {
    caller: MirFunctionId,
    /// Source caller for the fallback explicit-size name lookup, if available.
    caller_source: Option<DefId>,
    /// Argument types are recovered through `scope`, not from the callee alone.
    args: &'a [MirOperand],
    /// Normal and optional alternate-exit places; absence contributes no witness.
    results: CallResultWitness<'a>,
    /// Call location retained when an error originates in the cloned signature.
    span: Span,
    /// Snapshot taken at this call, before any instance creation mutates MIR.
    scope: &'a FunctionTypeScope,
    /// Adjacent argument-prefix-matched check, not arbitrary checks in the body.
    shape_check: Option<&'a MirShapeCheck>,
}

/// Scheduling queue state for [`SpecializationWorklist`]. Encoding halt as its
/// own variant makes a halted machine with pending work unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq)]
enum WorklistQueue {
    Active(Vec<MirFunctionId>),
    Halted,
}

/// Transactional ID reservation for one candidate generic specialization.
///
/// Dropping a `StagedAllocation` without committing leaves the owning
/// [`SpecializationWorklist`] completely untouched — no function IDs are
/// consumed, no registry rows are published, and no worklist entries are queued.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StagedAllocation<K> {
    key: K,
    primary_id: MirFunctionId,
    base_next_id: Option<MirFunctionId>,
    cursor_next_id: Option<MirFunctionId>,
    aux_count: u32,
}

impl<K> StagedAllocation<K> {
    /// Primary `MirFunctionId` reserved for the candidate generic instance.
    fn primary_id(&self) -> MirFunctionId {
        self.primary_id
    }

    /// Reserve one auxiliary function ID (for a synthetic helper or prelaunch
    /// clone) purely inside this staged reservation. Returns `None` if the
    /// `u32` function-ID space is exhausted.
    fn reserve_aux_id(&mut self) -> Option<MirFunctionId> {
        let allocated = self.cursor_next_id?;
        if self.aux_count == u32::MAX {
            return None;
        }
        let following = allocated.0.checked_add(1).map(MirFunctionId);
        self.cursor_next_id = following;
        self.aux_count += 1;
        Some(allocated)
    }

    #[cfg(test)]
    fn aux_count(&self) -> u32 {
        self.aux_count
    }
}

/// Result of querying [`SpecializationWorklist::begin_admission`] without
/// mutating machine state.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AdmissionPlan<K> {
    /// Exact key already exists (seeded or newly published); reuse is free.
    Reuse(MirFunctionId),
    /// Newly published instance count has reached `limit`.
    BudgetExceeded { limit: usize },
    /// The `u32` function-ID space has no remaining ID for a fresh instance.
    IdSpaceExhausted,
    /// Candidate reservation ready for fallible staging and atomic commit.
    Stage(StagedAllocation<K>),
}

/// Reason [`SpecializationWorklist::commit_admission`] rejected a reservation.
/// Rejections never mutate machine state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommitError {
    Halted,
    DuplicateKey,
    BudgetExceeded,
    StaleAllocation,
    InvalidReservation,
}

/// Pure, deterministic worklist, budget, and function-ID allocator for generic
/// specialization.
///
/// Invariants:
/// - `instance_index.len() == seeded_count + published.len()`
/// - `published.len() <= budget_limit` (seeded keys and auxiliary IDs never
///   count toward `budget_limit`)
/// - Failed or aborted stagings never advance `next_id`, publish keys, or
///   enqueue worklist items.
#[derive(Debug, Clone)]
struct SpecializationWorklist<K> {
    budget_limit: usize,
    seeded_count: usize,
    published: Vec<(K, MirFunctionId)>,
    instance_index: FxHashMap<K, MirFunctionId>,
    queue: WorklistQueue,
    next_id: Option<MirFunctionId>,
}

impl<K: Clone + Eq + std::hash::Hash> SpecializationWorklist<K> {
    fn new(budget_limit: usize, next_id: Option<MirFunctionId>) -> Self {
        Self {
            budget_limit,
            seeded_count: 0,
            published: Vec::new(),
            instance_index: FxHashMap::default(),
            queue: WorklistQueue::Active(Vec::new()),
            next_id,
        }
    }

    /// Record a pre-existing seeded specialization outside the new-instance
    /// budget. Returns `true` if inserted, `false` if the key already existed.
    #[cfg(test)]
    fn seed_existing(&mut self, key: K, id: MirFunctionId) -> bool {
        if self.instance_index.contains_key(&key) {
            return false;
        }
        self.instance_index.insert(key, id);
        self.seeded_count += 1;
        true
    }

    /// Enqueue a non-template caller to seed discovery when active.
    fn seed_caller(&mut self, function: MirFunctionId) {
        if let WorklistQueue::Active(queue) = &mut self.queue {
            queue.push(function);
        }
    }

    /// Pop the next function to scan, or `None` when empty or halted.
    fn pop_work(&mut self) -> Option<MirFunctionId> {
        match &mut self.queue {
            WorklistQueue::Active(queue) => queue.pop(),
            WorklistQueue::Halted => None,
        }
    }

    /// Transition to `Halted`, discarding any pending work items.
    fn halt(&mut self) {
        self.queue = WorklistQueue::Halted;
    }

    /// Inspect admission eligibility and mint a pure reservation without
    /// mutating the worklist, registry, or ID cursor.
    fn begin_admission(&self, key: &K) -> AdmissionPlan<K> {
        if let Some(&existing) = self.instance_index.get(key) {
            return AdmissionPlan::Reuse(existing);
        }
        if self.published.len() >= self.budget_limit {
            return AdmissionPlan::BudgetExceeded { limit: self.budget_limit };
        }
        let Some(primary_id) = self.next_id else {
            return AdmissionPlan::IdSpaceExhausted;
        };
        AdmissionPlan::Stage(StagedAllocation {
            key: key.clone(),
            primary_id,
            base_next_id: self.next_id,
            cursor_next_id: primary_id.0.checked_add(1).map(MirFunctionId),
            aux_count: 0,
        })
    }

    /// Atomically commit a staged reservation after validating all
    /// preconditions. Any error leaves the machine unchanged.
    fn commit_admission(&mut self, staged: StagedAllocation<K>) -> Result<MirFunctionId, CommitError> {
        if matches!(self.queue, WorklistQueue::Halted) {
            return Err(CommitError::Halted);
        }
        if self.instance_index.contains_key(&staged.key) {
            return Err(CommitError::DuplicateKey);
        }
        if self.published.len() >= self.budget_limit {
            return Err(CommitError::BudgetExceeded);
        }
        if self.instance_index.len() != self.seeded_count + self.published.len() {
            return Err(CommitError::InvalidReservation);
        }
        if self.next_id != staged.base_next_id {
            return Err(CommitError::StaleAllocation);
        }
        let expected_cursor = staged
            .primary_id
            .0
            .checked_add(1)
            .and_then(|after_primary| after_primary.checked_add(staged.aux_count))
            .map(MirFunctionId);
        if staged.base_next_id != Some(staged.primary_id) || staged.cursor_next_id != expected_cursor {
            return Err(CommitError::InvalidReservation);
        }

        // All preconditions verified: commit atomically with no early exits.
        self.next_id = staged.cursor_next_id;
        self.instance_index
            .insert(staged.key.clone(), staged.primary_id);
        self.published.push((staged.key, staged.primary_id));
        if let WorklistQueue::Active(queue) = &mut self.queue {
            queue.push(staged.primary_id);
        }
        Ok(staged.primary_id)
    }

    fn published(&self) -> &[(K, MirFunctionId)] {
        &self.published
    }

    fn into_published(self) -> Vec<(K, MirFunctionId)> {
        self.published
    }

    #[cfg(test)]
    fn is_halted(&self) -> bool {
        matches!(self.queue, WorklistQueue::Halted)
    }

    #[cfg(test)]
    fn next_id(&self) -> Option<MirFunctionId> {
        self.next_id
    }

    #[cfg(test)]
    fn seeded_count(&self) -> usize {
        self.seeded_count
    }

    #[cfg(test)]
    fn instance_index_len(&self) -> usize {
        self.instance_index.len()
    }

    #[cfg(test)]
    fn instance_for(&self, key: &K) -> Option<MirFunctionId> {
        self.instance_index.get(key).copied()
    }

    #[cfg(test)]
    fn pending_work(&self) -> &[MirFunctionId] {
        match &self.queue {
            WorklistQueue::Active(queue) => queue,
            WorklistQueue::Halted => &[],
        }
    }
}

/// Recover call-boundary shape evidence only from the adjacent statement.
/// The check may carry extra operands, but its prefix must equal the call's
/// operands so its argument ordinals describe this call rather than another one.
/// Missing adjacency, a different intrinsic, or a mismatched prefix yields `None`.
fn shape_check_before_call(
    function: &MirFunction,
    block_index: usize,
    location: &CallLocation,
    arguments: &[MirOperand],
) -> Option<MirShapeCheck> {
    let block = function.blocks.get(block_index)?;
    let previous = match location {
        CallLocation::Statement(index) => index.checked_sub(1),
        CallLocation::Terminator => block.statements.len().checked_sub(1),
    }?;
    let MirStatementKind::RuntimeCall { call, .. } = &block.statements.get(previous)?.kind else {
        return None;
    };
    if call.args.get(..arguments.len())? != arguments {
        return None;
    }
    let MirIntrinsic::TensorShapeCheck(check) = &call.intrinsic else {
        return None;
    };
    Some(check.clone())
}

/// A repeated runtime size witness that may be retried when a call-boundary
/// shape check proves the two origins equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuntimeShapeConflict {
    parameter: Symbol,
    axis: u32,
    /// The size occurs as a generic argument on an applied nominal value rather
    /// than as an axis of the tensor directly passed to the call.
    applied_size: bool,
}

/// Collect repeated generic size parameters whose runtime origins differ.
/// Traverses list elements, applied nominal arguments and the payload of a nullable
/// (`T ∪ none`) formal as well as tensors; unrelated type mismatches remain the ordinary
/// witness check's concern.
fn collect_runtime_shape_conflicts(
    types: &TypeTable,
    expected: TypeId,
    actual: TypeId,
    bindings: &MirShapeBindings,
    conflicts: &mut Vec<RuntimeShapeConflict>,
) {
    let mut collector = RuntimeShapeConflictCollector { types, bindings, conflicts };
    if !collector.visit_type(expected, actual) {
        // An unrepresentable axis cannot authorize a shape-check retry.
        collector.conflicts.clear();
    }
}

struct RuntimeShapeConflictCollector<'a> {
    types: &'a TypeTable,
    bindings: &'a MirShapeBindings,
    conflicts: &'a mut Vec<RuntimeShapeConflict>,
}

impl RuntimeShapeConflictCollector<'_> {
    fn payload(&self, mut ty: TypeId) -> TypeId {
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        ty
    }

    fn record_param_conflict(&mut self, parameter: Symbol, actual: IndexId, axis: usize, applied_size: bool) -> bool {
        let Some(bound) = self.bindings.get(&parameter).copied() else {
            return true;
        };
        if self.types.index_equals(bound, actual)
            || !super::index_contains_runtime_extent(self.types, bound, &mut FxHashSet::default())
            || !super::index_contains_runtime_extent(self.types, actual, &mut FxHashSet::default())
        {
            return true;
        }
        let Ok(axis) = u32::try_from(axis) else {
            return false;
        };
        self.conflicts
            .push(RuntimeShapeConflict { parameter, axis, applied_size });
        true
    }

    fn visit_index(&mut self, expected: IndexId, actual: IndexId, axis: usize, applied_size: bool) -> bool {
        match self.types.get_index(expected) {
            IndexExpr::Param(parameter) => self.record_param_conflict(*parameter, actual, axis, applied_size),
            IndexExpr::Tuple(expected_dims) => {
                let IndexExpr::Tuple(actual_dims) = self.types.get_index(actual) else {
                    return true;
                };
                if expected_dims.len() != actual_dims.len() {
                    return true;
                }
                expected_dims
                    .iter()
                    .zip(actual_dims)
                    .enumerate()
                    .all(|(dim_axis, (exp, act))| self.visit_index(*exp, *act, dim_axis, applied_size))
            }
            IndexExpr::Literal(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Scale { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => true,
        }
    }

    fn visit_applied_arg(&mut self, expected: &radix_types::AppliedArg, actual: &radix_types::AppliedArg) -> bool {
        match expected {
            radix_types::AppliedArg::Type(expected_ty) => match actual {
                radix_types::AppliedArg::Type(actual_ty) => self.visit_type(*expected_ty, *actual_ty),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => true,
            },
            radix_types::AppliedArg::Size(expected_size) => match actual {
                radix_types::AppliedArg::Size(actual_size) => self.visit_index(*expected_size, *actual_size, 0, true),
                radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Policy(_) => true,
            },
            radix_types::AppliedArg::Policy(_) => true,
        }
    }

    fn visit_type(&mut self, expected: TypeId, actual: TypeId) -> bool {
        let (expected, actual) = (self.payload(expected), self.payload(actual));
        // Mirror the witness binder's nullable normalization: a `T ∪ none` formal carries
        // its size witness on the payload, whether the actual is a bare payload or nullable.
        if let Some(expected_inner) = self.types.nullable_inner(expected) {
            if let Some(actual_inner) = self.types.nullable_inner(actual) {
                return self.visit_type(expected_inner, actual_inner);
            }
            if !matches!(self.types.get(actual), Type::Primitive(Primitive::None)) {
                return self.visit_type(expected_inner, actual);
            }
        }
        match (self.types.get(expected), self.types.get(actual)) {
            (Type::Tensor(_, expected_shape), Type::Tensor(_, actual_shape)) => {
                self.visit_index(*expected_shape, *actual_shape, 0, false)
            }
            (Type::Array(expected), Type::Array(actual)) => self.visit_type(*expected, *actual),
            (Type::Applied(expected_base, expected_args), Type::Applied(actual_base, actual_args))
                if self.types.equals(*expected_base, *actual_base) && expected_args.len() == actual_args.len() =>
            {
                expected_args
                    .iter()
                    .zip(actual_args)
                    .all(|(expected, actual)| self.visit_applied_arg(expected, actual))
            }
            (Type::Tuple(expected), Type::Tuple(actual)) if expected.len() == actual.len() => expected
                .iter()
                .zip(actual)
                .all(|(expected, actual)| self.visit_type(*expected, *actual)),
            _ => true,
        }
    }
}

/// Whether an index names a function's formal carrier axis, rather than a
/// particular caller's scalar binding or expression result. An affine term over
/// a formal axis (`N` witnessed as `axis + 1` by an `[N - 1]` formal) is still a
/// stable formal carrier: exact natural arithmetic recovers the size from the
/// instance's own parameter at run time, and every caller specializes to the
/// same term.
fn formal_runtime_witness(types: &TypeTable, witness: IndexId) -> bool {
    match types.get_index(witness) {
        IndexExpr::Runtime(extent) => match extent {
            RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterElementAxis { .. }
            | RuntimeExtentId::FunctionParameterFieldAxis { .. } => true,
            RuntimeExtentId::ScalarBinding(_)
            | RuntimeExtentId::ScalarParameter { .. }
            | RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. }
            | RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentElementAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. }
            | RuntimeExtentId::TensorBindingElementAxis { .. } => false,
        },
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => formal_runtime_witness(types, *base),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

/// Whether a formal size witness names a field axis of one of the callee's own
/// parameters: the size travels inside an aggregate argument (a size-generic
/// class field's tensor axis) instead of along a direct tensor axis of the
/// parameter.
///
/// WHY: MIR validation bridges a caller's runtime argument to a formal *direct*
/// axis through the formal-axis wildcard, but an aggregate-carried size has no
/// such bridge. A call whose size is witnessed this way must therefore key its
/// instance by the caller's own size index, so the instance parameter carries
/// exactly the applied size the argument carries.
pub(super) fn formal_witness_is_field_axis(types: &TypeTable, witness: IndexId) -> bool {
    matches!(
        types.get_index(witness),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis { .. })
    )
}

/// Convert a formal size witness to the shape expression used at a call boundary.
fn formal_shape_expr(types: &TypeTable, witness: IndexId) -> Option<MirShapeExpr> {
    match types.get_index(witness) {
        IndexExpr::Runtime(extent) => match extent {
            RuntimeExtentId::FunctionParameterAxis { parameter, axis }
            | RuntimeExtentId::FunctionParameterElementAxis { parameter, axis } => {
                Some(MirShapeExpr::TensorAxis { argument: *parameter, axis: *axis })
            }
            RuntimeExtentId::FunctionParameterFieldAxis { parameter, fields, axis } => {
                Some(MirShapeExpr::TensorFieldAxis { argument: *parameter, fields: fields.clone(), axis: *axis })
            }
            RuntimeExtentId::ScalarBinding(_)
            | RuntimeExtentId::ScalarParameter { .. }
            | RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. }
            | RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentElementAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. }
            | RuntimeExtentId::TensorBindingElementAxis { .. } => None,
        },
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Rebind a formal carrier shape expression onto `current_argument` for an
/// applied class-size conflict.
fn applied_conflict_shape_expr(first: &MirShapeExpr, current_argument: u32) -> Option<MirShapeExpr> {
    match first {
        MirShapeExpr::TensorFieldAxis { fields, axis, .. } => {
            Some(MirShapeExpr::TensorFieldAxis { argument: current_argument, fields: fields.clone(), axis: *axis })
        }
        MirShapeExpr::TensorAxis { axis, .. } => {
            Some(MirShapeExpr::TensorAxis { argument: current_argument, axis: *axis })
        }
        MirShapeExpr::Literal(_)
        | MirShapeExpr::Product(_)
        | MirShapeExpr::ScalarArgument { .. }
        | MirShapeExpr::Affine { .. }
        | MirShapeExpr::Divide { .. } => None,
    }
}

/// Check whether `check` proves one conflicting runtime size equal to its
/// parameter's formal carrier.
fn shape_check_authorizes_conflict(
    types: &TypeTable,
    check: &MirShapeCheck,
    params: &[OrderedParam],
    conflict: &RuntimeShapeConflict,
    current_argument: u32,
) -> bool {
    let Some((ordinal, param)) = params
        .iter()
        .enumerate()
        .find(|(_, param)| param.name == conflict.parameter && param.kind == ParamKind::Magnitudo)
    else {
        return false;
    };
    let Some(witness) = param
        .runtime_witness
        .filter(|&w| formal_runtime_witness(types, w))
    else {
        return false;
    };
    let Ok(ordinal) = u32::try_from(ordinal) else {
        return false;
    };
    let Some(binding) = check
        .size_bindings
        .iter()
        .find(|binding| binding.parameter == ordinal)
    else {
        return false;
    };
    let Some(first) = formal_shape_expr(types, witness) else {
        return false;
    };
    if !check.proves_equal(&binding.witness, &first) {
        return false;
    }
    let current = if conflict.applied_size {
        let Some(rebound) = applied_conflict_shape_expr(&first, current_argument) else {
            return false;
        };
        rebound
    } else {
        MirShapeExpr::TensorAxis { argument: current_argument, axis: conflict.axis }
    };
    check.proves_equal(&first, &current)
}

/// Require the preceding check to prove every conflicting runtime axis equal
/// to the size parameter's formal carrier. Field-backed class axes use the
/// same field path on the current argument; ordinary tensor axes use the
/// conflicting axis recorded during the structural walk.
fn shape_check_authorizes_runtime_conflicts(
    types: &TypeTable,
    check: Option<&MirShapeCheck>,
    params: &[OrderedParam],
    conflicts: &[RuntimeShapeConflict],
    current_argument: u32,
) -> bool {
    let Some(check) = check else {
        return false;
    };
    !conflicts.is_empty()
        && conflicts
            .iter()
            .all(|conflict| shape_check_authorizes_conflict(types, check, params, conflict, current_argument))
}

/// Side tables accompanying the functions mutated by `MirLowerer::monomorphize`.
/// These retain the input arena identities and are meaningful only with that
/// lowering context. The caller must inspect the lowerer's errors before use.
pub(super) struct MonomorphizeOutput {
    /// Instances in discovery order, not source order; empty when no generic key
    /// was instantiated. Each key maps a source definition and its arguments to
    /// a minted function ID. Synthetic helper clones have no separate key row.
    pub monomorphizations: Vec<MirMonomorphization>,
    /// Original, unsubstituted template clones for package instantiation, including
    /// unused templates. Hash-map extraction does not promise declaration order.
    pub templates: Vec<MirFunction>,
    /// Nonempty parameter lists keyed by source definition. Entries have no stable
    /// outer order; each inner list preserves declaration order and optional formal
    /// runtime witnesses. This includes declarations without a local MIR template.
    pub generic_params: Vec<(DefId, Vec<super::MirGenericParam>)>,
    /// Deferred tensor edge-policy selectors described relative to original
    /// templates. Empty when there are no such selectors; errors can omit entries.
    pub tensor_limes_templates: Vec<super::MirTensorLimesTemplate>,
    /// Deferred list sort direction sites described relative to original templates.
    pub sort_direction_templates: Vec<super::MirSortDirectionTemplate>,
    /// Deferred tensor rope/softmax policy sites described relative to original templates.
    pub tensor_policy_templates: Vec<super::MirTensorPolicyTemplate>,
    /// Deferred tensor rope/softmax policy sites described relative to source-less helpers.
    pub tensor_policy_helper_templates: Vec<super::MirTensorPolicyHelperTemplate>,
    /// Committed source-less helper clones as `(source helper, fresh clone)`. A clone reproduces
    /// its source body's function-local value identities but has no monomorphization key row, so
    /// carrier seeds recorded for the source must follow it explicitly.
    pub helper_seed_clones: Vec<(MirFunctionId, MirFunctionId)>,
}

impl MirLowerer<'_> {
    /// Discover local generic instances and patch their callers in place.
    ///
    /// Requires completed item lowering with retained struct-field metadata and
    /// coherent analyzed side tables. Consumes that retained field table, appends
    /// instances/helpers, copies instance device-role metadata, and prunes
    /// unreferenced templates. Returned templates remain unsubstituted.
    ///
    /// # Errors
    ///
    /// Failures append to `self.errors`; the returned carrier may be partial and
    /// must not be used as successful lowering output when errors are present.
    /// Shape interning and MIR validation are subsequent parent-owned steps.
    /// This is a one-shot transition: the consumed field table is not restored.
    ///
    /// # Panics
    ///
    /// Arena handles and structural graphs must satisfy the module's entry
    /// assumptions. Function ID increments are checked and report exhaustion as
    /// a validation error rather than overflowing.
    pub(super) fn monomorphize(&mut self) -> MonomorphizeOutput {
        let mut state = MonomorphizationState::new(self);
        state.run();
        let helper_seed_clones = std::mem::take(&mut state.helper_seed_clones);
        let generic_params = state.templates.export_generic_params();
        let tensor_limes_templates = state.tensor_limes_templates();
        let sort_direction_templates = state.sort_direction_templates();
        let tensor_policy_templates = state.tensor_policy_templates();
        let tensor_policy_helper_templates = state.tensor_policy_helper_templates();
        let monomorphizations = state
            .worklist
            .into_published()
            .into_iter()
            .map(|(key, function)| MirMonomorphization { key, function })
            .collect();
        MonomorphizeOutput {
            monomorphizations,
            templates: state.templates.into_templates(),
            generic_params,
            tensor_limes_templates,
            sort_direction_templates,
            tensor_policy_templates,
            tensor_policy_helper_templates,
            helper_seed_clones,
        }
    }
}

/// Immutable generic templates and declaration-ordered parameter metadata built
/// once before discovery starts.
struct TemplateTables {
    /// Immutable originals keyed by source definition, not by instance ID.
    templates: FxHashMap<DefId, MirFunction>,
    /// Prelaunch check templates keyed by their synthetic template function ID.
    prelaunch_templates: FxHashMap<MirFunctionId, MirFunction>,
    /// Full declaration order, including both type and size parameters.
    generic_param_order: FxHashMap<DefId, Vec<OrderedParam>>,
}

impl TemplateTables {
    fn build(lowerer: &MirLowerer<'_>) -> Self {
        let mut generic_param_order = generic_param_order(lowerer.unit.hir);
        apply_function_size_bindings(lowerer, &mut generic_param_order);
        apply_hidden_scalar_param_witnesses(lowerer, &mut generic_param_order);
        let templates: FxHashMap<DefId, MirFunction> = lowerer
            .functions
            .iter()
            .filter_map(|function| {
                let source = function.source?;
                generic_param_order
                    .contains_key(&source)
                    .then_some((source, function.clone()))
            })
            .collect();
        let prelaunch_templates: FxHashMap<MirFunctionId, MirFunction> = templates
            .values()
            .filter_map(|template| {
                lowerer
                    .device_function_metadata
                    .get(&template.id)
                    .and_then(|row| row.prelaunch)
            })
            .filter_map(|prelaunch_id| {
                lowerer
                    .functions
                    .iter()
                    .find(|function| function.id == prelaunch_id)
                    .map(|function| (prelaunch_id, function.clone()))
            })
            .collect();
        Self { templates, prelaunch_templates, generic_param_order }
    }

    fn export_generic_params(&self) -> Vec<(DefId, Vec<super::MirGenericParam>)> {
        self.generic_param_order
            .iter()
            .map(|(source, params)| {
                (
                    *source,
                    params
                        .iter()
                        .map(|param| super::MirGenericParam {
                            name: param.name,
                            kind: match param.kind {
                                ParamKind::Typus => radix_syntax::GenericParamKind::Type,
                                ParamKind::Magnitudo => radix_syntax::GenericParamKind::Size,
                                ParamKind::Via => radix_syntax::GenericParamKind::Policy,
                            },
                            runtime_witness: param.runtime_witness,
                        })
                        .collect(),
                )
            })
            .collect()
    }

    fn into_templates(self) -> Vec<MirFunction> {
        self.templates
            .into_values()
            .chain(self.prelaunch_templates.into_values())
            .collect()
    }
}

/// Retained struct-field witnesses and existing-type lookup index for applied
/// field projections during witness inference.
struct FieldTypeIndex {
    /// Field witnesses retained from the earlier context-building pass.
    struct_fields: Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>,
    /// Reuse semantic/index lookups when substituting applied field witnesses.
    type_index: ExistingTypeIndex,
}

/// Contract-to-method-name and `(genus, method name)`-to-definition tables used
/// to resolve contract calls during substitution.
struct ContractDispatchTables {
    /// Contract method definition to its name, including the ordering contract's
    /// special call identity when available.
    contract_methods: FxHashMap<DefId, Symbol>,
    /// `(genus definition, method name)` to the concrete method definition.
    genus_methods: FxHashMap<(DefId, Symbol), DefId>,
}

impl ContractDispatchTables {
    fn build(lowerer: &MirLowerer<'_>) -> Self {
        let (mut contract_methods, genus_methods) = contract_dispatch_tables(lowerer.unit.hir);
        // Ordering-bound calls name the contract itself, possibly an imported
        // one, rather than a locally declared interface method. Add that identity
        // so a genus witness can still resolve to its own `compare`.
        if let (Some(contract), Some(compare)) = (
            lowerer.types.ordering_contract,
            lowerer
                .interner
                .lookup(radix_semantic::radix_contract::ORDERING_METHOD),
        ) {
            contract_methods.insert(contract, compare);
        }
        Self { contract_methods, genus_methods }
    }
}

/// Complete, validated artifacts staged for one generic instance prior to
/// atomic commit into [`MonomorphizationState`].
struct StagedInstance {
    allocation: StagedAllocation<MirMonomorphizationKey>,
    instance: MirFunction,
    helpers: StagedHelpers,
    device_metadata: Option<MirDeviceFunctionMetadata>,
    prelaunch: Option<MirFunction>,
}

/// Source-less helper clones staged for one instance, paired with the helper each was cloned
/// from. Both vectors are index-aligned; the source is what carrier seeds are recorded under.
#[derive(Default)]
struct StagedHelpers {
    functions: Vec<MirFunction>,
    sources: Vec<MirFunctionId>,
}

impl StagedHelpers {
    /// Stage `clone` as the parameter-concrete specialization of `source`.
    fn push(&mut self, source: MirFunctionId, clone: MirFunction) {
        self.sources.push(source);
        self.functions.push(clone);
    }
}

/// Per-run template registry, instance cache, and function lookup state.
/// Only append to the function vector while indexed work is pending; pruning at
/// the end invalidates vector positions and is the last use of the index.
struct MonomorphizationState<'lowerer, 'unit> {
    /// Mutable output functions/errors over immutable analyzed inputs and arenas.
    lowerer: &'lowerer mut MirLowerer<'unit>,
    /// Immutable template bodies and generic parameter order.
    templates: TemplateTables,
    /// Retained struct-field witnesses and type-arena lookup index.
    field_types: FieldTypeIndex,
    /// Contract and genus method lookup tables.
    contracts: ContractDispatchTables,
    /// Pure specialization worklist, budget, key deduplication, and ID allocator.
    worklist: SpecializationWorklist<MirMonomorphizationKey>,
    /// Function-id resolution over `lowerer.functions`; every append records
    /// its position so fresh instances resolve like the seed set.
    function_index: MirFunctionIndex,
    /// Committed `(source helper, clone)` pairs, in commit order.
    helper_seed_clones: Vec<(MirFunctionId, MirFunctionId)>,
}

/// Attach analyzed formal tensor/field runtime witnesses to each size parameter.
fn apply_function_size_bindings(
    lowerer: &MirLowerer<'_>,
    generic_param_order: &mut FxHashMap<DefId, Vec<OrderedParam>>,
) {
    let mut method_binding_names = FxHashMap::default();
    for item in &lowerer.unit.hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            for method in &strukt.methods {
                let mut names: Vec<_> = method
                    .func
                    .type_params
                    .iter()
                    .map(|param| param.name)
                    .collect();
                names.extend(
                    strukt
                        .type_params
                        .iter()
                        .filter(|owner| {
                            !method
                                .func
                                .type_params
                                .iter()
                                .any(|param| param.name == owner.name)
                        })
                        .map(|param| param.name),
                );
                method_binding_names.insert(method.def_id, names);
            }
        }
    }
    for (source, params) in generic_param_order {
        let Some(bindings) = lowerer
            .unit
            .shape_obligations
            .function_size_bindings
            .get(source)
        else {
            continue;
        };
        for binding in bindings {
            let ordinal = usize::try_from(binding.parameter).ok();
            let param = if let Some(names) = method_binding_names.get(source) {
                ordinal
                    .and_then(|index| names.get(index))
                    .and_then(|name| params.iter_mut().find(|param| param.name == *name))
            } else {
                ordinal.and_then(|index| params.get_mut(index))
            };
            if let Some(param) = param
                && param.kind == ParamKind::Magnitudo
            {
                param.runtime_witness = Some(binding.witness);
            }
        }
    }
}

/// Locate the pre-interned `ScalarParameter` runtime extent for `parameter`.
fn find_scalar_parameter_index(types: &TypeTable, parameter: u32) -> Option<IndexId> {
    (0..types.index_count()).find_map(|ordinal| {
        let ordinal = u32::try_from(ordinal).ok()?;
        let index = IndexId(ordinal);
        matches!(
            types.get_index(index),
            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: found }) if *found == parameter
        )
        .then_some(index)
    })
}

/// Recover hidden scalar-formal runtime witnesses for uncarried size parameters.
fn apply_hidden_scalar_param_witnesses(
    lowerer: &MirLowerer<'_>,
    generic_param_order: &mut FxHashMap<DefId, Vec<OrderedParam>>,
) {
    for function in &lowerer.functions {
        let Some(source) = function.source else {
            continue;
        };
        let Some(params) = generic_param_order.get_mut(&source) else {
            continue;
        };
        let authored_params = authored_param_count(lowerer.unit.hir, source).unwrap_or(function.params.len());
        for param in params
            .iter_mut()
            .filter(|param| param.kind == ParamKind::Magnitudo && param.runtime_witness.is_none())
        {
            let Some(position) = function
                .params
                .iter()
                .enumerate()
                .skip(authored_params)
                .find_map(|(position, candidate)| (candidate.name == Some(param.name)).then_some(position))
            else {
                continue;
            };
            let Ok(parameter) = u32::try_from(position) else {
                continue;
            };
            param.runtime_witness = find_scalar_parameter_index(lowerer.types, parameter);
        }
    }
}

/// Count authored HIR parameters, including a method receiver but excluding hidden carriers.
fn authored_param_count(hir: &radix_hir::HirModule, source: DefId) -> Option<usize> {
    if let Some(count) = hir.items.iter().find_map(|item| match &item.kind {
        HirItemKind::Struct(strukt) => strukt
            .methods
            .iter()
            .find(|method| method.def_id == source)
            .map(|method| method.func.params.len() + 1),
        _ => None,
    }) {
        return Some(count);
    }
    let item = hir.items.iter().find(|item| item.def_id == source)?;
    match &item.kind {
        radix_hir::HirItemKind::Function(function) => Some(function.params.len()),
        radix_hir::HirItemKind::Struct(_)
        | radix_hir::HirItemKind::Enum(_)
        | radix_hir::HirItemKind::Interface(_)
        | radix_hir::HirItemKind::TypeAlias(_)
        | radix_hir::HirItemKind::Schema(_)
        | radix_hir::HirItemKind::Constant(_)
        | radix_hir::HirItemKind::Import(_)
        | radix_hir::HirItemKind::Space(_) => None,
    }
}

/// Witness lookup outcome that keeps a failed explicit size argument from
/// receiving both a specific error and a redundant kind-mismatch error.
enum ExplicitShapeWitness {
    /// Resolved index in the lowering type arena.
    Found(IndexId),
    /// A specific diagnostic was already appended; stop without reporting again.
    MissingReported,
    /// No diagnostic was appended; the caller supplies the kind-mismatch error.
    MissingUnreported,
}

/// Origin of a hidden scalar argument that carries one runtime size into an instance.
#[derive(Debug, Clone, Copy)]
enum RuntimeCarrierSource {
    /// Value local selected by an explicit size name at the call site.
    Binding(DefId),
    /// Existing caller parameter, used when forwarding a runtime size parameter.
    Parameter(u32),
    /// Literal explicit size passed into a hidden scalar formal.
    Literal(u64),
}

impl<'lowerer, 'unit> MonomorphizationState<'lowerer, 'unit> {
    /// Snapshot local templates and enrich parameter order with analyzed formal
    /// size witnesses. Missing retained fields or exhausted initial function-ID
    /// space records an error so `run` will not allocate from fallback state.
    fn new(lowerer: &'lowerer mut MirLowerer<'unit>) -> Self {
        let templates = TemplateTables::build(lowerer);
        let struct_fields = lowerer.struct_field_types.take().unwrap_or_else(|| {
            // Retained from the earlier lowering pass; `run` aborts on the
            // recorded error before any instance reads the empty table.
            lowerer.errors.push(MirError::validation(
                Span::new(0, 0),
                "struct field types were not retained for monomorphization",
            ));
            Arc::new(FxHashMap::default())
        });
        let next_id = match MirProgram::allocate_function_id(&lowerer.functions) {
            Ok(id) => Some(id),
            Err(_) => {
                lowerer.errors.push(MirError::validation(
                    Span::new(0, 0),
                    "package MIR function id space is exhausted",
                ));
                None
            }
        };
        let function_index = MirFunctionIndex::for_functions(&lowerer.functions);
        let contracts = ContractDispatchTables::build(lowerer);
        let type_index = ExistingTypeIndex::build(lowerer.types);
        Self {
            lowerer,
            templates,
            field_types: FieldTypeIndex { struct_fields, type_index },
            contracts,
            worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, next_id),
            function_index,
            helper_seed_clones: Vec::new(),
        }
    }

    /// Export deferred selectors using type-only argument ordinals and original
    /// destination IDs. Package specialization needs these even after executable
    /// templates have been pruned. Malformed owners/policies/ranks append errors
    /// and omit the affected selector rather than guessing a provider.
    fn tensor_limes_templates(&mut self) -> Vec<super::MirTensorLimesTemplate> {
        let pending = self.lowerer.deferred_tensor_limes.clone();
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution has no generic template owner",
                ));
                continue;
            };
            let Some(source) = template.source else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template has no source identity",
                ));
                continue;
            };
            let PendingTensorLimesDispatch::Deferred { policy_type } = pending.dispatch else {
                continue;
            };
            let Some(policy_symbol) = tensor_edge_policy_param_symbol(self.types(), policy_type) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy is not a generic type parameter",
                ));
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template has no generic parameter metadata",
                ));
                continue;
            };
            let Some(policy_type_argument) = via_param_ordinal(parameters, policy_symbol) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy does not name a policy parameter",
                ));
                continue;
            };
            let call_return_ty = deferred_limes_placeholder_return_ty(template, pending.destination);
            let Some((_, rank)) = call_return_ty.and_then(|ty| tensor_element_and_rank(self.types(), ty.semantic_id()))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template result has no static tensor rank",
                ));
                continue;
            };
            templates.push(super::MirTensorLimesTemplate {
                source,
                destination: pending.destination,
                policy_type_argument,
                rank,
            });
        }
        templates
    }

    /// Export deferred list sort direction sites using policy-only argument ordinals
    /// and original destination temporary IDs so package instantiation can specialize
    /// imported library templates (`from_map`, `insert`, etc.).
    fn sort_direction_templates(&mut self) -> Vec<super::MirSortDirectionTemplate> {
        let pending = self.lowerer.deferred_sort_directions.clone();
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                continue;
            };
            let Some(source) = template.source else {
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                continue;
            };
            let Some(policy_argument) = via_param_ordinal(parameters, pending.policy_param) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred list sort direction policy does not name a via parameter",
                ));
                continue;
            };
            templates.push(super::MirSortDirectionTemplate {
                source,
                destination: pending.destination,
                policy_argument,
                policy_map: pending.policy_map,
            });
        }
        templates
    }

    /// Export deferred tensor rope/softmax policy sites using policy-only argument
    /// ordinals and template-local destination temporary IDs for package instantiation.
    fn tensor_policy_templates(&mut self) -> Vec<super::MirTensorPolicyTemplate> {
        let pending = self.lowerer.deferred_tensor_policies.clone();
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                continue;
            };
            let Some(source) = template.source else {
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                continue;
            };
            let Some(policy_argument) = via_param_ordinal(parameters, pending.policy_param) else {
                self.lowerer.errors.push(MirError::validation(
                    pending.span,
                    "deferred tensor policy does not name a via parameter",
                ));
                continue;
            };
            templates.push(super::MirTensorPolicyTemplate {
                source,
                destination: pending.destination,
                policy_argument,
                policy_map: pending.policy_map,
                op: pending.op,
            });
        }
        templates
    }

    /// Export deferred tensor rope/softmax policy sites located in source-less synthetic helpers.
    ///
    /// A helper has no template source, so the site keeps the helper's function identity and the
    /// enclosing policy parameter; package instantiation resolves it from the parent instance's
    /// policy bindings when it clones the helper.
    fn tensor_policy_helper_templates(&mut self) -> Vec<super::MirTensorPolicyHelperTemplate> {
        let pending = self.lowerer.deferred_tensor_policies.clone();
        let mut templates = Vec::new();
        for pending in pending {
            if self
                .templates
                .templates
                .values()
                .any(|template| template.id == pending.function)
            {
                continue;
            }
            templates.push(super::MirTensorPolicyHelperTemplate {
                helper: pending.function,
                destination: pending.destination,
                policy_param: pending.policy_param,
                policy_map: pending.policy_map,
                op: pending.op,
            });
        }
        templates
    }

    /// Process each seed or fresh instance once, then prune unused templates.
    /// Errors stop the next worklist iteration; work already performed is kept
    /// for the parent to discard, not rolled back into a reusable lowerer.
    fn run(&mut self) {
        // Reused keys already name queued or scanned instances, so only a fresh
        // key schedules another body (inside `worklist.commit_admission`). This
        // bounds revisits for ordinary recursive calls without repeatedly
        // scanning or cloning the whole function set. Call-site snapshots
        // release the function borrow before instantiation appends to the same
        // vector.
        for seed in self.seed_worklist() {
            self.worklist.seed_caller(seed);
        }
        while let Some(function_id) = self.worklist.pop_work() {
            if !self.lowerer.errors.is_empty() {
                self.worklist.halt();
                break;
            }
            self.process_worklist_function(function_id);
        }

        self.remove_templates();
    }

    /// Collect generic call sites in `function_id`, specialize their targets,
    /// and patch the caller in place.
    fn process_worklist_function(&mut self, function_id: MirFunctionId) {
        let call_sites = {
            let Some(function) = self
                .function_index
                .function(&self.lowerer.functions, function_id)
            else {
                return;
            };
            self.collect_call_sites(function)
        };
        if call_sites.is_empty() {
            return;
        }
        let mut rewrites = Vec::with_capacity(call_sites.len());
        for site in call_sites {
            if let Some(rewrite) = self.rewrite_for_call(site) {
                rewrites.push(rewrite);
            }
        }
        self.apply_rewrites(rewrites);
    }

    /// Non-template functions whose bodies already call a generic definition.
    /// These seed the worklist; every later entry is a freshly created instance.
    ///
    /// Only callers with no parameters in their declaration types are seeds.
    /// A param-bearing caller can still offer unresolved witnesses for a nested
    /// generic call, so specializing from it could mint an unresolved instance.
    /// Its calls stay definition-addressed; template pruning retains the targets
    /// transitively needed by those calls.
    fn seed_worklist(&self) -> Vec<MirFunctionId> {
        self.lowerer
            .functions
            .iter()
            .filter(|function| {
                !self.is_template_function(function)
                    && !function_contains_param(self.types(), function)
                    && self.function_has_generic_callee(function)
            })
            .map(|function| function.id)
            .collect()
    }

    /// True when any statement or terminator call targets a generic definition
    /// (the same guard `rewrite_for_call` applies). Cheap seed predicate; the
    /// scan phase re-walks matching functions for exact call-site metadata.
    /// A `cursor_stream` runtime call names its generic generator through the
    /// intrinsic's `DefId`, not a `MirCallee`, so it is matched here too.
    fn function_has_generic_callee(&self, function: &MirFunction) -> bool {
        function.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Call { callee, .. } if self.is_generic_callee(callee)
                ) || matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if self.is_generic_cursor_stream(&call.intrinsic)
                )
            }) || matches!(
                &block.terminator.kind,
                MirTerminatorKind::TryCall { callee, .. } if self.is_generic_callee(callee)
            )
        })
    }

    /// Walk one function and snapshot every call site that may require a
    /// rewrite. The owned snapshot (operands/places/callee plus the type scope
    /// at that point in the walk) lets the instantiate phase mutate
    /// `lowerer.functions` without holding a borrow into it.
    fn collect_call_sites(&self, function: &MirFunction) -> Vec<CallSite> {
        let mut sites = Vec::new();
        let mut scope = FunctionTypeScope::from_function(function);
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if let Some(site) =
                    self.collect_statement_call_site(function, block_index, statement_index, statement, &mut scope)
                {
                    sites.push(site);
                }
            }
            if let Some(site) = self.collect_terminator_call_site(function, block_index, &block.terminator, &scope) {
                sites.push(site);
            }
        }
        sites
    }

    /// Update `scope` for assignment statements and snapshot generic call or
    /// cursor-stream statements.
    fn collect_statement_call_site(
        &self,
        function: &MirFunction,
        block_index: usize,
        statement_index: usize,
        statement: &MirStatement,
        scope: &mut FunctionTypeScope,
    ) -> Option<CallSite> {
        match &statement.kind {
            MirStatementKind::Assign { value, .. } => {
                scope.values.insert(value.id, value.ty);
                None
            }
            MirStatementKind::Call { destination, callee, args } => {
                if !self.is_generic_callee(callee) {
                    return None;
                }
                let location = CallLocation::Statement(statement_index);
                Some(CallSite {
                    function: function.id,
                    block_index,
                    shape_check: shape_check_before_call(function, block_index, &location, args),
                    location,
                    results: CallResultPlaces::Normal { destination: destination.clone() },
                    callee: callee.clone(),
                    args: args.clone(),
                    span: statement.span,
                    scope: scope.clone(),
                })
            }
            MirStatementKind::RuntimeCall { call, .. } => {
                // A generic generator is named inside the intrinsic, not in a
                // MirCallee field. Discovery creates an instance but leaves
                // this DefId unchanged; the runner's source index selects the
                // last function with that source. The destination is a cursor
                // carrier, so only the arguments provide type witnesses.
                let MirIntrinsic::CursorStream(stream) = &call.intrinsic else {
                    return None;
                };
                if !self
                    .templates
                    .generic_param_order
                    .contains_key(&stream.callee)
                {
                    return None;
                }
                let location = CallLocation::Statement(statement_index);
                Some(CallSite {
                    function: function.id,
                    block_index,
                    shape_check: shape_check_before_call(function, block_index, &location, &call.args),
                    location,
                    results: CallResultPlaces::Normal { destination: None },
                    callee: MirCallee::Definition { source: stream.callee, type_args: Vec::new() },
                    args: call.args.clone(),
                    span: statement.span,
                    scope: scope.clone(),
                })
            }
            MirStatementKind::Construct { .. } => None,
        }
    }

    /// Snapshot a generic `TryCall` block terminator when its callee is generic.
    fn collect_terminator_call_site(
        &self,
        function: &MirFunction,
        block_index: usize,
        terminator: &MirTerminator,
        scope: &FunctionTypeScope,
    ) -> Option<CallSite> {
        let MirTerminatorKind::TryCall { destination, callee, args, error_place, .. } = &terminator.kind else {
            return None;
        };
        if !self.is_generic_callee(callee) {
            return None;
        }
        let location = CallLocation::Terminator;
        Some(CallSite {
            function: function.id,
            block_index,
            shape_check: shape_check_before_call(function, block_index, &location, args),
            location,
            results: CallResultPlaces::Failable { destination: destination.clone(), error_place: error_place.clone() },
            callee: callee.clone(),
            args: args.clone(),
            span: terminator.span,
            scope: scope.clone(),
        })
    }

    /// Recognize definition calls with generic declaration metadata, even when
    /// the corresponding local MIR template is absent and will need a diagnostic.
    fn is_generic_callee(&self, callee: &MirCallee) -> bool {
        matches!(
            callee,
            MirCallee::Definition { source, .. } if self.templates.generic_param_order.contains_key(source)
        )
    }

    /// Recognize a generic generator named inside a cursor-stream intrinsic;
    /// this route has no `MirCallee` field for the seed predicate to inspect.
    fn is_generic_cursor_stream(&self, intrinsic: &MirIntrinsic) -> bool {
        matches!(
            intrinsic,
            MirIntrinsic::CursorStream(stream) if self.templates.generic_param_order.contains_key(&stream.callee)
        )
    }

    /// Infer an instance key from an owned call snapshot and request its callee.
    /// `None` means a non-generic site or failed inference/creation; inspect the
    /// error list to distinguish them. Missing local templates receive a specific
    /// air-template error when lane metadata identifies that case.
    fn rewrite_for_call(&mut self, site: CallSite) -> Option<Rewrite> {
        let CallSite { function, block_index, location, results, callee, args, span, scope, shape_check } = site;
        let MirCallee::Definition { source, type_args: explicit_type_args } = &callee else {
            return None;
        };
        if !self.templates.generic_param_order.contains_key(source) {
            return None;
        }
        let template = self.templates.templates.get(source).cloned().or_else(|| {
            let error = if self.lowerer.unit.radix_lanes.lane_for(*source) == Some(radix_semantic::RadixLane::Air) {
                MirError::missing_generic_air_template(span, source.0)
            } else {
                MirError::validation(span, format!("generic definition #{} has no MIR template", source.0))
            };
            self.lowerer.errors.push(error);
            None
        })?;

        let caller_source = self
            .function_index
            .function(&self.lowerer.functions, function)
            .and_then(|f| f.source);
        let witness = CallWitness {
            caller: function,
            caller_source,
            args: &args,
            results: results.as_witness(),
            span,
            scope: &scope,
            shape_check: shape_check.as_ref(),
        };
        let parent_shape_bindings = self.instance_shape_bindings(function);
        let parent_policy_bindings = self.instance_policy_bindings(function);
        let (key, carrier_sources, axis_carriers) = self.key_for_call(
            &template,
            explicit_type_args,
            &witness,
            &parent_shape_bindings,
            &parent_policy_bindings,
        )?;
        let mut shape_carriers: Vec<_> = carrier_sources
            .iter()
            .map(|source| {
                self.runtime_carrier_operand(function, *source, span)
                    .map(CarrierOperand::Direct)
            })
            .collect::<Option<Vec<_>>>()?;
        shape_carriers.extend(axis_carriers);
        let projection_carriers = self.projection_carrier_operands(function, caller_source, &template, &key, span)?;
        shape_carriers.extend(projection_carriers);
        let target = self.ensure_instance(&template, &key, span)?;
        Some(Rewrite { function, block_index, location, target, shape_carriers, span })
    }

    /// Reconstruct the concrete policy environment of the instance containing a
    /// nested call so forwarded `<via Dir>` arguments resolve to the caller's
    /// bound concrete policy word.
    fn instance_policy_bindings(&self, function: MirFunctionId) -> MirPolicyBindings {
        let Some((key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == function)
        else {
            return MirPolicyBindings::default();
        };
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return MirPolicyBindings::default();
        };
        policy_bindings_for_key(params, &key.policy_args)
    }

    /// Reconstruct the concrete shape environment of the instance containing
    /// a nested call. Fresh instances are scanned before the final mutable
    /// shape-substitution pass, so their body types may still carry the
    /// template's `IndexExpr::Param` nodes. Resolving the child key through
    /// the parent's already-canonical key keeps worklist identity concrete.
    fn instance_shape_bindings(&self, function: MirFunctionId) -> MirShapeBindings {
        let Some((key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == function)
        else {
            return MirShapeBindings::default();
        };
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return MirShapeBindings::default();
        };
        let mut bindings = shape_bindings_for_key(params, &key.shape_args);
        let type_bindings = type_bindings_for_key(params, &key.type_args);
        if !type_bindings.is_empty()
            && let Some(parent_template) = self.templates.templates.get(&key.source)
        {
            let projections = super::projection_carrier::collect_template_projection_symbols(
                parent_template,
                self.types(),
                self.lowerer.interner,
            );
            if !projections.is_empty() {
                let mut scratch = self.types().clone();
                for symbol in projections {
                    if let Some(witness) = super::projection_carrier::resolve_checked_projection(
                        self.lowerer.unit.resolver,
                        self.lowerer.interner,
                        &mut scratch,
                        &type_bindings,
                        symbol,
                    ) && let Some(existing) =
                        super::projection_carrier::find_existing_index(&scratch, witness, self.types())
                    {
                        bindings.insert(symbol, existing);
                    }
                }
            }
        }
        bindings
    }

    /// Combine explicit arguments, argument types, and both result destinations
    /// into one source/type/shape key. Argument binding is transactional: failed
    /// trials must not poison later witnesses. Unequal runtime origins are only
    /// retried when adjacent shape-check evidence proves their equality.
    /// Rejected or unresolved witnesses append an error and return `None`.
    ///
    /// This is not full signature validation: extra operands are skipped, absent
    /// operands contribute no witness, and the shared binder accepts a
    /// parameter-free expected type without comparison. The later MIR validator
    /// owns call arity and assignability checks.
    fn key_for_call(
        &mut self,
        template: &MirFunction,
        explicit_type_args: &[MirType],
        witness: &CallWitness<'_>,
        parent_shape_bindings: &MirShapeBindings,
        parent_policy_bindings: &MirPolicyBindings,
    ) -> Option<(MirMonomorphizationKey, Vec<RuntimeCarrierSource>, Vec<CarrierOperand>)> {
        let (source, params, mut bindings, mut shape_bindings, mut policy_bindings) = self.prepare_call_bindings(
            template,
            explicit_type_args,
            witness.caller_source,
            parent_policy_bindings,
            witness.span,
        )?;
        // Projection atoms are rigid: seed them only from checked nominal supplies,
        // never from argument shapes. Missing evidence remains unresolved.
        let mut scratch = self.types().clone();
        let mut projection_bindings = MirShapeBindings::default();
        bind_assoc_size_projections(
            &mut scratch,
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &bindings,
            &mut projection_bindings,
        );
        for (&symbol, &index) in &projection_bindings {
            if let Some(existing) = (0..self.types().index_count()).find_map(|ordinal| {
                let candidate = IndexId(u32::try_from(ordinal).ok()?);
                (scratch.get_index(index) == self.types().get_index(candidate)).then_some(candidate)
            }) {
                shape_bindings.insert(symbol, existing);
            }
        }
        let explicit_size_count = explicit_type_args
            .iter()
            .filter(|argument| self.explicit_arg_is_size(**argument))
            .count();
        let explicit_shape_params = params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .take(explicit_size_count)
            .map(|param| param.name)
            .collect::<FxHashSet<_>>();
        let mut state = CallBindingContext {
            params: &params,
            bindings: &mut bindings,
            shape_bindings: &mut shape_bindings,
            policy_bindings: &mut policy_bindings,
            parent_shape_bindings,
        };
        let shadows = shadowed_owner_sizes(self.lowerer.unit.hir, source);
        for (index, arg) in witness.args.iter().enumerate() {
            let Some(expected) = template.params.get(index) else {
                continue;
            };
            if index == 0 && !shadows.is_empty() {
                let saved: Vec<_> = shadows
                    .iter()
                    .map(|(_, name)| (*name, state.shape_bindings.remove(name)))
                    .collect();
                self.bind_call_argument(index, expected.ty, arg, witness, &mut state)?;
                for (name, value) in saved {
                    state.shape_bindings.remove(&name);
                    if let Some(value) = value {
                        state.shape_bindings.insert(name, value);
                    }
                }
            } else {
                self.bind_call_argument(index, expected.ty, arg, witness, &mut state)?;
            }
        }

        self.bind_call_destination(
            template.return_ty,
            witness.results.destination(),
            witness.scope,
            witness.span,
            &mut bindings,
            &mut shape_bindings,
            &mut policy_bindings,
        )?;

        if let (Some(expected), Some(error_place)) = (template.error_ty, witness.results.error_place()) {
            self.bind_call_error_place(
                expected,
                error_place,
                witness.scope,
                witness.span,
                &mut bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            )?;
        }

        // Recheck after type inference: argument shapes are not evidence, even
        // when they happen to infer the projection's nominal base type.
        let mut checked = self.types().clone();
        let mut checked_projections = MirShapeBindings::default();
        bind_assoc_size_projections(
            &mut checked,
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &bindings,
            &mut checked_projections,
        );
        if shape_bindings.iter().any(|(symbol, value)| {
            radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_some()
                && checked_projections.get(symbol).is_none_or(|supply| {
                    let resolved_value =
                        resolve_parent_shape_binding(self.types(), *value, parent_shape_bindings).unwrap_or(*value);
                    checked.get_index(*supply) != checked.get_index(resolved_value)
                })
        }) {
            self.lowerer.errors.push(MirError::validation(
                witness.span,
                "associated size projection has no checked witness",
            ));
            return None;
        }
        shape_bindings
            .retain(|symbol, _| radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_none());
        let parent_params = witness
            .caller_source
            .and_then(|source| self.templates.generic_param_order.get(&source))
            .cloned()
            .unwrap_or_default();
        let input = CallTypeArgsInput {
            params: &params,
            bindings: &bindings,
            shape_bindings: &shape_bindings,
            policy_bindings: &policy_bindings,
            parent_shape_bindings,
            parent_params: &parent_params,
            explicit_shape_params: &explicit_shape_params,
            template_params: &template.params,
            template_return: template.return_ty,
            authored_params: template.params.len(),
            span: witness.span,
            caller: witness.caller,
        };
        let (type_args, mut shape_args, policy_args, carrier_sources) = self.build_call_type_args(&input)?;
        let owner_carriers = (|| -> Option<Vec<CarrierOperand>> {
            let mut owner_carriers = Vec::new();
            if !shadows.is_empty() {
                let receiver = self.operand_ty(witness.args.first()?, witness.scope, witness.span)?;
                let Type::Applied(_, args) = self.types().get(receiver.semantic_id()) else {
                    return None;
                };
                let owner_indices: Vec<_> = shadows
                    .iter()
                    .map(|(position, _)| match args.get(*position) {
                        Some(radix_types::AppliedArg::Size(index)) => Some(*index),
                        _ => None,
                    })
                    .collect::<Option<_>>()?;
                for (shadow_ordinal, owner_index) in owner_indices.into_iter().enumerate() {
                    // A receiver of `self` refers to the caller's owner declaration, not
                    // the same-named method generic. Its carrier is already a formal.
                    let forwarded_owner = witness.caller_source.and_then(|caller_source| {
                        let caller = self
                            .function_index
                            .function(&self.lowerer.functions, witness.caller)?;
                        let receiver = caller.params.first()?;
                        if witness.args.first()? != &MirOperand::Place(MirPlace::local(receiver.local)) {
                            return None;
                        }
                        let caller_owners = shadowed_owner_declarations(self.lowerer.unit.hir, caller_source);
                        let callee_owners = shadowed_owner_declarations(self.lowerer.unit.hir, source);
                        let owner = callee_owners.get(shadow_ordinal)?;
                        let ordinal = caller_owners
                            .iter()
                            .position(|candidate| candidate == owner)?;
                        let (key, _) = self
                            .worklist
                            .published()
                            .iter()
                            .find(|(_, id)| *id == witness.caller)?;
                        let visible = self
                            .templates
                            .generic_param_order
                            .get(&caller_source)?
                            .iter()
                            .filter(|param| param.kind == ParamKind::Magnitudo)
                            .count();
                        let resolved = *key.shape_args.get(visible + ordinal)?;
                        let template = self.templates.templates.get(&caller_source)?;
                        let position = template.params.len().checked_sub(caller_owners.len())? + ordinal;
                        let local = caller.params.get(position)?.local;
                        Some((resolved, MirOperand::Place(MirPlace::local(local))))
                    });
                    if let Some((resolved, operand)) = forwarded_owner {
                        shape_args.push(canonical_index(self.types(), resolved));
                        owner_carriers.push(CarrierOperand::Direct(operand));
                        continue;
                    }
                    let resolved = resolve_parent_shape_binding(self.types(), owner_index, parent_shape_bindings)?;
                    shape_args.push(canonical_index(self.types(), resolved));
                    let source_index = match self.types().get_index(owner_index) {
                        _ if matches!(self.types().get_index(resolved), IndexExpr::Literal(_)) => resolved,
                        IndexExpr::Param(name) => parent_params
                            .iter()
                            .find(|p| p.name == *name)
                            .and_then(|p| p.runtime_witness)
                            .unwrap_or(resolved),
                        _ => resolved,
                    };
                    let carrier = match self.types().get_index(source_index) {
                        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
                            let caller = self
                                .function_index
                                .function(&self.lowerer.functions, witness.caller)?;
                            let offset = usize::from(self.lowerer.unit.hir.items.iter().any(|item| matches!(&item.kind, HirItemKind::Struct(s) if s.methods.iter().any(|m| Some(m.def_id) == witness.caller_source))));
                            let local = caller.params.get(*parameter as usize + offset)?.local;
                            CarrierOperand::Axis { tensor: MirOperand::Place(MirPlace::local(local)), axis: *axis }
                        }
                        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => {
                            CarrierOperand::Direct(self.runtime_carrier_operand(
                                witness.caller,
                                RuntimeCarrierSource::Parameter(*parameter),
                                witness.span,
                            )?)
                        }
                        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
                            CarrierOperand::Direct(self.runtime_carrier_operand(
                                witness.caller,
                                RuntimeCarrierSource::Binding(*binding),
                                witness.span,
                            )?)
                        }
                        IndexExpr::Literal(value) => {
                            CarrierOperand::Direct(MirOperand::Constant(MirConstant::Int(i64::try_from(*value).ok()?)))
                        }
                        _ => return None,
                    };
                    owner_carriers.push(carrier);
                }
            }
            Some(owner_carriers)
        })();
        let Some(owner_carriers) = owner_carriers else {
            self.lowerer
                .errors
                .push(MirError::validation(witness.span, "shadowed owner size has no runtime carrier"));
            return None;
        };
        Some((
            MirMonomorphizationKey { source, type_args, shape_args, policy_args },
            carrier_sources,
            owner_carriers,
        ))
    }

    /// Transactionally bind one call argument against `expected_ty`, retrying
    /// unequal runtime origins only when the adjacent shape check authorizes
    /// every conflicting parameter.
    fn bind_call_argument(
        &mut self,
        index: usize,
        expected_ty: MirType,
        arg: &MirOperand,
        witness: &CallWitness<'_>,
        state: &mut CallBindingContext<'_>,
    ) -> Option<()> {
        let actual = self.operand_ty(arg, witness.scope, witness.span)?;
        let mut trial_bindings = state.bindings.clone();
        let mut trial_shapes = state.shape_bindings.clone();
        let mut trial_policies = state.policy_bindings.clone();
        if bind_generic_type_witness_with_policies(
            self.types(),
            expected_ty,
            actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            *state.bindings = trial_bindings;
            *state.shape_bindings = trial_shapes;
            *state.policy_bindings = trial_policies;
            return Some(());
        }

        if self.retry_parent_resolved_argument_binding(expected_ty, actual, witness.span, state) {
            return Some(());
        }

        if self.retry_authorized_shape_conflicts(index, expected_ty, actual, witness.shape_check, state) {
            return Some(());
        }

        let expected_display = self.format_ty(expected_ty);
        let actual_display = self.format_ty(actual);
        self.lowerer.errors.push(MirError {
            message: format!(
                "invalid MIR: call argument type mismatch (arg {index}: expected {expected_display}, got {actual_display})"
            ),
            issue: "invalid_mir_call_argument_type_mismatch".to_owned(),
            span: witness.span,
            definition_span: None,
        });
        None
    }

    /// Retry argument witness binding after resolving unfinalized parent shape
    /// or projection parameters inside `actual` through `parent_shape_bindings`.
    fn retry_parent_resolved_argument_binding(
        &self,
        expected_ty: MirType,
        actual: MirType,
        span: Span,
        state: &mut CallBindingContext<'_>,
    ) -> bool {
        if state.parent_shape_bindings.is_empty() {
            return false;
        }
        let empty_types = MirGenericBindings::default();
        let empty_policies = MirPolicyBindings::default();
        if let Ok(resolved_actual) = instantiate_existing_generic_type_with_index(
            self.types(),
            actual,
            &empty_types,
            state.parent_shape_bindings,
            span,
            &self.field_types.type_index,
        ) && resolved_actual != actual
        {
            let mut trial_bindings = state.bindings.clone();
            let mut trial_shapes = state.shape_bindings.clone();
            let mut trial_policies = state.policy_bindings.clone();
            if bind_generic_type_witness_with_policies(
                self.types(),
                expected_ty,
                resolved_actual,
                &mut trial_bindings,
                &mut trial_shapes,
                &mut trial_policies,
            ) {
                *state.bindings = trial_bindings;
                *state.shape_bindings = trial_shapes;
                *state.policy_bindings = trial_policies;
                return true;
            }
            return false;
        }
        let mut scratch = self.types().clone();
        let scratch_index = ExistingTypeIndex::build(&scratch);
        let Ok(resolved_actual) = instantiate_generic_type_with_policies(
            &mut scratch,
            actual,
            &empty_types,
            state.parent_shape_bindings,
            &empty_policies,
            span,
            &scratch_index,
        ) else {
            return false;
        };
        if resolved_actual == actual {
            return false;
        }
        let mut trial_bindings = state.bindings.clone();
        let mut trial_shapes = state.shape_bindings.clone();
        let mut trial_policies = state.policy_bindings.clone();
        if !bind_generic_type_witness_with_policies(
            &scratch,
            expected_ty,
            resolved_actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            return false;
        }
        let type_limit = self.types().type_count();
        let index_limit = self.types().index_count();
        let all_existing = trial_bindings
            .values()
            .all(|ty| usize::try_from(ty.semantic_id().0).is_ok_and(|ordinal| ordinal < type_limit))
            && trial_shapes
                .values()
                .all(|index| usize::try_from(index.0).is_ok_and(|ordinal| ordinal < index_limit));
        if !all_existing {
            return false;
        }
        *state.bindings = trial_bindings;
        *state.shape_bindings = trial_shapes;
        *state.policy_bindings = trial_policies;
        true
    }

    /// Retry argument witness binding when an adjacent shape check proves every
    /// conflicting runtime size origin equal to its formal carrier, preserving
    /// the first origin as the canonical key witness.
    fn retry_authorized_shape_conflicts(
        &self,
        index: usize,
        expected_ty: MirType,
        actual: MirType,
        shape_check: Option<&MirShapeCheck>,
        state: &mut CallBindingContext<'_>,
    ) -> bool {
        let mut conflicts = Vec::new();
        collect_runtime_shape_conflicts(
            self.types(),
            expected_ty.semantic_id(),
            actual.semantic_id(),
            state.shape_bindings,
            &mut conflicts,
        );
        if !shape_check_authorizes_runtime_conflicts(
            self.types(),
            shape_check,
            state.params,
            &conflicts,
            u32::try_from(index).unwrap_or(u32::MAX),
        ) {
            return false;
        }
        // The check proves equality without making the two origins the same
        // arena node. Retry type binding without the conflicting origins, then
        // preserve the first origin as the key witness.
        let mut retry_bindings = state.bindings.clone();
        let mut retry_shapes = state.shape_bindings.clone();
        let mut retry_policies = state.policy_bindings.clone();
        for conflict in &conflicts {
            retry_shapes.remove(&conflict.parameter);
        }
        if !bind_generic_type_witness_with_policies(
            self.types(),
            expected_ty,
            actual,
            &mut retry_bindings,
            &mut retry_shapes,
            &mut retry_policies,
        ) {
            return false;
        }
        *state.bindings = retry_bindings;
        *state.policy_bindings = retry_policies;
        for (parameter, witness_index) in retry_shapes {
            state
                .shape_bindings
                .entry(parameter)
                .or_insert(witness_index);
        }
        true
    }

    /// Start inference with explicit arguments only; omitted kinds remain for
    /// operand/result inference. Missing template source/order returns `None`
    /// without adding an error, since local template construction supplies both.
    fn prepare_call_bindings(
        &mut self,
        template: &MirFunction,
        explicit_type_args: &[MirType],
        caller_source: Option<DefId>,
        parent_policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<(
        DefId,
        Vec<OrderedParam>,
        MirGenericBindings,
        MirShapeBindings,
        MirPolicyBindings,
    )> {
        let source = template.source?;
        let params = self.templates.generic_param_order.get(&source)?.clone();
        let mut bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        self.bind_explicit_type_args(
            caller_source,
            source,
            explicit_type_args,
            parent_policy_bindings,
            &mut bindings,
            &mut shape_bindings,
            &mut policy_bindings,
            span,
        )?;
        Some((source, params, bindings, shape_bindings, policy_bindings))
    }

    /// Use the normal destination as a witness when present. A discarded result
    /// contributes nothing. Already-bound runtime sizes win over the result's
    /// distinct runtime origin. A rejected, parameter-bearing destination is
    /// deferred until specialization; other rejected witnesses append an error.
    /// As with argument inference, acceptance is not assignability proof.
    #[allow(clippy::too_many_arguments)]
    fn bind_call_destination(
        &mut self,
        return_ty: MirType,
        destination: Option<&MirPlace>,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) -> Option<()> {
        let Some(destination) = destination else {
            return Some(());
        };
        let actual = self.place_ty(destination, scope, span)?;
        // The destination type of a call is the callee's return type with the
        // call's own extents substituted. Extents already bound from the
        // arguments are authoritative: a run-time axis of the destination
        // (the call expression's own result axis) is the same value read back,
        // not a second witness, so it never conflicts with them.
        let mut trial_bindings = bindings.clone();
        let mut trial_shapes = shape_bindings.clone();
        let mut trial_policies = policy_bindings.clone();
        if bind_generic_type_witness_with_policies(
            self.types(),
            return_ty,
            actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            *bindings = trial_bindings;
            *shape_bindings = trial_shapes;
            *policy_bindings = trial_policies;
            return Some(());
        }
        // A template-local result may still carry the caller’s type parameters.
        // It cannot override concrete argument witnesses; validation checks the
        // specialized destination once its types have been finalized.
        if type_contains_param(self.types(), actual.semantic_id()) {
            return Some(());
        }
        let mut conflicts = Vec::new();
        collect_runtime_shape_conflicts(
            self.types(),
            return_ty.semantic_id(),
            actual.semantic_id(),
            shape_bindings,
            &mut conflicts,
        );
        let mut retry_bindings = bindings.clone();
        let mut retry_shapes = shape_bindings.clone();
        let mut retry_policies = policy_bindings.clone();
        for conflict in &conflicts {
            retry_shapes.remove(&conflict.parameter);
        }
        if conflicts.is_empty()
            || !bind_generic_type_witness_with_policies(
                self.types(),
                return_ty,
                actual,
                &mut retry_bindings,
                &mut retry_shapes,
                &mut retry_policies,
            )
        {
            self.lowerer
                .errors
                .push(MirError::validation(span, "destination type mismatch"));
            return None;
        }
        *bindings = retry_bindings;
        *policy_bindings = retry_policies;
        for (parameter, witness) in retry_shapes {
            shape_bindings.entry(parameter).or_insert(witness);
        }
        Some(())
    }

    /// Bind the alternate-result place for a failable call. Unlike the normal
    /// destination, this uses ordinary witness matching without a runtime-origin
    /// retry; a mismatch appends an error and returns `None`.
    #[allow(clippy::too_many_arguments)]
    fn bind_call_error_place(
        &mut self,
        error_ty: MirType,
        error_place: &MirPlace,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) -> Option<()> {
        let actual = self.place_ty(error_place, scope, span)?;
        if !bind_generic_type_witness_with_policies(
            self.types(),
            error_ty,
            actual,
            bindings,
            shape_bindings,
            policy_bindings,
        ) {
            self.lowerer
                .errors
                .push(MirError::validation(span, "error destination type mismatch"));
            return None;
        }
        Some(())
    }

    /// Serialize bindings into separate type-only, size-only, and policy-only argument lists,
    /// preserving declaration order within each kind. Runtime-bearing sizes use
    /// stable formal witnesses; other sizes resolve through the parent instance.
    /// Missing bindings or unstable/unresolved sizes append an error and fail.
    /// Shape canonicalization collapses structurally equal arena nodes; it does
    /// not prove algebraic equivalence. Type arguments retain their bound IDs.
    fn build_call_type_args(
        &mut self,
        input: &CallTypeArgsInput<'_>,
    ) -> Option<(Vec<MirType>, Vec<IndexId>, Vec<Symbol>, Vec<RuntimeCarrierSource>)> {
        let mut type_args = Vec::with_capacity(input.params.len());
        let mut shape_args = Vec::with_capacity(input.params.len());
        let mut policy_args = Vec::new();
        let mut carrier_sources = Vec::new();
        for param in input.params {
            match param.kind {
                ParamKind::Typus => {
                    let Some(bound) = input.bindings.get(&param.name).copied() else {
                        self.lowerer.errors.push(MirError::validation(
                            input.span,
                            "generic call signature has unresolved type parameter",
                        ));
                        return None;
                    };
                    type_args.push(bound);
                }
                ParamKind::Via => {
                    if let Some(&bound) = input.policy_bindings.get(&param.name) {
                        // Explicit forwarding already crossed the lexical boundary once.
                        policy_args.push(bound);
                    }
                }
                ParamKind::Magnitudo => {
                    let concrete = self.resolve_shape_param_arg(param, input, &mut carrier_sources)?;
                    shape_args.push(canonical_index(self.types(), concrete));
                }
            }
        }
        Some((type_args, shape_args, policy_args, carrier_sources))
    }

    /// Resolve one `magnitudo` parameter into its concrete canonicalizable
    /// index and record any hidden scalar runtime carrier source it requires.
    fn resolve_shape_param_arg(
        &mut self,
        param: &OrderedParam,
        input: &CallTypeArgsInput<'_>,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
    ) -> Option<IndexId> {
        let Some(bound) = input.shape_bindings.get(&param.name).copied() else {
            self.lowerer.errors.push(MirError::validation(
                input.span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let explicitly_supplied = input.explicit_shape_params.contains(&param.name);
        if explicitly_supplied
            && let IndexExpr::Param(symbol) = self.types().get_index(bound)
            && radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_some()
        {
            let Some(resolved) = resolve_parent_shape_binding(self.types(), bound, input.parent_shape_bindings) else {
                self.lowerer.errors.push(MirError::validation(
                    input.span,
                    "associated size projection has no checked witness",
                ));
                return None;
            };
            // Only scalar-witnessed size formals need an appended operand. A
            // tensor-axis witness is already available in the authored argument.
            if let Some(value) = literal_size_product(self.types(), resolved) {
                if param
                    .runtime_witness
                    .and_then(|w| scalar_parameter_of(self.types(), w))
                    .is_some()
                {
                    carrier_sources.push(RuntimeCarrierSource::Literal(value));
                }
            } else if super::index_contains_runtime_extent(self.types(), resolved, &mut FxHashSet::default())
                && param
                    .runtime_witness
                    .and_then(|w| scalar_parameter_of(self.types(), w))
                    .is_some()
            {
                let ForwardedCarrier::Found(CarrierOperand::Direct(MirOperand::Place(place))) =
                    self.forwarded_instance_carrier(input.caller, resolved, input.span)
                else {
                    self.lowerer.errors.push(MirError::validation(
                        input.span,
                        "runtime associated size projection has no executable carrier",
                    ));
                    return None;
                };
                let Some(function) = self
                    .function_index
                    .function(&self.lowerer.functions, input.caller)
                else {
                    return None;
                };
                let Some(position) = function
                    .params
                    .iter()
                    .position(|p| place == MirPlace::local(p.local))
                else {
                    return None;
                };
                carrier_sources.push(RuntimeCarrierSource::Parameter(u32::try_from(position).ok()?));
            } else if !super::index_contains_runtime_extent(self.types(), resolved, &mut FxHashSet::default()) {
                self.lowerer.errors.push(MirError::validation(
                    input.span,
                    "associated size projection has no checked witness",
                ));
                return None;
            }
            return Some(resolved);
        }
        let direct_source = if explicitly_supplied {
            direct_runtime_carrier_source(self.types(), bound)
        } else {
            None
        };
        let contains_runtime = super::index_contains_runtime_extent(self.types(), bound, &mut FxHashSet::default());
        let shape_input = ShapeParamInput { bound, explicitly_supplied, contains_runtime, direct_source };
        let concrete_index = self.resolve_concrete_shape_index(param, shape_input, input, carrier_sources)?;
        // Applied class types must keep the caller's index identity, even when a
        // separate hidden scalar formal supplies that index's runtime value.
        match finalize_shape_carrier(
            self.types(),
            param,
            concrete_index,
            shape_input,
            carrier_sources,
            match self.types().get_index(shape_input.bound) {
                IndexExpr::Param(name) => input
                    .parent_params
                    .iter()
                    .find(|p| p.name == *name)
                    .and_then(|p| p.runtime_witness)
                    .and_then(|w| scalar_parameter_of(self.types(), w)),
                _ => None,
            },
            matches!(shape_input.direct_source, Some(RuntimeCarrierSource::Binding(_)))
                && (input
                    .template_params
                    .iter()
                    .any(|p| applied_type_carries_size(self.types(), p.ty.semantic_id(), param.name))
                    || super::runtime_size_carrier::return_tensor_carries_size(
                        self.types(),
                        input.template_return.semantic_id(),
                        param.name,
                    )),
        ) {
            Ok(resolved) => Some(resolved),
            Err(message) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(input.span, message));
                None
            }
        }
    }

    /// Choose the initial concrete shape index for a size parameter before
    /// hidden scalar-carrier rebinding.
    fn resolve_concrete_shape_index(
        &mut self,
        param: &OrderedParam,
        shape_input: ShapeParamInput,
        input: &CallTypeArgsInput<'_>,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
    ) -> Option<IndexId> {
        let concrete = if shape_input.contains_runtime
            && input
                .template_params
                .iter()
                .any(|p| applied_type_carries_size(self.types(), p.ty.semantic_id(), param.name))
            && param
                .runtime_witness
                .is_some_and(|w| formal_runtime_witness(self.types(), w))
        {
            // An applied argument retains the caller's origin in its type. The
            // body reads the value through its own formal witness instead.
            Some(shape_input.bound)
        } else if shape_input.contains_runtime
            && shape_input.direct_source.is_some()
            && param
                .runtime_witness
                .is_some_and(|w| scalar_parameter_of(self.types(), w).is_some())
        {
            // Keep the original scalar origin until the carrier is recorded below.
            Some(shape_input.bound)
        } else if !shape_input.contains_runtime {
            resolve_parent_shape_binding(self.types(), shape_input.bound, input.parent_shape_bindings)
        } else if shape_input.explicitly_supplied {
            param.runtime_witness.or_else(|| {
                let source = shape_input.direct_source?;
                self.runtime_carrier_shape_index(input.authored_params, carrier_sources, source, input.span)
            })
        } else {
            formal_inferred_runtime_index(self.types(), param.runtime_witness, shape_input.bound)
        };
        if let Some(index) = concrete {
            return Some(index);
        }
        let message = if shape_input.contains_runtime {
            "runtime generic shape has no stable formal carrier witness"
        } else {
            "generic call signature has unresolved type parameter"
        };
        self.lowerer
            .errors
            .push(MirError::validation(input.span, message));
        None
    }

    /// Intern the stable scalar-parameter extent used by a shape carrier formal.
    /// The argument position follows authored parameters and earlier runtime sizes.
    fn runtime_carrier_shape_index(
        &mut self,
        authored_params: usize,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
        source: RuntimeCarrierSource,
        span: Span,
    ) -> Option<IndexId> {
        let parameter = authored_params
            .checked_add(carrier_sources.len())
            .and_then(|index| u32::try_from(index).ok());
        let Some(parameter) = parameter else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let Some(index) = find_scalar_parameter_index(self.types(), parameter) else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "missing pre-interned scalar shape carrier index"));
            return None;
        };
        carrier_sources.push(source);
        Some(index)
    }

    /// Partition explicit arguments by their encoded size marker, then bind each
    /// kind in declaration order. Either kind may be omitted for inference, but
    /// a supplied nonempty kind must cover every parameter of that kind. Kind,
    /// arity, and conflicting-type failures append one error and return `None`.
    #[allow(clippy::too_many_arguments)]
    fn bind_explicit_type_args(
        &mut self,
        caller_source: Option<DefId>,
        source: DefId,
        explicit_type_args: &[MirType],
        parent_policy_bindings: &MirPolicyBindings,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
        span: Span,
    ) -> Option<()> {
        if explicit_type_args.is_empty() {
            return Some(());
        }
        let Some(params) = self.templates.generic_param_order.get(&source).cloned() else {
            return Some(());
        };
        let type_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Typus)
            .collect();
        let shape_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .collect();
        let policy_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Via)
            .collect();
        // Type, size, and policy arguments have independent declaration-order positions.
        // Forwarded symbolic size/policy markers must not accidentally consume a
        // type parameter's slot.
        let mut type_args = Vec::new();
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        for &concrete in explicit_type_args {
            if self.explicit_arg_is_policy(concrete) {
                policy_args.push(concrete);
            } else if self.explicit_arg_is_size(concrete) {
                size_args.push(concrete);
            } else {
                type_args.push(concrete);
            }
        }
        for (param, concrete) in policy_params.iter().zip(policy_args.iter().copied()) {
            if let Some(word_sym) = self.explicit_policy_symbol(concrete, parent_policy_bindings) {
                policy_bindings.insert(param.name, word_sym);
            }
        }
        self.bind_explicit_size_args(caller_source, &shape_params, &size_args, shape_bindings, span)?;
        self.bind_explicit_typus_args(&type_params, &type_args, bindings, span)
    }

    fn explicit_policy_symbol(&self, concrete: MirType, parent_policy_bindings: &MirPolicyBindings) -> Option<Symbol> {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return None;
        };
        let marker = self.lowerer.interner.resolve(*sym);
        let word = radix_types::parse_explicit_policy(marker)?;
        if marker.starts_with(radix_types::RESOLVED_POLICY_MARKER) {
            return self.lowerer.interner.lookup(word);
        }
        if let Some(operand) = self.lowerer.interner.lookup(word)
            && let Some(&bound) = parent_policy_bindings.get(&operand)
        {
            return Some(bound);
        }
        self.lowerer.interner.lookup(word)
    }

    /// Bind explicitly supplied `magnitudo` arguments in declaration order.
    fn bind_explicit_size_args(
        &mut self,
        caller_source: Option<DefId>,
        shape_params: &[&OrderedParam],
        size_args: &[MirType],
        shape_bindings: &mut MirShapeBindings,
        span: Span,
    ) -> Option<()> {
        if size_args.is_empty() {
            return Some(());
        }
        if size_args.len() != shape_params.len() {
            self.lowerer.errors.push(MirError::validation(
                span,
                format!(
                    "generic call supplied {} size arguments for {} parameters",
                    size_args.len(),
                    shape_params.len()
                ),
            ));
            return None;
        }
        for (param, concrete) in shape_params.iter().zip(size_args.iter().copied()) {
            let index = match self.explicit_shape_witness(caller_source, concrete, span) {
                ExplicitShapeWitness::Found(index) => index,
                ExplicitShapeWitness::MissingReported => return None,
                ExplicitShapeWitness::MissingUnreported => {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic call type argument does not match parameter kind",
                    ));
                    return None;
                }
            };
            shape_bindings.insert(param.name, canonical_index(self.types(), index));
        }
        Some(())
    }

    /// Bind explicitly supplied `typus` arguments in declaration order, skipping
    /// explicit inference holes so later argument/destination witnesses solve them.
    fn bind_explicit_typus_args(
        &mut self,
        type_params: &[&OrderedParam],
        type_args: &[MirType],
        bindings: &mut MirGenericBindings,
        span: Span,
    ) -> Option<()> {
        if type_args.is_empty() {
            return Some(());
        }
        if type_args.len() != type_params.len() {
            self.lowerer.errors.push(MirError::validation(
                span,
                format!(
                    "generic call supplied {} type arguments for {} parameters",
                    type_args.len(),
                    type_params.len()
                ),
            ));
            return None;
        }
        for (param, concrete) in type_params.iter().zip(type_args.iter().copied()) {
            // A written inference hole (`id<_>(42)`) is an explicit omission, not a witness:
            // it occupies its slot for the arity check above, and the argument and destination
            // witnesses below solve it. Binding the unsolved hole here would conflict with
            // every later concrete witness for the same parameter.
            if matches!(
                self.types().get(concrete.semantic_id()),
                Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. }
            ) {
                continue;
            }
            if let Some(existing) = bindings.get(&param.name).copied() {
                if existing != concrete {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "explicit generic type argument conflicts with witness",
                    ));
                    return None;
                }
            } else {
                bindings.insert(param.name, concrete);
            }
        }
        Some(())
    }

    /// Compute the deterministic runtime projection carrier plan for `template`
    /// instantiated at `key`. Returns `None` if key metadata is malformed or
    /// parameter ordinals overflow.
    fn projection_carrier_plan(
        &self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
    ) -> Option<super::projection_carrier::ProjectionCarrierPlan> {
        let params = self.templates.generic_param_order.get(&key.source)?;
        let type_bindings = build_typus_bindings(params, &key.type_args)?;
        let ordinary_positions = ordinary_appended_carrier_positions(self.types(), params, key, template.params.len());
        let base_param_count = template
            .params
            .len()
            .checked_add(ordinary_positions.len())?;
        let existing_carriers = existing_ordinary_scalar_carriers(self.types(), params, &key.shape_args);
        super::projection_carrier::plan_projection_carriers(
            template,
            self.types(),
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &type_bindings,
            &existing_carriers,
            base_param_count,
        )
    }

    /// Materialize the hidden scalar carrier operands required by `template`'s
    /// runtime associated-size projections for one call inside `caller`.
    fn projection_carrier_operands(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<Vec<CarrierOperand>> {
        let Some(plan) = self.projection_carrier_plan(template, key) else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "associated size projection has no checked witness"));
            return None;
        };
        let mut operands = Vec::with_capacity(plan.appended_carriers.len());
        for (witness, _) in plan.appended_carriers {
            operands.push(self.projection_carrier_operand(caller, caller_source, witness, span)?);
        }
        Some(operands)
    }

    /// Resolve one runtime projection witness into an executable carrier operand
    /// in `caller`, preferring an already-forwarded parent carrier formal over
    /// direct caller-local lookup.
    fn projection_carrier_operand(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        witness: IndexId,
        span: Span,
    ) -> Option<CarrierOperand> {
        match self.forwarded_instance_carrier(caller, witness, span) {
            ForwardedCarrier::Found(operand) => return Some(operand),
            ForwardedCarrier::Failed => return None,
            ForwardedCarrier::NotForwarded => {}
        }
        match self.types().get_index(witness).clone() {
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Binding(binding), span)
                .map(CarrierOperand::Direct),
            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(parameter), span)
                .map(CarrierOperand::Direct),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
                self.caller_param_axis_carrier(caller, caller_source, parameter, axis, span)
            }
            IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis }) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Binding(binding), span)
                .map(|tensor| CarrierOperand::Axis { tensor, axis }),
            _ => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "runtime associated size projection has no executable carrier",
                ));
                None
            }
        }
    }

    /// When `caller` is itself a monomorphized instance carrying `witness` on a
    /// formal parameter (either a projection carrier or an ordinary size carrier),
    /// forward that formal rather than searching for an originating caller's local.
    fn forwarded_instance_carrier(&mut self, caller: MirFunctionId, witness: IndexId, span: Span) -> ForwardedCarrier {
        let Some((parent_key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == caller)
            .cloned()
        else {
            return ForwardedCarrier::NotForwarded;
        };
        if let Some(parent_template) = self.templates.templates.get(&parent_key.source).cloned()
            && let Some(parent_plan) = self.projection_carrier_plan(&parent_template, &parent_key)
            && let Some(&(_, formal)) = parent_plan
                .witness_params
                .iter()
                .find(|(candidate, _)| self.types().index_equals(*candidate, witness))
        {
            return match self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(formal), span)
                .map(CarrierOperand::Direct)
            {
                Some(operand) => ForwardedCarrier::Found(operand),
                None => ForwardedCarrier::Failed,
            };
        }
        let Some(parent_params) = self
            .templates
            .generic_param_order
            .get(&parent_key.source)
            .cloned()
        else {
            return ForwardedCarrier::NotForwarded;
        };
        for (param, &shape_arg) in parent_params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .zip(&parent_key.shape_args)
        {
            if !self.types().index_equals(shape_arg, witness) {
                continue;
            }
            if let Some(formal) = param
                .runtime_witness
                .and_then(|runtime| scalar_parameter_of(self.types(), runtime))
                .or_else(|| scalar_parameter_of(self.types(), shape_arg))
            {
                return match self
                    .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(formal), span)
                    .map(CarrierOperand::Direct)
                {
                    Some(operand) => ForwardedCarrier::Found(operand),
                    None => ForwardedCarrier::Failed,
                };
            }
            if let Some(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis })) = param
                .runtime_witness
                .map(|runtime| self.types().get_index(runtime).clone())
            {
                return match self.caller_param_axis_carrier(caller, Some(parent_key.source), parameter, axis, span) {
                    Some(operand) => ForwardedCarrier::Found(operand),
                    None => ForwardedCarrier::Failed,
                };
            }
        }
        ForwardedCarrier::NotForwarded
    }

    /// Build an axis-read carrier from a caller's formal tensor parameter.
    fn caller_param_axis_carrier(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        parameter: u32,
        axis: u32,
        span: Span,
    ) -> Option<CarrierOperand> {
        let Some(function) = self
            .function_index
            .function(&self.lowerer.functions, caller)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "runtime associated size projection has no executable carrier",
            ));
            return None;
        };
        let offset = usize::from(self.lowerer.unit.hir.items.iter().any(|item| {
            matches!(&item.kind, HirItemKind::Struct(s) if s.methods.iter().any(|m| Some(m.def_id) == caller_source))
        }));
        let Some(local) = usize::try_from(parameter)
            .ok()
            .and_then(|ordinal| ordinal.checked_add(offset))
            .and_then(|position| function.params.get(position))
            .map(|param| param.local)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "runtime associated size projection has no executable carrier",
            ));
            return None;
        };
        Some(CarrierOperand::Axis { tensor: MirOperand::Place(MirPlace::local(local)), axis })
    }

    /// Add the scalar formals referenced by runtime-size key terms and any
    /// runtime associated-size projections used by `template`'s generated shape
    /// checks. Ordinary carrier positions come from `ScalarParameter` in
    /// `shape_args`; projection carriers follow immediately in deterministic
    /// template order, and corresponding `TensorShapeCheck` `ShapeSize` operands
    /// are rewritten to `MirOperand::Place` reads of those formals.
    fn append_runtime_carrier_params(
        &mut self,
        template: &MirFunction,
        function: &mut MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> bool {
        let positions = self
            .templates
            .generic_param_order
            .get(&key.source)
            .map_or_else(Vec::new, |params| {
                ordinary_appended_carrier_positions(self.types(), params, key, function.params.len())
            });
        let Some(projection_plan) = self.projection_carrier_plan(template, key) else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "associated size projection has no checked witness"));
            return false;
        };
        let next_local = match function.locals.iter().map(|local| local.id.0).max() {
            Some(maximum) => maximum.checked_add(1),
            None => Some(0),
        };
        let Some(mut next_local) = next_local else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return false;
        };
        let ty = MirType::semantic(self.types().primitive(Primitive::Int));
        for position in positions.into_iter().chain(
            projection_plan
                .appended_carriers
                .iter()
                .map(|(_, pos)| *pos),
        ) {
            if position as usize != function.params.len() {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic call signature has unresolved type parameter",
                ));
                return false;
            }
            let local = MirLocalId(next_local);
            let Some(following_local) = next_local.checked_add(1) else {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic call signature has unresolved type parameter",
                ));
                return false;
            };
            next_local = following_local;
            function
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span: function.span });
            function
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span: function.span });
        }
        super::projection_carrier::rewrite_projection_shape_check_operands(
            self.types(),
            function,
            &projection_plan.symbol_params,
        );
        true
    }

    /// Resolve a hidden size carrier from the corresponding local or forwarded
    /// parameter in its caller. Missing storage is an unresolved witness, not
    /// permission to specialize using the caller's local identity.
    fn runtime_carrier_operand(
        &mut self,
        caller: MirFunctionId,
        source: RuntimeCarrierSource,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(function) = self
            .lowerer
            .functions
            .iter()
            .find(|function| function.id == caller)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let local = match source {
            RuntimeCarrierSource::Parameter(parameter) => function
                .params
                .get(parameter as usize)
                .map(|param| param.local),
            RuntimeCarrierSource::Binding(binding) => {
                // Inside a closure the size binding belongs to the enclosing function. The
                // environment carries it beside every captured value whose type names it, so
                // the carrier is read from that capture slot, matched by definition identity.
                if let Some(place) = self.closure_capture_place(caller, binding) {
                    return Some(MirOperand::Place(place));
                }
                let name = self.value_binding_symbol(binding);
                name.and_then(|name| {
                    function
                        .params
                        .iter()
                        .find(|param| param.name == Some(name))
                        .map(|param| param.local)
                        .or_else(|| {
                            function
                                .locals
                                .iter()
                                .find(|local| local.name == Some(name))
                                .map(|local| local.id)
                        })
                })
            }
            RuntimeCarrierSource::Literal(value) => {
                let value = i64::try_from(value).ok()?;
                return Some(MirOperand::Constant(MirConstant::Int(value)));
            }
        };
        let Some(local) = local else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "runtime size caller value has no MIR local"));
            return None;
        };
        Some(MirOperand::Place(MirPlace::local(local)))
    }

    /// The place a closure body reads its capture of `binding` through, or `None` when `caller`
    /// is not a closure or does not capture that definition. A shared capture addresses the
    /// cell's content, as every other read of that capture in the body does.
    fn closure_capture_place(&self, caller: MirFunctionId, binding: DefId) -> Option<MirPlace> {
        let environment = self
            .lowerer
            .closure_environments
            .iter()
            .find(|environment| environment.function == caller)?;
        let capture = environment
            .captures
            .iter()
            .find(|capture| capture.source == binding)?;
        let mut projections = vec![MirProjection::ClosureCapture { environment: environment.id, source: binding }];
        if capture.mode == radix_mir::MirCaptureMode::Shared {
            projections.push(MirProjection::SharedCell);
        }
        Some(MirPlace { base: MirPlaceBase::Local(environment.environment_local), projections })
    }

    /// Recover a local's source name by its resolved HIR identity, not by a global spelling guess.
    fn value_binding_symbol(&self, binding: DefId) -> Option<Symbol> {
        struct NameFinder {
            binding: DefId,
            name: Option<Symbol>,
        }
        impl radix_hir::visit::HirVisitor for NameFinder {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                if param.def_id == self.binding {
                    self.name = Some(param.name);
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.def_id == self.binding {
                    self.name = Some(local.name);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut finder = NameFinder { binding, name: None };
        finder.visit_program(self.lowerer.unit.hir);
        finder.name
    }

    /// Whether an explicit call argument is a `size` argument: the marker
    /// reaches MIR in the spelling of the lowered `Type::Param`.
    fn explicit_arg_is_size(&self, concrete: MirType) -> bool {
        self.explicit_size_of(concrete).is_some()
    }

    fn explicit_arg_is_policy(&self, concrete: MirType) -> bool {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return false;
        };
        radix_types::parse_explicit_policy(self.lowerer.interner.resolve(*sym)).is_some()
    }

    /// Decode the marker stored as a parameter-type symbol; ordinary types and
    /// unrecognized spellings return `None` without changing the arena.
    fn explicit_size_of(&self, concrete: MirType) -> Option<radix_types::ExplicitSize<'_>> {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return None;
        };
        radix_types::parse_explicit_size(self.lowerer.interner.resolve(*sym))
    }

    /// Find a value binding spelled `sym` for an explicit runtime size name.
    /// The whole-HIR visitor keeps the last matching parameter/local; only if
    /// none is found does it search the named top-level caller's parameters.
    /// This is a spelling-based lookup, not lexical scope reconstruction;
    /// `None` permits lookup of a symbolic size parameter instead.
    fn value_binding_named(&self, caller_source: Option<DefId>, sym: Symbol) -> Option<DefId> {
        // Visiting local initializers also finds bindings in nested expressions;
        // the scan does not stop at the first same-spelled declaration.
        struct LocalFinder {
            name: Symbol,
            found: Option<DefId>,
        }
        impl radix_hir::visit::HirVisitor for LocalFinder {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                if param.name == self.name {
                    self.found = Some(param.def_id);
                }
            }
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.name == self.name {
                    self.found = Some(local.def_id);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut finder = LocalFinder { name: sym, found: None };
        finder.visit_program(self.lowerer.unit.hir);
        finder.found.or_else(|| {
            caller_source.and_then(|source| {
                self.lowerer
                    .unit
                    .hir
                    .items
                    .iter()
                    .find(|item| item.def_id == source)
                    .and_then(|item| match &item.kind {
                        radix_hir::HirItemKind::Function(function) => function
                            .params
                            .iter()
                            .find(|p| p.name == sym)
                            .map(|p| p.def_id),
                        radix_hir::HirItemKind::Struct(_)
                        | radix_hir::HirItemKind::Enum(_)
                        | radix_hir::HirItemKind::Interface(_)
                        | radix_hir::HirItemKind::TypeAlias(_)
                        | radix_hir::HirItemKind::Schema(_)
                        | radix_hir::HirItemKind::Constant(_)
                        | radix_hir::HirItemKind::Import(_)
                        | radix_hir::HirItemKind::Space(_) => None,
                    })
            })
        })
    }

    /// Resolve an explicit size to an existing literal/tuple index, a recorded
    /// scalar-binding runtime witness, or a symbolic size parameter. Forwarded
    /// parameters remain rigid nodes until key derivation applies parent shapes.
    /// No arena entries are created here. The outcome records whether this
    /// lookup already diagnosed failure or leaves kind rejection to its caller.
    fn explicit_shape_witness(
        &mut self,
        caller_source: Option<DefId>,
        concrete: MirType,
        span: Span,
    ) -> ExplicitShapeWitness {
        let unresolved = |this: &mut Self| {
            this.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            ExplicitShapeWitness::MissingReported
        };
        let Some(size) = self.explicit_size_of(concrete) else {
            return ExplicitShapeWitness::MissingUnreported;
        };
        let name = match size {
            radix_types::ExplicitSize::Natural(value) => {
                return match find_literal_index(self.types(), value) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Shape(dims) => {
                return match find_literal_shape_index(self.types(), &dims) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Name(name) => name.to_owned(),
        };
        let Some(sym) = self.lowerer.interner.lookup(&name) else {
            return unresolved(self);
        };
        if radix_types::parse_assoc_size(&name).is_some() {
            return find_param_index(self.types(), sym).map_or_else(|| unresolved(self), ExplicitShapeWitness::Found);
        }
        if let Some(binding) = self.value_binding_named(caller_source, sym) {
            return self.lowerer.unit.shape_obligations.call_size_bindings.values().flatten()
                .find(|row| matches!(self.types().get_index(row.witness), IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(found)) if *found == binding))
                .map_or(ExplicitShapeWitness::MissingUnreported, |row| ExplicitShapeWitness::Found(row.witness));
        }
        if let Some(index) = find_param_index(self.types(), sym) {
            ExplicitShapeWitness::Found(index)
        } else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call type argument does not match parameter kind",
            ));
            ExplicitShapeWitness::MissingReported
        }
    }

    /// Reuse an exact key or transactionally stage and commit a substituted
    /// clone and its metadata. Fresh instances are pushed onto `self.worklist`
    /// only when commit succeeds. Type-only substitution precedes helper and
    /// edge-policy specialization; shape interning waits until the mutable
    /// finalization pass.
    ///
    /// The per-run key limit, ID-space exhaustion, and specialization failures
    /// append errors and yield `None` without mutating the worklist, function
    /// vector, function index, metadata table, or `next_id`. Missing
    /// source/order/type arguments also yield `None` with zero state changes.
    fn ensure_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<MirFunctionId> {
        let allocation = match self.worklist.begin_admission(key) {
            AdmissionPlan::Reuse(existing) => return Some(existing),
            AdmissionPlan::BudgetExceeded { limit } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("generic monomorphization limit exceeded ({limit})"),
                ));
                return None;
            }
            AdmissionPlan::IdSpaceExhausted => {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, "package MIR function id space is exhausted"));
                return None;
            }
            AdmissionPlan::Stage(allocation) => allocation,
        };
        let staged = self.stage_instance(template, key, allocation, span)?;
        self.commit_staged_instance(staged, span)
    }

    /// Build all artifacts for one candidate instance purely into a
    /// [`StagedInstance`]. Any early return drops the reservation and staged
    /// helper clones with zero mutation to `self.worklist`, `self.function_index`,
    /// `self.lowerer.functions`, or `self.lowerer.device_function_metadata`.
    fn stage_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        mut allocation: StagedAllocation<MirMonomorphizationKey>,
        span: Span,
    ) -> Option<StagedInstance> {
        let source = template.source?;
        let params = self.templates.generic_param_order.get(&source)?;
        let bindings = build_typus_bindings(params, &key.type_args)?;
        let policy_bindings = policy_bindings_for_key(params, &key.policy_args);

        let id = allocation.primary_id();
        let mut instance = template.clone();
        instance.id = id;
        let mut helpers = StagedHelpers::default();
        if !self.append_runtime_carrier_params(template, &mut instance, key, span) {
            return None;
        }
        if !self.substitute_function(&mut instance, &bindings, &policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(
            &mut instance,
            &bindings,
            &policy_bindings,
            span,
            &mut allocation,
            &mut helpers,
        ) {
            return None;
        }
        if !self.resolve_deferred_tensor_limes(template.id, key, &mut instance, span) {
            return None;
        }
        if !self.resolve_deferred_sort_directions(template.id, key, &mut instance, span) {
            return None;
        }
        if !self.resolve_deferred_tensor_policies(template.id, key, &mut instance, span) {
            return None;
        }
        let (device_metadata, prelaunch) = self.stage_prelaunch_instance(
            template.id,
            id,
            &bindings,
            &policy_bindings,
            &mut allocation,
            &mut helpers,
            span,
        )?;

        Some(StagedInstance { allocation, instance, helpers, device_metadata, prelaunch })
    }

    fn resolve_deferred_sort_directions(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::PendingSortDirection> = self
            .lowerer
            .deferred_sort_directions
            .iter()
            .filter(|pending| pending.function == template_id)
            .cloned()
            .collect();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return true;
        };
        for site in pending {
            let Some(ordinal) = via_param_ordinal(params, site.policy_param) else {
                self.lowerer.errors.push(MirError::unsupported(
                    site.span,
                    "deferred list sort direction policy does not name a via parameter",
                ));
                return false;
            };
            let Some(&policy_sym) = key.policy_args.get(ordinal) else {
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded list sort direction policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            let Some(descending) = super::runtime::sort_direction_descending(canonical_word) else {
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!("unknown list sort direction policy `{word}`"),
                ));
                return false;
            };
            if let Err(error) =
                super::tensor_edge::apply_deferred_sort_direction(function, site.destination, descending, span)
            {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    fn resolve_deferred_tensor_policies(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::PendingTensorPolicy> = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .filter(|pending| pending.function == template_id)
            .cloned()
            .collect();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return true;
        };
        for site in pending {
            let Some(ordinal) = via_param_ordinal(params, site.policy_param) else {
                self.lowerer.errors.push(MirError::validation(
                    site.span,
                    "deferred tensor policy does not name a via parameter",
                ));
                return false;
            };
            let Some(&policy_sym) = key.policy_args.get(ordinal) else {
                let kind = match site.op {
                    super::MirTensorPolicyOp::RopeLayout => "rope layout",
                    super::MirTensorPolicyOp::SoftmaxMask => "softmax mask",
                    super::MirTensorPolicyOp::AttentionMask => "attention mask",
                    super::MirTensorPolicyOp::Scatter => "scatter",
                };
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded {kind} policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    fn resolve_deferred_tensor_policies_with_bindings(
        &mut self,
        original_id: MirFunctionId,
        policy_bindings: &MirPolicyBindings,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::PendingTensorPolicy> = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .filter(|pending| pending.function == original_id)
            .cloned()
            .collect();
        for site in pending {
            let Some(&policy_sym) = policy_bindings.get(&site.policy_param) else {
                let kind = match site.op {
                    super::MirTensorPolicyOp::RopeLayout => "rope layout",
                    super::MirTensorPolicyOp::SoftmaxMask => "softmax mask",
                    super::MirTensorPolicyOp::AttentionMask => "attention mask",
                    super::MirTensorPolicyOp::Scatter => "scatter",
                };
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded {kind} policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    /// Stage the device-function metadata copy and optional specialized
    /// prelaunch check for a candidate instance without mutating committed state.
    #[allow(clippy::too_many_arguments)]
    fn stage_prelaunch_instance(
        &mut self,
        template_id: MirFunctionId,
        instance_id: MirFunctionId,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        helpers: &mut StagedHelpers,
        span: Span,
    ) -> Option<(Option<MirDeviceFunctionMetadata>, Option<MirFunction>)> {
        let Some(mut metadata) = self
            .lowerer
            .device_function_metadata
            .get(&template_id)
            .copied()
        else {
            return Some((None, None));
        };
        metadata.identity.parent = instance_id;
        let Some(prelaunch_tpl_id) = metadata.prelaunch else {
            return Some((Some(metadata), None));
        };
        let Some(mut prelaunch) = self
            .templates
            .prelaunch_templates
            .get(&prelaunch_tpl_id)
            .cloned()
        else {
            metadata.prelaunch = None;
            return Some((Some(metadata), None));
        };
        let Some(prelaunch_id) = allocation.reserve_aux_id() else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "package MIR function id space is exhausted"));
            return None;
        };
        prelaunch.id = prelaunch_id;
        if !self.substitute_function(&mut prelaunch, bindings, policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(&mut prelaunch, bindings, policy_bindings, span, allocation, helpers) {
            return None;
        }
        metadata.prelaunch = Some(prelaunch_id);
        Some((Some(metadata), Some(prelaunch)))
    }

    /// Atomically commit a fully staged instance bundle after validating the
    /// worklist reservation. All appends after `commit_admission` are infallible.
    fn commit_staged_instance(&mut self, staged: StagedInstance, span: Span) -> Option<MirFunctionId> {
        let StagedInstance { allocation, instance, helpers, device_metadata, prelaunch } = staged;
        let id = match self.worklist.commit_admission(allocation) {
            Ok(id) => id,
            Err(_) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, "monomorphization admission commit rejected"));
                return None;
            }
        };
        for (source, helper) in helpers.sources.into_iter().zip(helpers.functions) {
            self.helper_seed_clones.push((source, helper.id));
            self.function_index
                .insert(helper.id, self.lowerer.functions.len());
            self.lowerer.functions.push(helper);
        }
        self.function_index
            .insert(instance.id, self.lowerer.functions.len());
        self.lowerer.functions.push(instance);
        // Device-role rows are keyed by function id, so a minted instance
        // starts without the template's explicit facts. Copy (not move) the
        // template row with the instance as its parent — package
        // instantiation still reads the original template row.
        if let Some(prelaunch) = prelaunch {
            self.function_index
                .insert(prelaunch.id, self.lowerer.functions.len());
            self.lowerer.functions.push(prelaunch);
        }
        if let Some(metadata) = device_metadata {
            self.lowerer.device_function_metadata.insert(id, metadata);
        }
        Some(id)
    }

    /// Resolve deferred `limes<P>()` selectors in this concrete clone. The
    /// semantic discharge pass owns the checked provider rows; MIR only binds
    /// the actual generic type witness to its already validated dispatch.
    /// The original template ID selects pending sites even though the clone has
    /// a fresh function ID. Missing metadata/placeholders/providers append an
    /// error and return `false`; earlier replacements remain in the clone.
    fn resolve_deferred_tensor_limes(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending = self
            .lowerer
            .deferred_tensor_limes
            .iter()
            .copied()
            .filter(|pending| pending.function == template_id)
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source).cloned() else {
            self.lowerer.errors.push(MirError::unsupported(
                span,
                "deferred tensor edge resolution has no generic parameter metadata",
            ));
            return false;
        };
        let callback_ids = self
            .lowerer
            .functions
            .iter()
            .filter_map(|candidate| candidate.source.map(|source| (source, candidate.id)))
            .collect::<FxHashMap<_, _>>();

        for pending in pending {
            let PendingTensorLimesDispatch::Deferred { policy_type } = pending.dispatch else {
                continue;
            };
            let Some(symbol) = tensor_edge_policy_param_symbol(self.types(), policy_type) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy is not a generic type parameter",
                ));
                return false;
            };
            let Some(actual_policy) = via_param_ordinal(&params, symbol)
                .and_then(|ordinal| key.policy_args.get(ordinal))
                .and_then(|symbol| self.lowerer.tensor_edge_policy_type(*symbol))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy has no concrete specialization argument",
                ));
                return false;
            };

            let Some(dispatch) = self.resolve_deferred_limes_dispatch(function, &pending, actual_policy, &callback_ids)
            else {
                return false;
            };
            let Some(statement) = function
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.statements)
                .find(|statement| is_deferred_limes_placeholder(statement, pending.destination))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution placeholder changed during specialization",
                ));
                return false;
            };
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
                call.intrinsic = MirIntrinsic::TensorEdgePolicy(dispatch);
            }
        }
        true
    }

    /// Select exactly one analyzed provider matching policy identity, element
    /// identity, and tensor rank. Custom callbacks must already have lowered
    /// function IDs; absent optional transforms remain `None`. Missing/ambiguous
    /// providers, callbacks, or unresolved dispatch append an error and fail.
    fn resolve_deferred_limes_dispatch(
        &mut self,
        function: &MirFunction,
        pending: &PendingTensorLimes,
        actual_policy: TypeId,
        callback_ids: &FxHashMap<DefId, MirFunctionId>,
    ) -> Option<MirEdgePolicy> {
        let Some(call_return_ty) = deferred_limes_placeholder_return_ty(function, pending.destination) else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "deferred tensor edge resolution placeholder is missing from its concrete instance",
            ));
            return None;
        };
        let Some((element_type, rank)) = tensor_element_and_rank(self.types(), call_return_ty.semantic_id()) else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "deferred tensor edge resolution result is not a ranked tensor",
            ));
            return None;
        };
        let providers = self
            .lowerer
            .unit
            .tensor_edge_policies
            .provider_impls
            .iter()
            .copied()
            .filter(|provider| {
                same_type_identity(self.types(), provider.policy_type, actual_policy)
                    && same_type_identity(self.types(), provider.element_type, element_type)
                    && provider.rank == rank
            })
            .collect::<Vec<_>>();
        let [provider] = providers.as_slice() else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "generic tensor edge resolution specialization has no unique checked policy provider",
            ));
            return None;
        };
        let dispatch = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => MirEdgePolicy::Builtin(match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
            }),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
                let Some(remap) = callback_ids.get(&remap).copied() else {
                    self.lowerer.errors.push(MirError::unsupported(
                        pending.span,
                        "generic tensor edge resolution remap callback has no lowered function",
                    ));
                    return None;
                };
                let transform = match transform {
                    Some(def_id) => {
                        if let Some(function) = callback_ids.get(&def_id).copied() {
                            Some(function)
                        } else {
                            self.lowerer.errors.push(MirError::unsupported(
                                pending.span,
                                "generic tensor edge resolution transform callback has no lowered function",
                            ));
                            return None;
                        }
                    }
                    None => None,
                };
                MirEdgePolicy::Custom { policy_def, remap, transform }
            }
            radix_hir::ResolvedTensorEdgePolicy::Deferred { .. } => {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "generic tensor edge resolution provider remained deferred after specialization",
                ));
                return None;
            }
        };
        Some(dispatch)
    }

    /// Specialize direct calls to synthetic helpers whose declaration types
    /// still contain parameters (`source == None`). Definition substitution
    /// cannot patch these ID-based callees. Repeated calls in this function
    /// share a clone, while recursive descent starts a separate reuse map for
    /// each helper body; clones are staged into `staged_helpers` and committed
    /// only when the enclosing instance succeeds.
    ///
    /// This walk assumes the param-bearing helper call graph is acyclic: clones
    /// are staged only after their callees have been specialized. Acyclicity is
    /// not verified here. A `false` result propagates a recorded error.
    #[allow(clippy::too_many_arguments)]
    fn specialize_synthetic_callees(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> bool {
        let mut specialized: FxHashMap<MirFunctionId, MirFunctionId> = FxHashMap::default();
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if let MirStatementKind::Call { callee, .. } = &mut statement.kind
                    && !self.specialize_synthetic_callee(
                        callee,
                        bindings,
                        policy_bindings,
                        span,
                        &mut specialized,
                        allocation,
                        staged_helpers,
                    )
                {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.specialize_synthetic_callee(
                    callee,
                    bindings,
                    policy_bindings,
                    span,
                    &mut specialized,
                    allocation,
                    staged_helpers,
                )
            {
                return false;
            }
        }
        true
    }

    /// Patch one eligible helper call into the caller's staged reservation,
    /// leaving definitions, concrete helpers, source-owned functions, and
    /// missing IDs unchanged. A failed clone never mutates committed functions,
    /// `function_index`, or `worklist`.
    #[allow(clippy::too_many_arguments)]
    fn specialize_synthetic_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> bool {
        let MirCallee::Function(helper) = callee else {
            return true;
        };
        let helper = *helper;
        if let Some(&id) = specialized.get(&helper) {
            *callee = MirCallee::Function(id);
            return true;
        }
        let Some(candidate) = self
            .function_index
            .function(&self.lowerer.functions, helper)
        else {
            return true;
        };
        let has_deferred_tensor_policies = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .any(|pending| pending.function == helper);
        if candidate.source.is_some()
            || (!function_contains_param(self.types(), candidate) && !has_deferred_tensor_policies)
        {
            return true;
        }
        let mut clone = candidate.clone();
        let Some(id) = allocation.reserve_aux_id() else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "package MIR function id space is exhausted"));
            return false;
        };
        clone.id = id;
        if !self.substitute_function(&mut clone, bindings, policy_bindings, span) {
            return false;
        }
        if !self.specialize_synthetic_callees(&mut clone, bindings, policy_bindings, span, allocation, staged_helpers) {
            return false;
        }
        if has_deferred_tensor_policies
            && !self.resolve_deferred_tensor_policies_with_bindings(helper, policy_bindings, &mut clone, span)
        {
            return false;
        }
        staged_helpers.push(helper, clone);
        specialized.insert(helper, id);
        *callee = MirCallee::Function(id);
        true
    }

    /// Apply read-only type substitution to declarations and statement metadata,
    /// including definition callees on ordinary and failable calls. This is a
    /// partial mutation on failure, and missing interned types can remain
    /// deferred even on success; finalization must complete them before use.
    fn substitute_function(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        if let Err(error) =
            super::bounded_byte_instantiation::preserve_index_results(self.lowerer.types, function, bindings)
        {
            self.lowerer.errors.push(error);
            return false;
        }
        self.substitute_function_declarations(function, bindings, policy_bindings, span)
            && self.substitute_function_blocks(function, bindings, policy_bindings, span)
    }

    /// Substitute declaration-level types on parameters, locals, temps, and exits.
    fn substitute_function_declarations(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        for param in &mut function.params {
            if !self.substitute_ty_in_place(&mut param.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        for local in &mut function.locals {
            if !self.substitute_ty_in_place(&mut local.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        for temp in &mut function.temps {
            if !self.substitute_ty_in_place(&mut temp.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        if !self.substitute_ty_in_place(&mut function.return_ty, bindings, policy_bindings, span) {
            return false;
        }
        if let Some(error_ty) = &mut function.error_ty
            && !self.substitute_ty_in_place(error_ty, bindings, policy_bindings, span)
        {
            return false;
        }
        true
    }

    /// Substitute statement and `TryCall` terminator types across all blocks.
    fn substitute_function_blocks(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if !self.substitute_statement(statement, bindings, policy_bindings, span) {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.substitute_callee(callee, bindings, policy_bindings, span)
            {
                return false;
            }
        }
        true
    }

    /// Substitute the type-bearing statement payloads supported here. Built-in
    /// ordering witnesses become the compiler's three-way compare intrinsic;
    /// genus witnesses continue through definition-based contract dispatch.
    fn substitute_statement(
        &mut self,
        statement: &mut MirStatement,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => self.substitute_value(value, bindings, policy_bindings, span),
            MirStatementKind::Call { callee, destination, args }
                if self.is_builtin_ordering_call(callee, bindings, policy_bindings, span) =>
            {
                // Built-in and tuple ordering has no genus method to call.
                // Preserve the destination and operand order while replacing
                // the contract call with the compiler-supplied implementation.
                let destination = destination.take();
                let args = std::mem::take(args);
                let return_ty = MirType::semantic(self.types().primitive(Primitive::Int));
                statement.kind = MirStatementKind::RuntimeCall {
                    destination,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Compare),
                        args,
                        return_ty,
                    },
                };
                true
            }
            MirStatementKind::Call { callee, .. } => self.substitute_callee(callee, bindings, policy_bindings, span),
            MirStatementKind::RuntimeCall { call, .. } => {
                self.substitute_runtime_call(call, bindings, policy_bindings, span)
            }
            MirStatementKind::Construct { aggregate, .. } => {
                self.substitute_aggregate(aggregate, bindings, policy_bindings, span)
            }
        }
    }

    /// Substitute explicit type witnesses and resolve concrete contract methods.
    /// ID-based and indirect callees are untouched. A missing contract method
    /// can append an error while this returns `true`; the error list, not this
    /// boolean alone, determines whether the pass succeeded.
    fn substitute_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let MirCallee::Definition { source, type_args } = callee else {
            return true;
        };
        for type_arg in type_args.iter_mut() {
            // Marked size and policy arguments are not type bindings. Keep their
            // symbolic spellings so type substitution does not reject them as
            // unbound type parameters.
            if self.explicit_arg_is_size(*type_arg) || self.explicit_arg_is_policy(*type_arg) {
                continue;
            }
            *type_arg = match self.substitute_ty(*type_arg, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        if let Some(target) = self.bound_call_target(*source, type_args, span) {
            *callee = MirCallee::definition(target);
        }
        true
    }

    /// Whether the ordering contract's first witness substitutes to a concrete
    /// built-in/tuple ordering kind rather than a genus method. Missing or still
    /// generic witnesses return `false`; substitution may also append an error.
    fn is_builtin_ordering_call(
        &mut self,
        callee: &MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let MirCallee::Definition { source, type_args } = callee else {
            return false;
        };
        if self.types().ordering_contract != Some(*source) {
            return false;
        }
        let Some(witness) = type_args.first() else {
            return false;
        };
        let Some(witness) = self.substitute_ty(*witness, bindings, policy_bindings, span) else {
            return false;
        };
        let witness = witness.semantic_id();
        !type_contains_param(self.types(), witness)
            && struct_def_of(self.types(), witness).is_none()
            && radix_types::ordering::builtin_ordering_kind(self.types(), witness).is_some()
    }

    /// Resolve a contract method through the first concrete receiver witness.
    /// This consumes analyzed conformance rather than checking `implet` clauses
    /// again. `None` means unrelated/missing/generic metadata without an error,
    /// or a concrete witness with no matching genus method, which is diagnosed.
    fn bound_call_target(&mut self, source: DefId, type_args: &[MirType], span: Span) -> Option<DefId> {
        let method = *self.contracts.contract_methods.get(&source)?;
        let witness = type_args.first()?.semantic_id();
        if type_contains_param(self.types(), witness) {
            return None;
        }
        let genus = struct_def_of(self.types(), witness);
        let target = genus.and_then(|genus| self.contracts.genus_methods.get(&(genus, method)).copied());
        if target.is_none() {
            let witness = self.format_ty(MirType::semantic(witness));
            self.lowerer.errors.push(MirError::validation(
                span,
                format!("bound call witness {witness} declares no method for the contract"),
            ));
        }
        target
    }

    /// Substitute the value's result type only; operands and operation payloads
    /// are not recursively rewritten by this helper.
    fn substitute_value(
        &mut self,
        value: &mut MirValue,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match self.substitute_ty(value.ty, bindings, policy_bindings, span) {
            Some(ty) => {
                value.ty = ty;
                true
            }
            None => false,
        }
    }

    /// Substitute a runtime result type and, for conversions, the independent
    /// source/target types that backends cannot recover from the result alone.
    fn substitute_runtime_call(
        &mut self,
        call: &mut MirRuntimeCall,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        call.return_ty = match self.substitute_ty(call.return_ty, bindings, policy_bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        if let MirIntrinsic::RoutedContraction(contract) = &mut call.intrinsic {
            if !super::routed_contract_types(contract, |ty| {
                self.substitute_ty(MirType::semantic(ty), bindings, policy_bindings, span)
                    .map(MirType::semantic_id)
            }) {
                return false;
            }
        }
        if let MirIntrinsic::ScaledContraction(contract) = &mut call.intrinsic {
            if !super::scaled_contract_types(contract, |ty| {
                self.substitute_ty(MirType::semantic(ty), bindings, policy_bindings, span)
                    .map(MirType::semantic_id)
            }) {
                return false;
            }
        }
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            conversion.source_ty = match self.substitute_ty(conversion.source_ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
            conversion.target_ty = match self.substitute_ty(conversion.target_ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        true
    }

    /// Substitute an aggregate's nominal/result type, preserving its operands
    /// and field ordering. Operand storage types are handled by declarations.
    fn substitute_aggregate(
        &mut self,
        aggregate: &mut MirAggregate,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        aggregate.ty = match self.substitute_ty(aggregate.ty, bindings, policy_bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        true
    }

    /// Reuse an already-interned substitution without mutating the type arena.
    /// `Some(ty)` can still contain parameters when concrete metadata is absent;
    /// finalization retries with a mutable arena. Other generic errors append a
    /// validation error and return `None`.
    fn substitute_ty(
        &mut self,
        ty: MirType,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<MirType> {
        if !type_contains_param(self.types(), ty.semantic_id()) {
            return Some(ty);
        }
        match radix_mir::instantiate_existing_generic_type_with_policies(
            self.types(),
            ty,
            bindings,
            &MirShapeBindings::default(),
            policy_bindings,
            span,
            &self.field_types.type_index,
        ) {
            Ok(substituted) => Some(substituted),
            // The concrete instantiation is well formed but not interned yet.
            // Leave the param-bearing type in place: the finalize pass interns
            // the substituted types and re-substitutes this site.
            Err(error) if error.is_missing_metadata() => Some(ty),
            Err(error) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(error.span, error.message));
                None
            }
        }
    }

    /// In-place form of `substitute_ty` for declaration types; a failure is
    /// reported by `substitute_ty` and aborts the instance at the call site.
    fn substitute_ty_in_place(
        &mut self,
        ty: &mut MirType,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match self.substitute_ty(*ty, bindings, policy_bindings, span) {
            Some(substituted) => {
                *ty = substituted;
                true
            }
            None => false,
        }
    }

    /// Patch positional call records after inference releases function borrows.
    /// Missing locations or changed statement kinds are silently ignored. This
    /// also leaves cursor-stream intrinsics unchanged: their generator remains
    /// definition-addressed even though discovery has created its instance.
    fn apply_rewrites(&mut self, mut rewrites: Vec<Rewrite>) {
        rewrites.sort_by_key(|r| {
            (
                r.function.0,
                r.block_index,
                match r.location {
                    CallLocation::Statement(i) => i,
                    CallLocation::Terminator => usize::MAX,
                },
            )
        });
        for rewrite in rewrites.into_iter().rev() {
            let int_ty = MirType::semantic(self.lowerer.types.primitive(Primitive::Int));
            let Some(function) = self
                .function_index
                .function_mut(&mut self.lowerer.functions, rewrite.function)
            else {
                continue;
            };
            let mut prefix = Vec::new();
            let mut operands = Vec::new();
            for carrier in rewrite.shape_carriers {
                match carrier {
                    CarrierOperand::Direct(operand) => operands.push(operand),
                    CarrierOperand::Axis { tensor, axis } => {
                        let next = function
                            .temps
                            .iter()
                            .map(|t| t.id.0)
                            .max()
                            .map_or(0, |n| n + 1);
                        let integer = MirTempId(next);
                        function
                            .temps
                            .push(MirTemp { id: integer, ty: int_ty, span: rewrite.span });
                        prefix.push(MirStatement {
                            span: rewrite.span,
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::temp(integer)),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis {
                                        argument: 0,
                                        axis,
                                    }),
                                    args: vec![tensor],
                                    return_ty: int_ty,
                                },
                            },
                        });
                        operands.push(MirOperand::Temp(integer));
                    }
                }
            }
            let Some(block) = function.blocks.get_mut(rewrite.block_index) else {
                continue;
            };
            let insertion = match rewrite.location {
                CallLocation::Statement(index) => {
                    if let Some(MirStatement { kind: MirStatementKind::Call { callee, args, .. }, .. }) =
                        block.statements.get_mut(index)
                    {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(operands);
                    }
                    index
                }
                CallLocation::Terminator => {
                    if let MirTerminatorKind::TryCall { callee, args, .. } = &mut block.terminator.kind {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(operands);
                    }
                    block.statements.len()
                }
            };
            block.statements.splice(insertion..insertion, prefix);
        }
    }

    /// Retain only templates transitively named by kept definition calls.
    /// All non-template functions survive. This compacts the function vector,
    /// so the positional function index must not be used afterward.
    fn remove_templates(&mut self) {
        let mut template_ids = self
            .templates
            .templates
            .values()
            .map(|function| function.id)
            .collect::<FxHashSet<_>>();
        template_ids.extend(self.templates.prelaunch_templates.keys().copied());
        // A call site whose caller is param-polymorphic keeps the template's
        // source `DefId` (see `seed_worklist`), and the runner resolves a
        // `Definition` callee through that index. Dropping a still-referenced
        // template would leave the call with no function to run, so those are
        // retained. A concrete instance of the same source is appended after
        // its template, so the `DefId` index still prefers the concrete one.
        let retained_sources = self.referenced_template_sources(&template_ids);
        let retained_prelaunch_ids: FxHashSet<MirFunctionId> = retained_sources
            .iter()
            .filter_map(|source| self.templates.templates.get(source))
            .filter_map(|template| self.lowerer.device_function_metadata.get(&template.id))
            .filter_map(|metadata| metadata.prelaunch)
            .collect();
        self.lowerer.functions.retain(|function| {
            !template_ids.contains(&function.id)
                || function
                    .source
                    .is_some_and(|source| retained_sources.contains(&source))
                || retained_prelaunch_ids.contains(&function.id)
        });
    }

    /// Source defs of templates that a kept function still names. Non-template
    /// functions seed the set and a retained template contributes its own
    /// callees, so a helper-to-helper chain survives as a chain.
    fn referenced_template_sources(&self, template_ids: &FxHashSet<MirFunctionId>) -> FxHashSet<DefId> {
        let mut retained_sources = FxHashSet::default();
        let mut pending: Vec<&MirFunction> = self
            .lowerer
            .functions
            .iter()
            .filter(|function| !template_ids.contains(&function.id))
            .collect();
        let mut scanned = 0;
        while let Some(function) = pending.get(scanned) {
            let sources = definition_callee_sources(function);
            scanned += 1;
            for source in sources {
                if !self.templates.templates.contains_key(&source) || !retained_sources.insert(source) {
                    continue;
                }
                if let Some(function) = self
                    .lowerer
                    .functions
                    .iter()
                    .find(|candidate| candidate.source == Some(source))
                {
                    pending.push(function);
                }
            }
        }
        retained_sources
    }

    /// Recover a call operand's witness type from the captured scope or constant
    /// representation. Unknown storage/value/function IDs append an error and
    /// return `None`; place projections can also be unsupported here.
    fn operand_ty(&mut self, operand: &MirOperand, scope: &FunctionTypeScope, span: Span) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_ty(place, scope, span),
            MirOperand::Temp(id) => scope.temps.get(id).copied().or_else(|| {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, format!("undefined temp t{}", id.0)));
                None
            }),
            MirOperand::Value(id) => scope.values.get(id).copied().or_else(|| {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, format!("undefined value v{}", id.0)));
                None
            }),
            MirOperand::Constant(constant) => self.constant_ty(constant, span),
        }
    }

    /// Follow projections from a declared local/temp type. `None` always follows
    /// a missing-base or projection diagnostic; this lookup does not infer a
    /// replacement type from a call's expected signature.
    fn place_ty(&mut self, place: &MirPlace, scope: &FunctionTypeScope, span: Span) -> Option<MirType> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => scope.locals.get(&id).copied().or_else(|| {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, format!("undefined local l{}", id.0)));
                None
            }),
            MirPlaceBase::Temp(id) => scope.temps.get(&id).copied().or_else(|| {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, format!("undefined temp t{}", id.0)));
                None
            }),
        }?;
        for projection in &place.projections {
            ty = self.projection_ty(ty, projection, span)?;
        }
        Some(ty)
    }

    /// Compute the supported projection's result type for witness inference.
    /// Shared cells keep the base type; index operations use the common MIR type
    /// helper. Variant/capture/vector/matrix projections fail with explicit
    /// diagnostics rather than approximating an element or field type.
    fn projection_ty(&mut self, base_ty: MirType, projection: &MirProjection, span: Span) -> Option<MirType> {
        match projection {
            MirProjection::Field(field) => self.field_projection_ty(base_ty, *field, span),
            MirProjection::Index(_) | MirProjection::ProvenIndex(_) => {
                index_projection_result_ty(base_ty, self.types())
                    .map_err(|err| {
                        self.lowerer
                            .errors
                            .push(MirError::validation(span, err.to_string()));
                    })
                    .ok()
            }
            MirProjection::VariantField { .. } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through variant-field projections is unsupported",
                ));
                None
            }
            MirProjection::ClosureCapture { environment, source } => self
                .lowerer
                .closure_environments
                .iter()
                .find(|descriptor| descriptor.id == *environment)
                .and_then(|descriptor| {
                    descriptor
                        .captures
                        .iter()
                        .find(|capture| capture.source == *source)
                })
                .map(|capture| capture.ty)
                .or_else(|| {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization closure capture is missing its environment type",
                    ));
                    None
                }),
            MirProjection::SharedCell => Some(base_ty),
            MirProjection::VectorLane(_) => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through vector-lane projections is unsupported",
                ));
                None
            }
            MirProjection::MatrixCell { .. } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through matrix-cell projections is unsupported",
                ));
                None
            }
            MirProjection::ComplexPart(_) => self
                .types()
                .complex_component(base_ty.semantic_id())
                .map(MirType::semantic),
        }
    }

    /// Read retained struct-field metadata, following aliases and substituting
    /// applied type and size arguments. Unknown fields and non-struct bases are
    /// diagnosed; references are not implicitly normalized by this lookup.
    ///
    /// WHY: structural records are a deliberate non-goal in this witness
    /// lookup. Validation accepts record field projection, so record reads in
    /// ordinary code lower and run; only generic-call witness inference refuses
    /// them. No source in the tree projects a record field at a generic-call
    /// witness — the simulations' tensor-bearing aggregates are nominal
    /// classes — so a `Type::Record` arm needs a reproducing source first
    /// (pinned by `record_field_at_generic_call_witness_fails_closed`).
    fn field_projection_ty(&mut self, base_ty: MirType, field: Symbol, span: Span) -> Option<MirType> {
        match self.types().get(base_ty.semantic_id()) {
            Type::Struct(def_id) => self
                .field_types
                .struct_fields
                .get(def_id)
                .and_then(|fields| fields.get(&field))
                .copied()
                .or_else(|| {
                    self.lowerer
                        .errors
                        .push(MirError::validation(span, format!("unknown struct field symbol #{}", field.0)));
                    None
                }),
            Type::Applied(base, args) => {
                let Type::Struct(def_id) = self.types().get(*base) else {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field base is not a struct",
                    ));
                    return None;
                };
                let Some(params) = self.lowerer.struct_type_params.get(def_id) else {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field is missing parameters",
                    ));
                    return None;
                };
                if params.len() != args.len() {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field argument count mismatch",
                    ));
                    return None;
                }
                let mut type_bindings = MirGenericBindings::default();
                let mut shape_bindings = MirShapeBindings::default();
                for (param, arg) in params.iter().zip(args) {
                    match arg {
                        radix_types::AppliedArg::Type(ty) => {
                            type_bindings.insert(*param, MirType::semantic(*ty));
                        }
                        radix_types::AppliedArg::Size(index) => {
                            shape_bindings.insert(*param, *index);
                        }
                        radix_types::AppliedArg::Policy(_) => {}
                    }
                }
                let raw_ty = self.field_projection_ty(MirType::semantic(*base), field, span)?;
                instantiate_existing_generic_type_with_index(
                    self.types(),
                    raw_ty,
                    &type_bindings,
                    &shape_bindings,
                    span,
                    &self.field_types.type_index,
                )
                .map_err(|error| {
                    self.lowerer
                        .errors
                        .push(MirError::validation(error.span, error.message));
                })
                .ok()
            }
            Type::Alias(_, target) => self.field_projection_ty(MirType::semantic(*target), field, span),
            _ => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization field projection base is not a struct",
                ));
                None
            }
        }
    }

    /// Recover the witness convention used for untyped constants. Unsigned and
    /// unbounded integers prefer existing analyzed widths, falling back to
    /// `numerus`; shape-size constants use `fractus`. Function constants currently
    /// contribute the target's return type, not a reconstructed function type.
    /// An unknown function ID appends an error and returns `None`.
    fn constant_ty(&mut self, constant: &MirConstant, span: Span) -> Option<MirType> {
        let primitive = match constant {
            MirConstant::Int(_) => Primitive::Int,
            MirConstant::UInt(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Int, radix_semantic::NumericWidth::U64)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Int)),
                ));
            }
            // An exact bignum constant is the unbounded integer.
            MirConstant::Magnus(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Int, radix_semantic::NumericWidth::Inf)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Int)),
                ));
            }
            MirConstant::Rational { .. } => {
                return self
                    .lowerer
                    .unit
                    .types
                    .find_interned(&radix_types::Type::Rational)
                    .map(MirType::semantic);
            }
            MirConstant::Decimal { bits, scale, .. } => {
                let width = radix_semantic::NumericWidth::decimal_bits(*bits, *scale)?;
                return self
                    .lowerer
                    .unit
                    .types
                    .find_sized_numeric(Primitive::Int, width)
                    .or_else(|| {
                        (width == radix_semantic::NumericWidth::D64)
                            .then(|| {
                                self.lowerer
                                    .unit
                                    .types
                                    .find_interned(&radix_types::Type::Primitive(Primitive::Decimal))
                            })
                            .flatten()
                    })
                    .map(MirType::semantic);
            }
            MirConstant::Bool(_) => Primitive::Bool,
            MirConstant::Unit => Primitive::Void,
            MirConstant::String(_) => Primitive::String,
            MirConstant::Ascii(_) => Primitive::Ascii,
            MirConstant::Nil => Primitive::None,
            MirConstant::Bytes(_) => Primitive::Bytes,
            MirConstant::Regex { .. } => Primitive::Regex,
            MirConstant::Function(id) => {
                return self
                    .function_index
                    .function(&self.lowerer.functions, *id)
                    .map(|function| function.return_ty)
                    .or_else(|| {
                        self.lowerer
                            .errors
                            .push(MirError::validation(span, format!("unknown function f{}", id.0)));
                        None
                    });
            }
            // A shape-size scalar is a float-sized compile-time value.
            MirConstant::Float(_) | MirConstant::ShapeSize { .. } => Primitive::Float,
        };
        Some(MirType::semantic(self.lowerer.types.primitive(primitive)))
    }

    /// Test original-template identity, not source identity: clones retain the
    /// same source definition but must still be eligible for worklist scanning.
    fn is_template_function(&self, function: &MirFunction) -> bool {
        self.templates
            .templates
            .values()
            .any(|template| template.id == function.id)
    }

    /// Borrow the lowering arena read-only throughout discovery; new semantic
    /// types are reserved for the later mutable finalization pass.
    fn types(&self) -> &TypeTable {
        self.lowerer.types
    }

    /// Render an inference diagnostic using the matching resolver and interner;
    /// definitions without symbols receive a numeric `def` fallback name.
    fn format_ty(&self, ty: MirType) -> String {
        radix_semantic::format_faber_type(ty.semantic_id(), self.types(), self.lowerer.interner, &|def_id| {
            self.lowerer.unit.resolver.get_symbol(def_id).map_or_else(
                || format!("def{}", def_id.0),
                |symbol| self.lowerer.interner.resolve(symbol.name).to_owned(),
            )
        })
    }
}

/// Mutable call-argument binding tables threaded through argument witness
/// matching and shape-check retry.
struct CallBindingContext<'a> {
    params: &'a [OrderedParam],
    bindings: &'a mut MirGenericBindings,
    shape_bindings: &'a mut MirShapeBindings,
    policy_bindings: &'a mut MirPolicyBindings,
    parent_shape_bindings: &'a MirShapeBindings,
}

/// Borrowed inputs for serializing solved bindings into declaration-ordered
/// key arguments and hidden runtime size carriers.
struct CallTypeArgsInput<'a> {
    params: &'a [OrderedParam],
    bindings: &'a MirGenericBindings,
    shape_bindings: &'a MirShapeBindings,
    policy_bindings: &'a MirPolicyBindings,
    parent_shape_bindings: &'a MirShapeBindings,
    parent_params: &'a [OrderedParam],
    explicit_shape_params: &'a FxHashSet<Symbol>,
    template_params: &'a [MirParam],
    template_return: MirType,
    authored_params: usize,
    span: Span,
    caller: MirFunctionId,
}

/// Whether a formal contains this size as an applied class argument. Such an
/// argument's type retains its caller origin even when a tensor witnesses it.
fn applied_type_carries_size(types: &TypeTable, ty: TypeId, name: Symbol) -> bool {
    match types.get(ty) {
        Type::Applied(_, args) => args.iter().any(|arg| match arg {
            radix_types::AppliedArg::Size(index) => {
                matches!(types.get_index(*index), IndexExpr::Param(n) if *n == name)
            }
            radix_types::AppliedArg::Type(inner) => applied_type_carries_size(types, *inner, name),
            radix_types::AppliedArg::Policy(_) => false,
        }),
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Array(inner) => {
            applied_type_carries_size(types, *inner, name)
        }
        Type::Tuple(items) => items
            .iter()
            .any(|inner| applied_type_carries_size(types, *inner, name)),
        _ => false,
    }
}

/// Per-parameter classification computed before resolving a `magnitudo`
/// parameter's concrete index and hidden carrier source.
#[derive(Clone, Copy)]
struct ShapeParamInput {
    bound: IndexId,
    explicitly_supplied: bool,
    contains_runtime: bool,
    direct_source: Option<RuntimeCarrierSource>,
}

/// Build declaration-ordered `typus` bindings from a key's `type_args`.
/// Returns `None` if `type_args` supplies fewer arguments than declared `typus`
/// parameters.
fn build_typus_bindings(params: &[OrderedParam], type_args: &[MirType]) -> Option<MirGenericBindings> {
    let mut bindings = MirGenericBindings::default();
    let mut args = type_args.iter();
    for param in params {
        if param.kind == ParamKind::Typus {
            bindings.insert(param.name, *args.next()?);
        }
    }
    Some(bindings)
}

/// Extract the parameter ordinal when `index` is a `ScalarParameter` runtime
/// extent.
fn scalar_parameter_of(types: &TypeTable, index: IndexId) -> Option<u32> {
    let IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) = types.get_index(index) else {
        return None;
    };
    Some(*parameter)
}

/// Sorted, deduplicated hidden-formal parameter positions required by ordinary
/// `magnitudo` arguments in `key.shape_args` beyond `template_param_count`.
fn ordinary_appended_carrier_positions(
    types: &TypeTable,
    params: &[OrderedParam],
    key: &MirMonomorphizationKey,
    template_param_count: usize,
) -> Vec<u32> {
    let visible_sizes = params
        .iter()
        .filter(|param| param.kind == ParamKind::Magnitudo)
        .count();
    let mut positions = key
        .shape_args
        .iter()
        .take(visible_sizes)
        .filter_map(|shape| scalar_parameter_of(types, *shape))
        .filter(|parameter| (*parameter as usize) >= template_param_count)
        .collect::<Vec<_>>();
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// Ordinary hidden scalar formals already carrying runtime witnesses for
/// `params` in `shape_args`, eligible for reuse by runtime projections that
/// resolve to the exact same witness.
fn existing_ordinary_scalar_carriers(
    types: &TypeTable,
    params: &[OrderedParam],
    shape_args: &[IndexId],
) -> Vec<(IndexId, u32)> {
    let mut carriers = Vec::new();
    for (param, &shape_arg) in params
        .iter()
        .filter(|param| param.kind == ParamKind::Magnitudo)
        .zip(shape_args)
    {
        let Some(formal) = param
            .runtime_witness
            .and_then(|witness| scalar_parameter_of(types, witness))
        else {
            continue;
        };
        if super::index_contains_runtime_extent(types, shape_arg, &mut FxHashSet::default())
            && !carriers
                .iter()
                .any(|(existing, _)| types.index_equals(*existing, shape_arg))
        {
            carriers.push((shape_arg, formal));
        }
    }
    carriers
}

/// Recover a direct hidden-carrier source from an explicitly supplied runtime
/// size index.
fn direct_runtime_carrier_source(types: &TypeTable, bound: IndexId) -> Option<RuntimeCarrierSource> {
    match types.get_index(bound) {
        IndexExpr::Runtime(extent) => match extent {
            RuntimeExtentId::ScalarBinding(binding) => Some(RuntimeCarrierSource::Binding(*binding)),
            RuntimeExtentId::ScalarParameter { parameter } => Some(RuntimeCarrierSource::Parameter(*parameter)),
            RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. }
            | RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentElementAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. }
            | RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterFieldAxis { .. }
            | RuntimeExtentId::FunctionParameterElementAxis { .. }
            | RuntimeExtentId::TensorBindingElementAxis { .. } => None,
        },
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Choose the concrete shape key index for an inferred runtime-bearing size
/// parameter. Aggregate-carried field axes keep the caller's own index; direct
/// parameter axes use the callee's stable formal witness.
fn formal_inferred_runtime_index(
    types: &TypeTable,
    runtime_witness: Option<IndexId>,
    bound: IndexId,
) -> Option<IndexId> {
    let witness = runtime_witness?;
    if !formal_runtime_witness(types, witness) {
        return None;
    }
    if formal_witness_is_field_axis(types, witness) {
        // The size rides inside an aggregate argument, so no formal-axis
        // wildcard can bridge the caller's runtime origin to the callee's
        // witness. Key by the caller's own index: the instance parameter then
        // carries the same applied size as the argument it receives.
        Some(bound)
    } else {
        Some(witness)
    }
}

/// Bind hidden scalar carrier sources for `param` and verify that an inferred
/// parent scalar parameter has a stable formal carrier witness.
fn finalize_shape_carrier(
    types: &TypeTable,
    param: &OrderedParam,
    mut concrete_index: IndexId,
    shape_input: ShapeParamInput,
    carrier_sources: &mut Vec<RuntimeCarrierSource>,
    parent_formal: Option<u32>,
    preserve_applied_origin: bool,
) -> Result<IndexId, &'static str> {
    let formal_scalar = param
        .runtime_witness
        .filter(|witness| scalar_parameter_of(types, *witness).is_some());
    let parent_scalar = scalar_parameter_of(types, concrete_index);

    if let Some(formal) = formal_scalar {
        if let Some(source) = shape_input.direct_source {
            carrier_sources.push(source);
            if !preserve_applied_origin {
                concrete_index = formal;
            }
        } else if let Some(parameter) = parent_formal
            && super::index_contains_runtime_extent(types, concrete_index, &mut FxHashSet::default())
        {
            carrier_sources.push(RuntimeCarrierSource::Parameter(parameter));
        } else if shape_input.explicitly_supplied
            && !shape_input.contains_runtime
            && let Some(parameter) = parent_scalar
        {
            carrier_sources.push(RuntimeCarrierSource::Parameter(parameter));
            concrete_index = formal;
        } else if !shape_input.contains_runtime
            && let Some(value) = literal_size_product(types, concrete_index)
        {
            carrier_sources.push(RuntimeCarrierSource::Literal(value));
        }
    }

    if !shape_input.explicitly_supplied && parent_scalar.is_some() {
        let Some(witness) = param
            .runtime_witness
            .filter(|witness| formal_runtime_witness(types, *witness))
        else {
            return Err("runtime generic shape has no stable formal carrier witness");
        };
        concrete_index = witness;
    }

    Ok(concrete_index)
}

impl FunctionTypeScope {
    /// Snapshot declared storage types with no assignment results yet. Parameters
    /// are represented by their local slots, so the local table supplies them.
    fn from_function(function: &MirFunction) -> Self {
        Self {
            locals: function
                .locals
                .iter()
                .map(|local| (local.id, local.ty))
                .collect(),
            temps: function
                .temps
                .iter()
                .map(|temp| (temp.id, temp.ty))
                .collect(),
            values: FxHashMap::default(),
        }
    }
}

/// Select the independent argument namespace for a generic declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    /// Semantic type argument, stored in a key's `type_args`.
    Typus,
    /// Size/shape index argument, stored in a key's `shape_args`.
    Magnitudo,
    /// Compile-time policy argument (`via V`), specialized ahead of MIR.
    Via,
}

/// One generic parameter in source declaration order, with its kind.
#[derive(Debug, Clone, Copy)]
struct OrderedParam {
    /// Parameter name in the analyzed interner; bindings are keyed by this symbol.
    name: Symbol,
    kind: ParamKind,
    /// Analyzed formal carrier for a runtime size; `None` before enrichment or
    /// when no carrier was recorded. Literal size bindings do not require one.
    runtime_witness: Option<IndexId>,
}

fn via_param_ordinal(params: &[OrderedParam], name: Symbol) -> Option<usize> {
    params
        .iter()
        .filter(|param| param.kind == ParamKind::Via)
        .position(|param| param.name == name)
}

fn policy_bindings_for_key(params: &[OrderedParam], policy_args: &[Symbol]) -> MirPolicyBindings {
    params
        .iter()
        .filter(|param| param.kind == ParamKind::Via)
        .zip(policy_args.iter().copied())
        .map(|(param, policy)| (param.name, policy))
        .collect()
}

/// Zip size-only arguments with size parameters in declaration order. Excess
/// arguments are ignored and missing trailing arguments remain unbound; this
/// helper does not validate key arity. Missing arguments are diagnosed only
/// if a later substitution or survivor check encounters an unresolved use.
fn shape_bindings_for_key(params: &[OrderedParam], shape_args: &[IndexId]) -> MirShapeBindings {
    params
        .iter()
        .filter(|param| param.kind == ParamKind::Magnitudo)
        .zip(shape_args.iter().copied())
        .map(|(param, shape)| (param.name, shape))
        .collect()
}

/// Zip type-only arguments with type parameters in declaration order, matching
/// `MonomorphizationState::ensure_instance`. Excess arguments are ignored and
/// missing trailing arguments remain unbound; this helper is not an arity check.
fn type_bindings_for_key(params: &[OrderedParam], type_args: &[MirType]) -> MirGenericBindings {
    params
        .iter()
        .filter(|param| param.kind == ParamKind::Typus)
        .zip(type_args.iter().copied())
        .map(|(param, ty)| (param.name, ty))
        .collect()
}

/// Index locally declared interface method names and genus method definitions.
/// Imported ordering-contract identity is added separately during initialization;
/// this table builder does not perform conformance checking.
fn contract_dispatch_tables(
    hir: &radix_hir::HirModule,
) -> (FxHashMap<DefId, Symbol>, FxHashMap<(DefId, Symbol), DefId>) {
    let mut contract_methods = FxHashMap::default();
    let mut genus_methods = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    contract_methods.insert(method.def_id, method.name);
                }
            }
            radix_hir::HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    genus_methods.insert((item.def_id, method.func.name), method.def_id);
                }
            }
            radix_hir::HirItemKind::Function(_)
            | radix_hir::HirItemKind::Enum(_)
            | radix_hir::HirItemKind::TypeAlias(_)
            | radix_hir::HirItemKind::Schema(_)
            | radix_hir::HirItemKind::Constant(_)
            | radix_hir::HirItemKind::Import(_)
            | radix_hir::HirItemKind::Space(_) => {}
        }
    }
    (contract_methods, genus_methods)
}

/// Extract a genus definition through reference markers and applied-type bases.
/// Aliases and non-struct witnesses return `None`; no type table is mutated.
fn struct_def_of(types: &TypeTable, ty: TypeId) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) => struct_def_of(types, *inner),
        Type::Applied(base, _) => struct_def_of(types, *base),
        _ => None,
    }
}

/// Collect nonempty generic lists for functions and genus methods. Methods use
/// non-shadowed genus parameters first, then their own parameters. Other item
/// kinds do not create entries; formal runtime witnesses are enriched later.
fn generic_param_order(hir: &radix_hir::HirModule) -> FxHashMap<DefId, Vec<OrderedParam>> {
    let mut order = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !function.field_walk_template => {
                let params = generic_param_names(&function.type_params);
                if !params.is_empty() {
                    order.insert(item.def_id, params);
                }
            }
            HirItemKind::Function(_) => {}
            HirItemKind::Struct(strukt) => collect_struct_method_generic_params(strukt, &mut order),
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_)
            | HirItemKind::Space(_) => {}
        }
    }
    order
}

/// Collect non-shadowed class parameters followed by method-local parameters
/// for each method on `strukt`.
fn collect_struct_method_generic_params(
    strukt: &radix_hir::HirStruct,
    order: &mut FxHashMap<DefId, Vec<OrderedParam>>,
) {
    let class_params = generic_param_names(&strukt.type_params);
    for method in &strukt.methods {
        let method_params = generic_param_names(&method.func.type_params);
        // A method generic shadows the class parameter with the same name.
        let mut params: Vec<OrderedParam> = class_params
            .iter()
            .filter(|class_param| {
                !method_params
                    .iter()
                    .any(|method_param| method_param.name == class_param.name)
            })
            .copied()
            .collect();
        params.extend(method_params);
        if !params.is_empty() {
            order.insert(method.def_id, params);
        }
    }
}

/// Resolve a nested call's shape through its parent instance without interning.
///
/// All IDs and binding symbols must belong to `types` and its companion interner.
/// Literals/runtime origins pass through; parameters follow parent bindings.
/// Changed tuples/arithmetic terms must already exist in the index arena, and
/// folded arithmetic must have an existing literal node. Unchanged expressions
/// are preserved rather than evaluated again.
///
/// `None` means an unbound/self-bound parameter, inference hole, unspecified
/// term, failed arithmetic, or absent interned result. No diagnostic is emitted.
/// Binding chains must not contain indirect cycles: only a direct self-binding
/// is guarded, and indirect cycle freedom is not verified here. Runtime values
/// are never read; key construction chooses the callee's stable formal witness
/// for runtime-bearing sizes, except an aggregate-carried size, whose instance
/// keeps the caller's own index instead.
pub(super) fn resolve_parent_shape_binding(
    types: &TypeTable,
    shape: IndexId,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    match types.get_index(shape) {
        IndexExpr::Literal(_) | IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => Some(shape),
        IndexExpr::Param(name) => parent_shape_bindings.get(name).copied().and_then(|bound| {
            (bound != shape)
                .then(|| resolve_parent_shape_binding(types, bound, parent_shape_bindings))
                .flatten()
        }),
        IndexExpr::Affine { base, offset } => {
            resolve_affine_parent_shape(types, shape, *base, *offset, parent_shape_bindings)
        }
        IndexExpr::Scale { base, factor } => {
            resolve_scale_parent_shape(types, shape, *base, *factor, parent_shape_bindings)
        }
        IndexExpr::Divide { numerator, divisor } => {
            resolve_divide_parent_shape(types, shape, *numerator, *divisor, parent_shape_bindings)
        }
        IndexExpr::Add { .. } | IndexExpr::Subtract { .. } => radix_types::evaluate_index_dimension(shape, types)
            .ok()
            .flatten()
            .map(|_| shape),
        IndexExpr::Tuple(dims) => resolve_tuple_parent_shape(types, shape, dims, parent_shape_bindings),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Resolve an `IndexExpr::Affine` node through `parent_shape_bindings` without
/// interning new index entries.
fn resolve_affine_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    base: IndexId,
    offset: i128,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved_base = resolve_parent_shape_binding(types, base, parent_shape_bindings)?;
    if resolved_base == base {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_base, types).ok()? {
        let value = i128::from(value).checked_add(offset)?;
        return u64::try_from(value)
            .ok()
            .and_then(|value| find_literal_index(types, value));
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Affine { base, offset: candidate_offset }
                if *base == resolved_base && *candidate_offset == offset
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Scale` node through `parent_shape_bindings` without
/// interning new index entries.
fn resolve_scale_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    base: IndexId,
    factor: u64,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved_base = resolve_parent_shape_binding(types, base, parent_shape_bindings)?;
    if resolved_base == base {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_base, types).ok()? {
        return value
            .checked_mul(factor)
            .and_then(|product| find_literal_index(types, product));
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Scale { base, factor: candidate_factor }
                if *base == resolved_base && *candidate_factor == factor
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Divide` node through `parent_shape_bindings` without
/// interning new index entries.
fn resolve_divide_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    numerator: IndexId,
    divisor: u64,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    if divisor == 0 {
        return None;
    }
    let resolved_numerator = resolve_parent_shape_binding(types, numerator, parent_shape_bindings)?;
    if resolved_numerator == numerator {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_numerator, types).ok()? {
        if value % divisor != 0 {
            return None;
        }
        return find_literal_index(types, value / divisor);
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Divide { numerator, divisor: candidate_divisor }
                if *numerator == resolved_numerator && *candidate_divisor == divisor
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Tuple` node through `parent_shape_bindings` without
/// interning new index entries.
fn resolve_tuple_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    dims: &[IndexId],
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved = dims
        .iter()
        .map(|dim| resolve_parent_shape_binding(types, *dim, parent_shape_bindings))
        .collect::<Option<Vec<_>>>()?;
    if resolved == dims {
        return Some(shape);
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(types.get_index(candidate), IndexExpr::Tuple(candidate_dims) if candidate_dims == &resolved)
            .then_some(candidate)
    })
}

/// Interned `IndexExpr::Literal` node for a concrete extent, if present.
fn find_literal_index(types: &TypeTable, value: u64) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(clippy::cast_possible_truncation, reason = "IndexId is a u32 arena index by design")]
        let id = IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Literal(found) if *found == value).then_some(id)
    })
}

/// Total element count of a concrete size or whole-shape term. A scalar
/// literal is its own extent; a tuple multiplies its literal axes, matching
/// the product a hidden scalar carrier stands for at run time. Any
/// parameter, runtime extent, or arithmetic term returns `None`.
pub(super) fn literal_size_product(types: &TypeTable, index: IndexId) -> Option<u64> {
    match types.get_index(index) {
        IndexExpr::Literal(value) => Some(*value),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .try_fold(1u64, |product, dim| match types.get_index(*dim) {
                IndexExpr::Literal(value) => product.checked_mul(*value),
                IndexExpr::Param(_)
                | IndexExpr::Runtime(_)
                | IndexExpr::LengthRange { .. }
                | IndexExpr::Affine { .. }
                | IndexExpr::Scale { .. }
                | IndexExpr::Divide { .. }
                | IndexExpr::Add { .. }
                | IndexExpr::Subtract { .. }
                | IndexExpr::Tuple(_)
                | IndexExpr::Infer(_)
                | IndexExpr::Unspecified => None,
            }),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Find the first interned tuple whose dimensions exactly match literal extents.
///
/// This read-only lookup supports explicit shape witnesses. Every child must be
/// a literal node, not merely an expression evaluating to that literal. Empty
/// `dims` matches an empty tuple; `None` means no exact tuple exists and callers
/// must diagnose a missing witness rather than invent an index.
pub(super) fn find_literal_shape_index(types: &TypeTable, dims: &[u64]) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(clippy::cast_possible_truncation, reason = "IndexId is a u32 arena index by design")]
        let id = IndexId(index as u32);
        let IndexExpr::Tuple(found) = types.get_index(id) else {
            return None;
        };
        (found.len() == dims.len()
            && found
                .iter()
                .zip(dims)
                .all(|(dim, value)| matches!(types.get_index(*dim), IndexExpr::Literal(v) if v == value)))
        .then_some(id)
    })
}

/// Find an existing parameter node for a forwarded symbolic size. Reusing the
/// caller's index identity keeps insert-only shape bindings consistent; absent
/// symbols return `None` without interning a second representation.
fn find_param_index(types: &TypeTable, sym: radix_lexer::Symbol) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(clippy::cast_possible_truncation, reason = "IndexId is a u32 arena index by design")]
        let id = IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Param(found) if *found == sym).then_some(id)
    })
}

/// Preserve HIR parameter order/kind without carrying syntax into instance keys.
/// Runtime witnesses start absent and are filled from analyzed shape obligations.
fn generic_param_names(params: &[radix_hir::HirTypeParam]) -> Vec<OrderedParam> {
    params
        .iter()
        .map(|param| OrderedParam {
            name: param.name,
            kind: match param.kind {
                radix_syntax::GenericParamKind::Type => ParamKind::Typus,
                radix_syntax::GenericParamKind::Size => ParamKind::Magnitudo,
                radix_syntax::GenericParamKind::Policy => ParamKind::Via,
            },
            runtime_witness: None,
        })
        .collect()
}

/// Complete deferred type/shape substitutions before layouts and MIR validation.
///
/// `hir`, `functions`, and instance keys must share definition, type, index, and
/// symbol identities. `types` is the lowering-owned extension arena, not the
/// analyzed module's arena. Keys carry type-only and size-only arguments in
/// declaration order. Each key must supply all declared arguments of each kind;
/// binding construction zips without checking lengths. Records lacking a matching
/// HIR parameter list or function ID are silently skipped, so callers must provide
/// complete side tables. Traversed type/index graphs must be acyclic.
///
/// Matching instances have declaration types and supported statement metadata
/// re-instantiated into `types`, including substitutions the read-only pass
/// deferred. Re-instantiated `MirType` values are semantic-only: input layout
/// handles are discarded rather than reused for a potentially changed type.
/// Shape-size folding produces integer constants for bare size parameters and
/// float constants for extent/tuple-size queries; equal static shape checks are
/// then folded. Runtime-bearing types need not become literal shapes. All
/// supplied functions are then scanned for surviving shape-size constants and
/// passed through deferred vector-operation expansion, including when
/// `monomorphizations` is empty.
///
/// An empty result means these checks succeeded, not that MIR is validated or
/// that every body payload was checked for generic parameters. In particular,
/// the parameter-survivor predicate inspects declarations only. Layout rebuilding
/// and `ValidatedMir` construction remain the caller's responsibility.
///
/// # Errors
///
/// Returns accumulated `MirError` values for failed substitutions, parameters
/// remaining in a finalized instance's declarations, surviving shape-size
/// constants, or failed deferred vector expansion. Mutation is not rolled back
/// on error; callers must discard error-bearing output before backend use.
/// Invalid concrete index arithmetic can be retained structurally by mutable
/// substitution, so the error list is not an arithmetic-validity proof either.
///
/// # Panics
///
/// Invalid type/index handles can panic during arena access. Shape-size total
/// folding multiplies dimensions as `i64` without checked arithmetic: an
/// overflowing intermediate product panics with overflow checks enabled and
/// wraps without them. Callers requiring an exact count must ensure those
/// products fit; this condition is not converted to a `MirError` here.
pub fn finalize_monomorphized_shapes(
    hir: &radix_hir::HirModule,
    types: &mut TypeTable,
    functions: &mut [MirFunction],
    monomorphizations: &[MirMonomorphization],
) -> Vec<MirError> {
    finalize_monomorphized_shapes_with_device_metadata(hir, types, functions, monomorphizations, None, None)
}

pub(super) fn finalize_monomorphized_shapes_with_device_metadata(
    hir: &radix_hir::HirModule,
    types: &mut TypeTable,
    functions: &mut [MirFunction],
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: Option<&super::MirDeviceFunctionMetadataMap>,
    projection_context: Option<(&radix_semantic::scope::Resolver, &radix_lexer::Interner)>,
) -> Vec<MirError> {
    let mut errors = Vec::new();
    let param_order = generic_param_order(hir);
    // Mutable indexed instantiation records its own arena additions. Reuse this
    // lookup across the batch; do not build a full-table index for every type.
    let index = ExistingTypeIndex::build(types);
    let function_index = MirFunctionIndex::for_functions(functions);
    for monomorphization in monomorphizations {
        let Some(params) = param_order.get(&monomorphization.key.source) else {
            continue;
        };
        let type_bindings = type_bindings_for_key(params, &monomorphization.key.type_args);
        let mut shape_bindings = shape_bindings_for_key(params, &monomorphization.key.shape_args);
        if let Some((resolver, interner)) = projection_context {
            bind_assoc_size_projections(types, resolver, interner, &type_bindings, &mut shape_bindings);
        }
        let policy_bindings = policy_bindings_for_key(params, &monomorphization.key.policy_args);
        let mut helpers = Vec::new();
        if let Some(function) = function_index.function_mut(functions, monomorphization.function) {
            collect_synthetic_calls(function, &mut helpers);
            finalize_instance_function(
                types,
                function,
                &type_bindings,
                &shape_bindings,
                &policy_bindings,
                &index,
                &mut errors,
            );
            let shadows = shadowed_owner_sizes(hir, monomorphization.key.source);
            let visible_sizes = params
                .iter()
                .filter(|p| p.kind == ParamKind::Magnitudo)
                .count();
            if !shadows.is_empty()
                && let Some(receiver) = function.params.first()
            {
                let receiver_local = receiver.local;
                if let Type::Applied(base, mut args) = types.get(receiver.ty.semantic_id()).clone() {
                    for ((position, _), owner_index) in shadows
                        .iter()
                        .zip(monomorphization.key.shape_args.iter().skip(visible_sizes))
                    {
                        args[*position] = radix_types::AppliedArg::Size(*owner_index);
                    }
                    let receiver_ty = MirType::semantic(types.intern(Type::Applied(base, args)));
                    function.params[0].ty = receiver_ty;
                    if let Some(local) = function
                        .locals
                        .iter_mut()
                        .find(|local| local.id == receiver_local)
                    {
                        local.ty = receiver_ty;
                    }
                }
            }
        }
        if let Some(prelaunch_id) = device_function_metadata
            .and_then(|metadata| metadata.get(&monomorphization.function))
            .and_then(|row| row.prelaunch)
            && let Some(prelaunch) = function_index.function_mut(functions, prelaunch_id)
        {
            collect_synthetic_calls(prelaunch, &mut helpers);
            finalize_instance_function(
                types,
                prelaunch,
                &type_bindings,
                &shape_bindings,
                &policy_bindings,
                &index,
                &mut errors,
            );
        }
        let mut visited = FxHashSet::default();
        while let Some(id) = helpers.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(helper) = function_index.function_mut(functions, id) else {
                continue;
            };
            if helper.source.is_some() {
                continue;
            }
            collect_synthetic_calls(helper, &mut helpers);
            if function_contains_param(types, helper) {
                finalize_instance_function(
                    types,
                    helper,
                    &type_bindings,
                    &shape_bindings,
                    &policy_bindings,
                    &index,
                    &mut errors,
                );
            } else {
                super::checked_runtime::finalize_byte_view_helper_size(types, helper, &mut errors);
            }
        }
    }

    // Scan the whole supplied function set, not just recorded instances: a
    // retained template or helper must not leak an unresolved shape-size scalar
    // to a backend. The substitution helpers intentionally leave unresolvable
    // terms intact so this check can give them one stable diagnostic.
    for function in functions.iter_mut() {
        if function_contains_shape_size(function) {
            errors.push(MirError::validation(function.span, UNRESOLVED_SHAPE_SIZE_SURVIVOR));
        }
    }
    // Lane expansion needs finalized widths, so it follows substitution. It
    // also visits non-generic functions and can append further errors even if
    // an earlier instance failed; errors prevent the parent from using the MIR.
    for function in functions.iter_mut() {
        if !function_contains_param(types, function) {
            super::checked_runtime::finalize_byte_view_helper_size(types, function, &mut errors);
        }
        super::expand_deferred_vector_ops(types, function, &mut errors);
    }
    errors
}

/// Gather direct helper calls; concrete and source-owned callees are filtered by the caller.
fn collect_synthetic_calls(function: &MirFunction, calls: &mut Vec<MirFunctionId>) {
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call { callee: MirCallee::Function(id), .. } = &statement.kind {
                calls.push(*id);
            }
        }
        if let MirTerminatorKind::TryCall { callee: MirCallee::Function(id), .. } = &block.terminator.kind {
            calls.push(*id);
        }
    }
}

/// Finalize one monomorphized function (or its prelaunch clone), fold literal
/// tensor extents, and reject any surviving generic type parameters.
#[allow(clippy::too_many_arguments)]
fn finalize_instance_function(
    types: &mut TypeTable,
    function: &mut MirFunction,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    policy_bindings: &MirPolicyBindings,
    index: &ExistingTypeIndex,
    errors: &mut Vec<MirError>,
) {
    let mut finalizer =
        ShapeFinalizer { types, type_bindings, shape_bindings, policy_bindings, span: function.span, index, errors };
    if !finalizer.finalize_function(function) {
        return;
    }
    fold_literal_tensor_extents(types, function);
    super::checked_runtime::finalize_byte_view_helper_size(types, function, errors);
    if function_contains_param(types, function) {
        errors.push(MirError::validation(
            function.span,
            format!("function f{} contains unresolved generic type parameter", function.id.0),
        ));
    }
}

/// Extract a bare storage key for an operand when it reads an unprojected
/// local or temporary.
fn operand_place_key(operand: &MirOperand) -> Option<PlaceKey> {
    match operand {
        MirOperand::Temp(temp) => Some(PlaceKey::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(PlaceKey::of(&place.base)),
        MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// Collect bare locals/temps whose values reach non-conversion runtime
/// intrinsics directly or through copy assignments.
fn collect_intrinsic_fed_places(function: &MirFunction) -> FxHashSet<PlaceKey> {
    let mut intrinsic_fed: FxHashSet<PlaceKey> = FxHashSet::default();
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && !matches!(call.intrinsic, MirIntrinsic::Convert(_))
        {
            intrinsic_fed.extend(call.args.iter().filter_map(operand_place_key));
        }
    }
    loop {
        let before = intrinsic_fed.len();
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && place.projections.is_empty()
                && intrinsic_fed.contains(&PlaceKey::of(&place.base))
                && let MirValueKind::Operand(source) = &value.kind
                && let Some(source) = operand_place_key(source)
            {
                intrinsic_fed.insert(source);
            }
        }
        if intrinsic_fed.len() == before {
            return intrinsic_fed;
        }
    }
}

/// Read the statically known literal extent of `local`'s tensor axis, if its
/// finalized declaration fixes that dimension to a literal integer.
fn literal_tensor_extent(types: &TypeTable, function: &MirFunction, local: MirLocalId, axis: u32) -> Option<i64> {
    let decl = function.locals.iter().find(|decl| decl.id == local)?;
    let Type::Tensor(_, shape) = types.get(decl.ty.semantic_id()) else {
        return None;
    };
    let dims = radix_types::i64s_from_literal_index(*shape, types)?;
    dims.get(usize::try_from(axis).ok()?).copied()
}

/// Return the constant integer extent if `statement` assigns an eligible bare
/// tensor local's static extent into a non-intrinsic-fed place.
fn foldable_tensor_extent(
    types: &TypeTable,
    function: &MirFunction,
    statement: &MirStatement,
    intrinsic_fed: &FxHashSet<PlaceKey>,
) -> Option<i64> {
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return None;
    };
    if !place.projections.is_empty() || intrinsic_fed.contains(&PlaceKey::of(&place.base)) {
        return None;
    }
    let MirValueKind::TensorExtent { tensor: MirOperand::Place(tensor), axis } = &value.kind else {
        return None;
    };
    let (MirPlaceBase::Local(local), []) = (&tensor.base, tensor.projections.as_slice()) else {
        return None;
    };
    literal_tensor_extent(types, function, *local, *axis)
}

/// Fold each extent read of a bare tensor local whose finalized type fixes
/// that axis into the literal. A body generic over `size Q` reads `Q` from a
/// witnessing tensor's extent; an instance at a literal shape (`Q` bound to
/// 32) then reads 32, so its loop bounds and scales are constants on every
/// backend and a device kernel needs no run-time extent for that axis. An
/// instance at a run-time size keeps its reads.
///
/// An extent that reaches a runtime intrinsic's arguments (directly or
/// through copies) stays a read: reductions and scans take their grid's
/// extents as operands, and their plans trace them back to the tensor. A
/// numeric conversion (`Q ↦ f32`) is an ordinary use and folds.
fn fold_literal_tensor_extents(types: &TypeTable, function: &mut MirFunction) {
    let intrinsic_fed = collect_intrinsic_fed_places(function);
    let mut folds = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if let Some(extent) = foldable_tensor_extent(types, function, statement, &intrinsic_fed) {
                folds.push((block_index, statement_index, extent));
            }
        }
    }
    for (block_index, statement_index, extent) in folds {
        if let MirStatementKind::Assign { value, .. } =
            &mut function.blocks[block_index].statements[statement_index].kind
        {
            value.kind = MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(extent)));
        }
    }
}

/// A bare storage base, for following copies in `fold_literal_tensor_extents`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PlaceKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl PlaceKey {
    fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(*local),
            MirPlaceBase::Temp(temp) => Self::Temp(*temp),
        }
    }
}

/// Stable fail-closed diagnostic for a shape-size scalar that survives
/// monomorphization (missing/unresolved/infer/unspecified/out-of-range).
const UNRESOLVED_SHAPE_SIZE_SURVIVOR: &str = "unresolved shape-size constant survives monomorphization";

/// Borrowed context for mutable type/shape finalization of one monomorphized
/// instance.
struct ShapeFinalizer<'a> {
    types: &'a mut TypeTable,
    type_bindings: &'a MirGenericBindings,
    shape_bindings: &'a MirShapeBindings,
    policy_bindings: &'a MirPolicyBindings,
    span: Span,
    index: &'a ExistingTypeIndex,
    errors: &'a mut Vec<MirError>,
}

impl ShapeFinalizer<'_> {
    /// Finalize supported types in one instance, then repair/fold shape
    /// constants and static checks. Returns `false` after the first type
    /// failure in this function, preserving earlier mutations and appending
    /// the diagnostic.
    fn finalize_function(&mut self, function: &mut MirFunction) -> bool {
        if !self.finalize_declarations(function) {
            return false;
        }
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if !self.finalize_statement(statement) {
                    return false;
                }
            }
        }
        // TensorFromFlat producers may carry source-local shape indices: repair
        // them from the finalized result type before the general constant walk.
        // Ignore the helpers' success flags deliberately; unresolvable terms stay
        // intact for the caller's single shape-size survivor diagnostic. Static
        // checks are folded last so they can see the rewritten scalar constants.
        let _ = substitute_tensor_from_flat_shape_size_constants(self.types, function, self.shape_bindings);
        let _ = substitute_shape_size_constants(self.types, function, self.shape_bindings);
        fold_static_shape_checks(self.types, function);
        true
    }

    /// Finalize declaration types on parameters, locals, temps, and exits.
    fn finalize_declarations(&mut self, function: &mut MirFunction) -> bool {
        for param in &mut function.params {
            if !self.finalize_type_in_place(&mut param.ty) {
                return false;
            }
        }
        for local in &mut function.locals {
            if !self.finalize_type_in_place(&mut local.ty) {
                return false;
            }
        }
        for temp in &mut function.temps {
            if !self.finalize_type_in_place(&mut temp.ty) {
                return false;
            }
        }
        if !self.finalize_type_in_place(&mut function.return_ty) {
            return false;
        }
        if let Some(error_ty) = &mut function.error_ty
            && !self.finalize_type_in_place(error_ty)
        {
            return false;
        }
        true
    }

    /// Finalize result, aggregate, and conversion endpoint types stored
    /// directly in statements, not types nested in value/operation payloads.
    /// Ordinary call payloads are left alone here; call discovery and earlier
    /// substitution own their callee rewrites. Terminators are not visited.
    fn finalize_statement(&mut self, statement: &mut MirStatement) -> bool {
        let statement_span = statement.span;
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => self.finalize_type_in_place(&mut value.ty),
            MirStatementKind::RuntimeCall { call, .. } => self.finalize_runtime_call(call, statement_span),
            MirStatementKind::Construct { aggregate, .. } => self.finalize_type_in_place(&mut aggregate.ty),
            MirStatementKind::Call { .. } => true,
        }
    }

    /// Finalize term and group-key types on a `FilumReduce` intrinsic and
    /// resolve its grouped output dimensions.
    fn finalize_filum_reduce(
        &mut self,
        call_return_ty: MirType,
        filum: &mut MirFilumReduceOp,
        statement_span: Span,
    ) -> bool {
        if !self.finalize_type_in_place(&mut filum.term_ty) {
            return false;
        }
        let Some(group) = &mut filum.group else {
            return true;
        };
        for key in &mut group.keys {
            if !self.finalize_type_in_place(&mut key.key_ty) {
                return false;
            }
        }
        super::control::finalize_filum_group_dimensions(self.types, call_return_ty, group, statement_span, self.errors)
    }

    /// Intern one type/shape substitution in place using the batch index.
    fn finalize_type_in_place(&mut self, ty: &mut MirType) -> bool {
        match instantiate_generic_type_with_policies(
            self.types,
            *ty,
            self.type_bindings,
            self.shape_bindings,
            self.policy_bindings,
            self.span,
            self.index,
        ) {
            Ok(updated) => {
                *ty = updated;
                true
            }
            Err(error) => {
                self.errors
                    .push(MirError::validation(error.span, error.message));
                false
            }
        }
    }
}

/// Remove tensor shape-check relations whose two sides evaluate equally.
///
/// `types` must match the function's identities and should already contain its
/// finalized substitutions. Reference/alias paths followed for axis types must
/// terminate. The evaluator uses literal extents of unprojected local/temp
/// places, supported scalar constants, and checked arithmetic; it does not
/// execute code or propagate values through assignments.
///
/// Only destination-free `TensorShapeCheck` runtime calls are changed. Unknown
/// or disagreeing relations remain for runtime checking, and size bindings are
/// always preserved because they can establish witnesses even without relations.
/// A check with neither relations nor size bindings is removed. No errors are
/// emitted and no type entries are created; this is not a validation pass.
/// Other statements keep their order, but removing checks changes statement
/// positions, so saved call-site positions must no longer be in use.
///
/// # Panics
///
/// An out-of-range type or index handle reached through an operand's declared
/// type can panic in the arena accessor; handle validity is a caller invariant.
pub fn fold_static_shape_checks(types: &TypeTable, function: &mut MirFunction) {
    let scope = FunctionTypeScope::from_function(function);
    for block in &mut function.blocks {
        block.statements.retain_mut(|statement| {
            let MirStatementKind::RuntimeCall { destination: None, call } = &mut statement.kind else {
                return true;
            };
            let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
                return true;
            };
            let args = &call.args;
            check.relations.retain(|relation| {
                let left = static_shape_value(types, &scope, args, &relation.left);
                let right = static_shape_value(types, &scope, args, &relation.right);
                !matches!((left, right), (Some(left), Some(right)) if left == right)
            });
            !check.relations.is_empty() || !check.size_bindings.is_empty()
        });
    }
}

/// Evaluate a scalar-argument operand to a nonnegative `u64` extent when it is
/// a supported constant.
fn static_scalar_operand_value(operand: &MirOperand) -> Option<u64> {
    match operand {
        MirOperand::Constant(constant) => match constant {
            MirConstant::Int(value) => u64::try_from(*value).ok(),
            MirConstant::UInt(value) => Some(*value),
            // An extent/tuple-size fold is an integral value carried as a float;
            // bare size-parameter folds use the integer arms above.
            MirConstant::Float(value) => float_shape_extent(*value),
            MirConstant::Magnus(_)
            | MirConstant::Rational { .. }
            | MirConstant::Decimal { .. }
            | MirConstant::Bool(_)
            | MirConstant::Unit
            | MirConstant::String(_)
            | MirConstant::Ascii(_)
            | MirConstant::Nil
            | MirConstant::Bytes(_)
            | MirConstant::Regex { .. }
            | MirConstant::Function(_)
            | MirConstant::ShapeSize { .. } => None,
        },
        MirOperand::Place(_) | MirOperand::Temp(_) | MirOperand::Value(_) => None,
    }
}

/// Evaluate a shape-check expression from constants and declared operand types.
/// `None` conservatively preserves the runtime relation: this includes missing
/// operands/axes, projected or field-axis reads, unsupported constants, overflow,
/// negative results, and non-exact or zero-divisor division.
fn static_shape_value(
    types: &TypeTable,
    scope: &FunctionTypeScope,
    args: &[MirOperand],
    expr: &MirShapeExpr,
) -> Option<u64> {
    match expr {
        MirShapeExpr::Literal(value) => Some(*value),
        MirShapeExpr::Product(factors) => factors.iter().try_fold(1u64, |product, factor| {
            product.checked_mul(static_shape_value(types, scope, args, factor)?)
        }),
        MirShapeExpr::ScalarArgument { argument } => {
            static_scalar_operand_value(args.get(usize::try_from(*argument).ok()?)?)
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            let MirOperand::Place(place) = args.get(usize::try_from(*argument).ok()?)? else {
                return None;
            };
            if !place.projections.is_empty() {
                return None;
            }
            let ty = match place.base {
                MirPlaceBase::Local(local) => scope.locals.get(&local)?,
                MirPlaceBase::Temp(temp) => scope.temps.get(&temp)?,
            };
            static_axis_extent(types, ty.semantic_id(), *axis)
        }
        MirShapeExpr::TensorFieldAxis { .. } => None,
        MirShapeExpr::Affine { base, offset } => {
            let base = i128::from(static_shape_value(types, scope, args, base)?);
            u64::try_from(base.checked_add(*offset)?).ok()
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            let numerator = static_shape_value(types, scope, args, numerator)?;
            (*divisor != 0 && numerator % divisor == 0).then(|| numerator / divisor)
        }
    }
}

/// Convert an integral, nonnegative float extent only when it is inside `u64`.
/// The exclusive 2^64 bound avoids the rounded `u64::MAX as f64` endpoint.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // WHY: validated range and integrality make this float-to-extent cast exact.
fn float_shape_extent(value: f64) -> Option<u64> {
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < 18_446_744_073_709_551_616.0 {
        Some(value as u64)
    } else {
        None
    }
}

/// Read a literal tensor/vector/matrix/sparse axis through references/aliases.
/// A scalar shape node describes axis zero; tuple shapes index their dimensions.
/// Missing axes, nonliteral extents, and other type kinds return `None`.
fn static_axis_extent(types: &TypeTable, mut ty: TypeId, axis: u32) -> Option<u64> {
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    let (Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Vector(_, shape) | Type::Sparse(_, shape)) =
        types.get(ty)
    else {
        return None;
    };
    let dim = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => *dims.get(usize::try_from(axis).ok()?)?,
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
            if axis == 0 =>
        {
            *shape
        }
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => return None,
    };
    let IndexExpr::Literal(value) = types.get_index(dim) else {
        return None;
    };
    Some(*value)
}

/// Source defs of the `MirCallee::Definition` call sites in one function. A
/// rewritten generic call names a `MirCallee::Function` ID instead, so every
/// entry is a call still resolved by `DefId` when the program runs. Duplicates
/// preserve traversal order. Intrinsic/closure callback definitions are not
/// included; this is the template-retention walk, not a complete call graph.
fn definition_callee_sources(function: &MirFunction) -> Vec<DefId> {
    let mut sources = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } = &statement.kind {
                sources.push(*source);
            }
        }
        if let MirTerminatorKind::TryCall { callee: MirCallee::Definition { source, .. }, .. } = &block.terminator.kind
        {
            sources.push(*source);
        }
    }
    sources
}

/// Whether a function's declaration types still contain type or size parameters.
///
/// Checks parameters, locals, temporaries, and normal/alternate return types using
/// `type_contains_param` and the matching arena. It does not inspect statement,
/// terminator, callee, or intrinsic payloads, so `false` is not a whole-body proof
/// that all generic metadata has been substituted. The shared predicate also
/// treats nominal definitions as leaves and does not count runtime extents or
/// inference holes as parameters. This is a discovery/survivor predicate, not
/// a test that all types are resolved or that a function is executable.
pub(super) fn function_contains_param(types: &TypeTable, function: &MirFunction) -> bool {
    function
        .params
        .iter()
        .any(|param| type_contains_param(types, param.ty.semantic_id()))
        || function
            .locals
            .iter()
            .any(|local| type_contains_param(types, local.ty.semantic_id()))
        || function
            .temps
            .iter()
            .any(|temp| type_contains_param(types, temp.ty.semantic_id()))
        || type_contains_param(types, function.return_ty.semantic_id())
        || function
            .error_ty
            .is_some_and(|error_ty| type_contains_param(types, error_ty.semantic_id()))
}

/// Recognize the staging representation of a deferred `limes` selector.
/// The pending-selector side table supplies the destination; an unprojected
/// write to that temp with the built-in clamp policy marks the placeholder.
/// Clamp alone is not enough to distinguish a real policy from deferred work.
fn is_deferred_limes_placeholder(statement: &MirStatement, destination: MirTempId) -> bool {
    matches!(
        &statement.kind,
        MirStatementKind::RuntimeCall { destination: Some(place), call }
            if place.base == MirPlaceBase::Temp(destination)
                && place.projections.is_empty()
                && matches!(
                    &call.intrinsic,
                    MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp))
                )
    )
}

/// Return the first matching placeholder's recorded result type. `None` means
/// the destination/tag no longer identifies a placeholder in this function.
fn deferred_limes_placeholder_return_ty(function: &MirFunction, destination: MirTempId) -> Option<MirType> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            if !is_deferred_limes_placeholder(statement, destination) {
                return None;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            Some(call.return_ty)
        })
}

/// Extract a policy type parameter through aliases only. Concrete policies,
/// access wrappers, and alias cycles return `None` rather than a guessed name.
fn tensor_edge_policy_param_symbol(types: &TypeTable, mut ty: TypeId) -> Option<Symbol> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    match types.get(ty) {
        Type::Param(symbol) => Some(*symbol),
        _ => None,
    }
}

/// Read a tensor element and statically known rank through aliases. Tuple length
/// gives rank even with symbolic dimensions; other specified shape expressions
/// denote rank one. Non-tensors, unknown shapes, and alias cycles return `None`.
fn tensor_element_and_rank(types: &TypeTable, mut ty: TypeId) -> Option<(TypeId, usize)> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    let Type::Tensor(element, shape) = types.get(ty) else {
        return None;
    };
    let rank = match types.get_index(*shape) {
        IndexExpr::Tuple(dimensions) => dimensions.len(),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => 1,
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    Some((*element, rank))
}

/// Compare alias-resolution results for provider matching, without structural
/// equivalence or reference peeling. The resolver represents an alias cycle as
/// `None`, so two cyclic inputs currently compare equal. Provider metadata must
/// have terminating alias paths; this comparison does not validate that fact.
fn same_type_identity(types: &TypeTable, left: TypeId, right: TypeId) -> bool {
    // Provider identities normally terminate at non-alias nodes; guard cycles
    // so malformed metadata does not make this lookup loop forever.
    fn resolved(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = types.get(ty) {
            if !seen.insert(ty) {
                return None;
            }
            ty = *inner;
        }
        Some(ty)
    }
    resolved(types, left) == resolved(types, right)
}

#[cfg(test)]
#[path = "monomorphize_test.rs"]
mod tests;

#[cfg(test)]
#[path = "monomorphize_proof_test.rs"]
mod proof_tests;

fn shadowed_owner_declarations(hir: &radix_hir::HirModule, source: DefId) -> Vec<DefId> {
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && let Some(method) = strukt.methods.iter().find(|method| method.def_id == source)
        {
            return super::shadowed_owner_size_params(strukt, method)
                .into_iter()
                .map(|(_, owner)| owner.def_id)
                .collect();
        }
    }
    Vec::new()
}

fn shadowed_owner_sizes(hir: &radix_hir::HirModule, source: DefId) -> Vec<(usize, Symbol)> {
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && let Some(method) = strukt.methods.iter().find(|method| method.def_id == source)
        {
            return super::shadowed_owner_size_params(strukt, method)
                .into_iter()
                .map(|(i, owner)| (i, owner.name))
                .collect();
        }
    }
    Vec::new()
}

#[path = "monomorphize_routed.rs"]
mod monomorphize_routed;
