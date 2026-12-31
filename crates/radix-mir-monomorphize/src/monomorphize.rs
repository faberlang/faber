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
    ExistingTypeIndex, MirPolicyBindings, MirShapeBindings,
    bind_generic_type_witness_with_policies, canonical_index, function_contains_shape_size,
    instantiate_existing_generic_type_with_index, instantiate_generic_type_with_policies,
    substitute_shape_size_constants, substitute_tensor_from_flat_shape_size_constants,
};
use radix_mir::ty::index_projection_result_ty;
use radix_mir::{
    MirFunctionIndex, MirGenericBindings, MirMonomorphization, MirMonomorphizationKey,
    MirPlaceBase, MirProgram, type_contains_param,
};
use radix_semantic_core::IndexId;

/// Bound worklist growth from distinct generic keys, including recursive calls
/// that request ever-changing arguments. Synthetic helper clones are not counted.
/// Shared with package admission in `package_instantiate`, which counts the same
/// published-key population (`instance_index`) instead of its helper-bearing
/// `created` vector, so both specialization paths admit the same breadth.
pub const MAX_MONOMORPHIZATIONS: usize = 1024;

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
            Self::Normal { destination } => CallResultWitness::Normal {
                destination: destination.as_ref(),
            },
            Self::Failable {
                destination,
                error_place,
            } => CallResultWitness::Failable {
                destination: destination.as_ref(),
                error_place,
            },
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
            return AdmissionPlan::BudgetExceeded {
                limit: self.budget_limit,
            };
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
    fn commit_admission(
        &mut self,
        staged: StagedAllocation<K>,
    ) -> Result<MirFunctionId, CommitError> {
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
        if staged.base_next_id != Some(staged.primary_id)
            || staged.cursor_next_id != expected_cursor
        {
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
    let mut collector = RuntimeShapeConflictCollector {
        types,
        bindings,
        conflicts,
    };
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

    fn record_param_conflict(
        &mut self,
        parameter: Symbol,
        actual: IndexId,
        axis: usize,
        applied_size: bool,
    ) -> bool {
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
        self.conflicts.push(RuntimeShapeConflict {
            parameter,
            axis,
            applied_size,
        });
        true
    }

    fn visit_index(
        &mut self,
        expected: IndexId,
        actual: IndexId,
        axis: usize,
        applied_size: bool,
    ) -> bool {
        match self.types.get_index(expected) {
            IndexExpr::Param(parameter) => {
                self.record_param_conflict(*parameter, actual, axis, applied_size)
            }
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
                    .all(|(dim_axis, (exp, act))| {
                        self.visit_index(*exp, *act, dim_axis, applied_size)
                    })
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

    fn visit_applied_arg(
        &mut self,
        expected: &radix_types::AppliedArg,
        actual: &radix_types::AppliedArg,
    ) -> bool {
        match expected {
            radix_types::AppliedArg::Type(expected_ty) => match actual {
                radix_types::AppliedArg::Type(actual_ty) => {
                    self.visit_type(*expected_ty, *actual_ty)
                }
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => true,
            },
            radix_types::AppliedArg::Size(expected_size) => match actual {
                radix_types::AppliedArg::Size(actual_size) => {
                    self.visit_index(*expected_size, *actual_size, 0, true)
                }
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
            (
                Type::Applied(expected_base, expected_args),
                Type::Applied(actual_base, actual_args),
            ) if self.types.equals(*expected_base, *actual_base)
                && expected_args.len() == actual_args.len() =>
            {
                expected_args
                    .iter()
                    .zip(actual_args)
                    .all(|(expected, actual)| self.visit_applied_arg(expected, actual))
            }
            (Type::Tuple(expected), Type::Tuple(actual)) if expected.len() == actual.len() => {
                expected
                    .iter()
                    .zip(actual)
                    .all(|(expected, actual)| self.visit_type(*expected, *actual))
            }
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
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            formal_runtime_witness(types, *base)
        }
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
                Some(MirShapeExpr::TensorAxis {
                    argument: *parameter,
                    axis: *axis,
                })
            }
            RuntimeExtentId::FunctionParameterFieldAxis {
                parameter,
                fields,
                axis,
            } => Some(MirShapeExpr::TensorFieldAxis {
                argument: *parameter,
                fields: fields.clone(),
                axis: *axis,
            }),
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
fn applied_conflict_shape_expr(
    first: &MirShapeExpr,
    current_argument: u32,
) -> Option<MirShapeExpr> {
    match first {
        MirShapeExpr::TensorFieldAxis { fields, axis, .. } => Some(MirShapeExpr::TensorFieldAxis {
            argument: current_argument,
            fields: fields.clone(),
            axis: *axis,
        }),
        MirShapeExpr::TensorAxis { axis, .. } => Some(MirShapeExpr::TensorAxis {
            argument: current_argument,
            axis: *axis,
        }),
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
        MirShapeExpr::TensorAxis {
            argument: current_argument,
            axis: conflict.axis,
        }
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
        && conflicts.iter().all(|conflict| {
            shape_check_authorizes_conflict(types, check, params, conflict, current_argument)
        })
}

/// Side tables accompanying the functions mutated by `MirLowerer::monomorphize`.
/// These retain the input arena identities and are meaningful only with that
/// lowering context. The caller must inspect the lowerer's errors before use.
pub struct MonomorphizeOutput {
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

/// Discover local generic instances and patch their callers in place.
///
/// Requires completed item lowering with retained struct-field metadata and
/// coherent analyzed side tables. Consumes that retained field table, appends
/// instances/helpers, copies instance device-role metadata, and prunes
/// unreferenced templates. Returned templates remain unsubstituted.
///
/// # Errors
///
/// Failures append to `ctx.errors`; the returned carrier may be partial and
/// must not be used as successful lowering output when errors are present.
/// Shape interning and MIR validation are subsequent parent-owned steps.
/// This is a one-shot transition: the consumed field table is not restored.
///
/// # Panics
///
/// Arena handles and structural graphs must satisfy the module's entry
/// assumptions. Function ID increments are checked and report exhaustion as
/// a validation error rather than overflowing.
pub fn monomorphize(ctx: &mut MonomorphizeContext<'_, '_>) -> MonomorphizeOutput {
    let mut state = MonomorphizationState::new(ctx);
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
    fn build(lowerer: &MonomorphizeContext<'_, '_>) -> Self {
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
        Self {
            templates,
            prelaunch_templates,
            generic_param_order,
        }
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
    fn build(lowerer: &MonomorphizeContext<'_, '_>) -> Self {
        let (mut contract_methods, genus_methods) = contract_dispatch_tables(lowerer.unit.hir);
        // Ordering-bound calls name the contract itself, possibly an imported
        // one, rather than a locally declared interface method. Add that identity
        // so a genus witness can still resolve to its own `compare`.
        if let (Some(contract), Some(compare)) = (
            lowerer.types.ordering_contract,
            lowerer
                .interner
                .lookup(radix_semantic_core::radix_contract::ORDERING_METHOD),
        ) {
            contract_methods.insert(contract, compare);
        }
        Self {
            contract_methods,
            genus_methods,
        }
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
    closure_environments: Vec<MirClosureEnvironment>,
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
struct MonomorphizationState<'a, 'lowerer, 'unit> {
    /// Mutable output functions/errors over immutable analyzed inputs and arenas.
    lowerer: &'lowerer mut MonomorphizeContext<'a, 'unit>,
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
    lowerer: &MonomorphizeContext<'_, '_>,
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
    lowerer: &MonomorphizeContext<'_, '_>,
    generic_param_order: &mut FxHashMap<DefId, Vec<OrderedParam>>,
) {
    for function in lowerer.functions.iter() {
        let Some(source) = function.source else {
            continue;
        };
        let Some(params) = generic_param_order.get_mut(&source) else {
            continue;
        };
        let authored_params =
            authored_param_count(lowerer.unit.hir, source).unwrap_or(function.params.len());
        for param in params
            .iter_mut()
            .filter(|param| param.kind == ParamKind::Magnitudo && param.runtime_witness.is_none())
        {
            let Some(position) = function
                .params
                .iter()
                .enumerate()
                .skip(authored_params)
                .find_map(|(position, candidate)| {
                    (candidate.name == Some(param.name)).then_some(position)
                })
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

#[path = "monomorphize_binding.rs"]
mod monomorphize_binding;
#[path = "monomorphize_closures.rs"]
pub(super) mod monomorphize_closures;
#[path = "monomorphize_discovery.rs"]
mod monomorphize_discovery;
#[path = "monomorphize_finalize.rs"]
mod monomorphize_finalize;
#[path = "monomorphize_instances.rs"]
mod monomorphize_instances;
#[path = "monomorphize_rewrites.rs"]
mod monomorphize_rewrites;
use monomorphize_finalize::*;
pub use monomorphize_finalize::{
    finalize_monomorphized_shapes, finalize_monomorphized_shapes_with_device_metadata,
    find_literal_shape_index, fold_static_shape_checks, literal_size_product,
    resolve_parent_shape_binding,
};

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
fn build_typus_bindings(
    params: &[OrderedParam],
    type_args: &[MirType],
) -> Option<MirGenericBindings> {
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
    let IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) = types.get_index(index)
    else {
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
fn direct_runtime_carrier_source(
    types: &TypeTable,
    bound: IndexId,
) -> Option<RuntimeCarrierSource> {
    match types.get_index(bound) {
        IndexExpr::Runtime(extent) => match extent {
            RuntimeExtentId::ScalarBinding(binding) => {
                Some(RuntimeCarrierSource::Binding(*binding))
            }
            RuntimeExtentId::ScalarParameter { parameter } => {
                Some(RuntimeCarrierSource::Parameter(*parameter))
            }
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
            && super::index_contains_runtime_extent(
                types,
                concrete_index,
                &mut FxHashSet::default(),
            )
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

#[path = "monomorphize_static_shape.rs"]
mod monomorphize_static_shape;
pub use monomorphize_static_shape::function_contains_param;
pub(super) use monomorphize_static_shape::*;

#[path = "monomorphize_routed.rs"]
mod monomorphize_routed;
