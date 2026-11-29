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
//! stop the next worklist iteration, but earlier mutations are not rolled back;
//! the parent discards error-bearing output. This is not an input-sanitizing
//! boundary: arena access assumes valid handles and substitution assumes acyclic
//! structural graphs. Shape-size folding can panic on an overflowing dimension
//! product when overflow checks are enabled. These passes mutate only in-memory
//! lowering data and do not read files, launch tools, or execute the program.
//! The orchestration and layout/validation handoff are in `lower.rs`; consumers
//! must use its validated result, not a discovery snapshot.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_mir::generic::{
    ExistingTypeIndex, MirShapeBindings, bind_generic_type_witness_with_shapes, canonical_index,
    function_contains_shape_size, instantiate_existing_generic_type_with_index,
    instantiate_generic_type_with_shapes_with_index, substitute_shape_size_constants,
    substitute_tensor_from_flat_shape_size_constants,
};
use radix_mir::ty::index_projection_result_ty;
use radix_mir::{
    MirFunctionIndex, MirGenericBindings, MirMonomorphization, MirMonomorphizationKey, MirPlaceBase, MirProgram,
    instantiate_existing_generic_type, type_contains_param,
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
    shape_carriers: Vec<MirOperand>,
    /// True when `ensure_instance` created a fresh instance for this call.
    fresh_instance: bool,
}

/// Positional address of a call within a block; this does not identify a CFG edge.
#[derive(Debug, Clone)]
enum CallLocation {
    /// Zero-based statement position, also used for a cursor-stream intrinsic.
    Statement(usize),
    /// The block's failable `TryCall` terminator.
    Terminator,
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
    /// Normal-result witness, absent for discarded results and cursor carriers.
    destination: Option<MirPlace>,
    /// Definition identity and explicit arguments, before instance selection.
    callee: MirCallee,
    /// Runtime operands in parameter order; inference does not evaluate them.
    args: Vec<MirOperand>,
    /// Alternate-result witness for `TryCall`; absent for statement calls.
    error_place: Option<MirPlace>,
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
    /// Source caller for the fallback explicit-size name lookup, if available.
    caller_source: Option<DefId>,
    /// Argument types are recovered through `scope`, not from the callee alone.
    args: &'a [MirOperand],
    /// Optional normal-result place; absence contributes no return witness.
    destination: Option<&'a MirPlace>,
    /// Alternate-exit place for a `TryCall`, otherwise absent.
    error_place: Option<&'a MirPlace>,
    /// Call location retained when an error originates in the cloned signature.
    span: Span,
    /// Snapshot taken at this call, before any instance creation mutates MIR.
    scope: &'a FunctionTypeScope,
    /// Adjacent argument-prefix-matched check, not arbitrary checks in the body.
    shape_check: Option<&'a MirShapeCheck>,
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
/// Traverses list elements and applied nominal arguments as well as tensors;
/// unrelated type mismatches remain the ordinary witness check's concern.
fn collect_runtime_shape_conflicts(
    types: &TypeTable,
    expected: TypeId,
    actual: TypeId,
    bindings: &MirShapeBindings,
    conflicts: &mut Vec<RuntimeShapeConflict>,
) {
    fn payload(types: &TypeTable, mut ty: TypeId) -> TypeId {
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        ty
    }

    fn visit_index(
        types: &TypeTable,
        expected: IndexId,
        actual: IndexId,
        axis: usize,
        applied_size: bool,
        bindings: &MirShapeBindings,
        conflicts: &mut Vec<RuntimeShapeConflict>,
    ) -> bool {
        match (types.get_index(expected), types.get_index(actual)) {
            (IndexExpr::Param(parameter), _) => {
                if let Some(bound) = bindings.get(parameter).copied()
                    && !types.index_equals(bound, actual)
                    && super::index_contains_runtime_extent(types, bound, &mut FxHashSet::default())
                    && super::index_contains_runtime_extent(types, actual, &mut FxHashSet::default())
                {
                    let Ok(axis) = u32::try_from(axis) else {
                        return false;
                    };
                    conflicts.push(RuntimeShapeConflict { parameter: *parameter, axis, applied_size });
                }
            }
            (IndexExpr::Tuple(expected), IndexExpr::Tuple(actual)) if expected.len() == actual.len() => {
                for (axis, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                    if !visit_index(types, *expected, *actual, axis, applied_size, bindings, conflicts) {
                        return false;
                    }
                }
            }
            _ => {}
        }
        true
    }

    fn visit_type(
        types: &TypeTable,
        expected: TypeId,
        actual: TypeId,
        bindings: &MirShapeBindings,
        conflicts: &mut Vec<RuntimeShapeConflict>,
    ) -> bool {
        let (expected, actual) = (payload(types, expected), payload(types, actual));
        match (types.get(expected), types.get(actual)) {
            (Type::Tensor(_, expected_shape), Type::Tensor(_, actual_shape)) => {
                visit_index(types, *expected_shape, *actual_shape, 0, false, bindings, conflicts)
            }
            (Type::Array(expected), Type::Array(actual)) => visit_type(types, *expected, *actual, bindings, conflicts),
            (Type::Applied(expected_base, expected_args), Type::Applied(actual_base, actual_args))
                if types.equals(*expected_base, *actual_base) && expected_args.len() == actual_args.len() =>
            {
                expected_args
                    .iter()
                    .zip(actual_args)
                    .all(|(expected, actual)| match (expected, actual) {
                        (radix_types::AppliedArg::Type(expected), radix_types::AppliedArg::Type(actual)) => {
                            visit_type(types, *expected, *actual, bindings, conflicts)
                        }
                        (radix_types::AppliedArg::Size(expected), radix_types::AppliedArg::Size(actual)) => {
                            visit_index(types, *expected, *actual, 0, true, bindings, conflicts)
                        }
                        _ => true,
                    })
            }
            (Type::Tuple(expected), Type::Tuple(actual)) if expected.len() == actual.len() => expected
                .iter()
                .zip(actual)
                .all(|(expected, actual)| visit_type(types, *expected, *actual, bindings, conflicts)),
            _ => true,
        }
    }

    if !visit_type(types, expected, actual, bindings, conflicts) {
        // An unrepresentable axis cannot authorize a shape-check retry.
        conflicts.clear();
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
        IndexExpr::Runtime(
            RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterElementAxis { .. }
            | RuntimeExtentId::FunctionParameterFieldAxis { .. },
        ) => true,
        IndexExpr::Affine { base, .. } => formal_runtime_witness(types, *base),
        _ => false,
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
        IndexExpr::Runtime(
            RuntimeExtentId::FunctionParameterAxis { parameter, axis }
            | RuntimeExtentId::FunctionParameterElementAxis { parameter, axis },
        ) => Some(MirShapeExpr::TensorAxis { argument: *parameter, axis: *axis }),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis { parameter, fields, axis }) => {
            Some(MirShapeExpr::TensorFieldAxis { argument: *parameter, fields: fields.clone(), axis: *axis })
        }
        _ => None,
    }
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
            let Some((ordinal, param)) = params
                .iter()
                .enumerate()
                .find(|(_, param)| param.name == conflict.parameter && param.kind == ParamKind::Magnitudo)
            else {
                return false;
            };
            let Some(witness) = param.runtime_witness else {
                return false;
            };
            if !formal_runtime_witness(types, witness) {
                return false;
            }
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
                match &first {
                    MirShapeExpr::TensorFieldAxis { fields, axis, .. } => MirShapeExpr::TensorFieldAxis {
                        argument: current_argument,
                        fields: fields.clone(),
                        axis: *axis,
                    },
                    MirShapeExpr::TensorAxis { axis, .. } => {
                        MirShapeExpr::TensorAxis { argument: current_argument, axis: *axis }
                    }
                    _ => return false,
                }
            } else {
                MirShapeExpr::TensorAxis { argument: current_argument, axis: conflict.axis }
            };
            check.proves_equal(&first, &current)
        })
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
    /// assumptions. The initial free function ID is checked, but subsequent
    /// increments are unchecked and can overflow if the ID space is exhausted.
    pub(super) fn monomorphize(&mut self) -> MonomorphizeOutput {
        let mut state = MonomorphizationState::new(self);
        state.run();
        let generic_params = state
            .generic_param_order
            .iter()
            .map(|(source, params)| {
                (
                    *source,
                    params
                        .iter()
                        .map(|param| super::MirGenericParam {
                            name: param.name,
                            kind: match param.kind {
                                ParamKind::Typus => radix_syntax::GenericParamKind::Typus,
                                ParamKind::Magnitudo => radix_syntax::GenericParamKind::Magnitudo,
                                ParamKind::Via => radix_syntax::GenericParamKind::Via,
                            },
                            runtime_witness: param.runtime_witness,
                        })
                        .collect(),
                )
            })
            .collect();
        let tensor_limes_templates = state.tensor_limes_templates();
        MonomorphizeOutput {
            monomorphizations: state.monomorphizations,
            templates: state
                .templates
                .into_values()
                .chain(state.prelaunch_templates.into_values())
                .collect(),
            generic_params,
            tensor_limes_templates,
        }
    }
}

/// Per-run template registry, instance cache, and function lookup state.
/// Only append to the function vector while indexed work is pending; pruning at
/// the end invalidates vector positions and is the last use of the index.
struct MonomorphizationState<'lowerer, 'unit> {
    /// Mutable output functions/errors over immutable analyzed inputs and arenas.
    lowerer: &'lowerer mut MirLowerer<'unit>,
    /// Immutable originals keyed by source definition, not by instance ID.
    templates: FxHashMap<DefId, MirFunction>,
    /// Prelaunch check templates keyed by their synthetic template function ID.
    prelaunch_templates: FxHashMap<MirFunctionId, MirFunction>,
    /// Full declaration order, including both type and size parameters.
    generic_param_order: FxHashMap<DefId, Vec<OrderedParam>>,
    /// Field witnesses retained from the earlier context-building pass.
    struct_fields: Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>,
    /// Reuse semantic/index lookups when substituting applied field witnesses.
    type_index: ExistingTypeIndex,
    /// Published generic keys only; also supplies parent shape environments.
    monomorphizations: Vec<MirMonomorphization>,
    /// Reuses a function for an identical source/type/shape key within this run.
    instance_index: FxHashMap<MirMonomorphizationKey, MirFunctionId>,
    /// Function-id resolution over `lowerer.functions`; every append records
    /// its position so fresh instances resolve like the seed set.
    function_index: MirFunctionIndex,
    /// Next ID above the initial program's maximum; shared by instances/helpers.
    next_id: MirFunctionId,
    /// Contract method definition to its name, including the ordering contract's
    /// special call identity when available.
    contract_methods: FxHashMap<DefId, Symbol>,
    /// `(genus definition, method name)` to the concrete method definition.
    genus_methods: FxHashMap<(DefId, Symbol), DefId>,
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
        let mut generic_param_order = generic_param_order(lowerer.unit.hir);
        for (source, params) in &mut generic_param_order {
            let Some(bindings) = lowerer
                .unit
                .shape_obligations
                .function_size_bindings
                .get(source)
            else {
                continue;
            };
            for binding in bindings {
                if let Some(param) = usize::try_from(binding.parameter)
                    .ok()
                    .and_then(|ordinal| params.get_mut(ordinal))
                    && param.kind == ParamKind::Magnitudo
                {
                    param.runtime_witness = Some(binding.witness);
                }
            }
        }
        // Function bodies with an uncarried size declaration receive a hidden scalar formal.
        // Recover its stable runtime witness from the appended MIR parameter position.
        for function in &lowerer.functions {
            let Some(source) = function.source else {
                continue;
            };
            let Some(params) = generic_param_order.get_mut(&source) else {
                continue;
            };
            let authored_params = lowerer
                .unit
                .hir
                .items
                .iter()
                .find(|item| item.def_id == source)
                .and_then(|item| match &item.kind {
                    radix_hir::HirItemKind::Function(function) => Some(function.params.len()),
                    _ => None,
                })
                .unwrap_or(function.params.len());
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
                let witness = (0..lowerer.types.index_count()).find_map(|ordinal| {
                    let Ok(ordinal) = u32::try_from(ordinal) else {
                        return None;
                    };
                    let index = IndexId(ordinal);
                    matches!(
                        lowerer.types.get_index(index),
                        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: found })
                            if *found == parameter
                    )
                    .then_some(index)
                });
                param.runtime_witness = witness;
            }
        }
        let struct_fields = lowerer.struct_field_types.take().unwrap_or_else(|| {
            // Retained from the earlier lowering pass; `run` aborts on the
            // recorded error before any instance reads the empty table.
            lowerer.errors.push(MirError::validation(
                Span::new(0, 0),
                "struct field types were not retained for monomorphization",
            ));
            Arc::new(FxHashMap::default())
        });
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
        let next_id = if let Ok(id) = MirProgram::allocate_function_id(&lowerer.functions) {
            id
        } else {
            // Unreachable minting: `run` aborts on lowering errors before
            // any instance allocation.
            lowerer.errors.push(MirError::validation(
                Span::new(0, 0),
                "package MIR function id space is exhausted",
            ));
            MirFunctionId(u32::MAX)
        };
        let function_index = MirFunctionIndex::for_functions(&lowerer.functions);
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
        let type_index = ExistingTypeIndex::build(lowerer.types);
        Self {
            lowerer,
            templates,
            prelaunch_templates,
            type_index,
            generic_param_order,
            struct_fields,
            monomorphizations: Vec::new(),
            instance_index: FxHashMap::default(),
            function_index,
            next_id,
            contract_methods,
            genus_methods,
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
            let Some(parameters) = self.generic_param_order.get(&source) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template has no generic parameter metadata",
                ));
                continue;
            };
            let Some(policy_type_argument) = typus_param_ordinal(parameters, policy_symbol) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy does not name a typus parameter",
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

    /// Process each seed or fresh instance once, then prune unused templates.
    /// Errors stop the next worklist iteration; work already performed is kept
    /// for the parent to discard, not rolled back into a reusable lowerer.
    fn run(&mut self) {
        // Reused keys already name queued or scanned instances, so only a fresh
        // key schedules another body. This bounds revisits for ordinary recursive
        // calls without repeatedly scanning or cloning the whole function set.
        // Call-site snapshots release the function borrow before instantiation
        // appends to the same vector.
        let mut worklist = self.seed_worklist();
        while let Some(function_id) = worklist.pop() {
            if !self.lowerer.errors.is_empty() {
                break;
            }
            let call_sites = {
                let Some(function) = self
                    .function_index
                    .function(&self.lowerer.functions, function_id)
                else {
                    continue;
                };
                self.collect_call_sites(function)
            };
            if call_sites.is_empty() {
                continue;
            }
            let mut rewrites = Vec::with_capacity(call_sites.len());
            for site in call_sites {
                if let Some(rewrite) = self.rewrite_for_call(site) {
                    if rewrite.fresh_instance {
                        worklist.push(rewrite.target);
                    }
                    rewrites.push(rewrite);
                }
            }
            self.apply_rewrites(rewrites);
        }

        self.remove_templates();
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
                match &statement.kind {
                    MirStatementKind::Assign { value, .. } => {
                        scope.values.insert(value.id, value.ty);
                    }
                    MirStatementKind::Call { destination, callee, args } => {
                        if self.is_generic_callee(callee) {
                            let location = CallLocation::Statement(statement_index);
                            sites.push(CallSite {
                                function: function.id,
                                block_index,
                                location: location.clone(),
                                destination: destination.clone(),
                                callee: callee.clone(),
                                args: args.clone(),
                                error_place: None,
                                span: statement.span,
                                scope: scope.clone(),
                                shape_check: shape_check_before_call(function, block_index, &location, args),
                            });
                        }
                    }
                    MirStatementKind::RuntimeCall { call, .. } => {
                        // A generic generator is named inside the intrinsic,
                        // not in a MirCallee field. Discovery creates an instance
                        // but leaves this DefId unchanged; the runner's source
                        // index selects the last function with that source, not
                        // an instance key carried by this particular call.
                        // The destination is a cursor carrier, not an element
                        // result, so only the arguments provide type witnesses.
                        if let MirIntrinsic::CursorStream(stream) = &call.intrinsic
                            && self.generic_param_order.contains_key(&stream.callee)
                        {
                            let location = CallLocation::Statement(statement_index);
                            sites.push(CallSite {
                                function: function.id,
                                block_index,
                                location: location.clone(),
                                destination: None,
                                callee: MirCallee::Definition { source: stream.callee, type_args: Vec::new() },
                                args: call.args.clone(),
                                error_place: None,
                                span: statement.span,
                                scope: scope.clone(),
                                shape_check: shape_check_before_call(function, block_index, &location, &call.args),
                            });
                        }
                    }
                    MirStatementKind::Construct { .. } => {}
                }
            }

            if let MirTerminatorKind::TryCall { destination, callee, args, error_place, .. } = &block.terminator.kind
                && self.is_generic_callee(callee)
            {
                let location = CallLocation::Terminator;
                sites.push(CallSite {
                    function: function.id,
                    block_index,
                    location: location.clone(),
                    destination: destination.clone(),
                    callee: callee.clone(),
                    args: args.clone(),
                    error_place: Some(error_place.clone()),
                    span: block.terminator.span,
                    scope: scope.clone(),
                    shape_check: shape_check_before_call(function, block_index, &location, args),
                });
            }
        }
        sites
    }

    /// Recognize definition calls with generic declaration metadata, even when
    /// the corresponding local MIR template is absent and will need a diagnostic.
    fn is_generic_callee(&self, callee: &MirCallee) -> bool {
        matches!(
            callee,
            MirCallee::Definition { source, .. } if self.generic_param_order.contains_key(source)
        )
    }

    /// Recognize a generic generator named inside a cursor-stream intrinsic;
    /// this route has no `MirCallee` field for the seed predicate to inspect.
    fn is_generic_cursor_stream(&self, intrinsic: &MirIntrinsic) -> bool {
        matches!(
            intrinsic,
            MirIntrinsic::CursorStream(stream) if self.generic_param_order.contains_key(&stream.callee)
        )
    }

    /// Infer an instance key from an owned call snapshot and request its callee.
    /// `None` means a non-generic site or failed inference/creation; inspect the
    /// error list to distinguish them. Missing local templates receive a specific
    /// air-template error when lane metadata identifies that case.
    fn rewrite_for_call(&mut self, site: CallSite) -> Option<Rewrite> {
        let CallSite {
            function,
            block_index,
            location,
            destination,
            callee,
            args,
            error_place,
            span,
            scope,
            shape_check,
        } = site;
        let MirCallee::Definition { source, type_args: explicit_type_args } = &callee else {
            return None;
        };
        if !self.generic_param_order.contains_key(source) {
            return None;
        }
        let template = self.templates.get(source).cloned().or_else(|| {
            let error = if self.lowerer.unit.radix_lanes.lane_for(*source) == Some(radix_semantic::RadixLane::Air) {
                MirError::missing_generic_air_template(span, source.0)
            } else {
                MirError::validation(span, format!("generic definition #{} has no MIR template", source.0))
            };
            self.lowerer.errors.push(error);
            None
        })?;

        let caller_source = self
            .lowerer
            .functions
            .iter()
            .find(|candidate| candidate.id == function)
            .and_then(|f| f.source);
        let witness = CallWitness {
            caller_source,
            args: &args,
            destination: destination.as_ref(),
            error_place: error_place.as_ref(),
            span,
            scope: &scope,
            shape_check: shape_check.as_ref(),
        };
        let parent_shape_bindings = self.instance_shape_bindings(function);
        let key_and_carriers = self.key_for_call(&template, explicit_type_args, &witness, &parent_shape_bindings)?;
        let (key, carrier_sources) = key_and_carriers;
        let shape_carriers = carrier_sources
            .iter()
            .map(|source| self.runtime_carrier_operand(function, *source, span))
            .collect::<Option<Vec<_>>>()?;
        let (target, fresh_instance) = self.ensure_instance(&template, &key, span)?;
        Some(Rewrite { function, block_index, location, target, shape_carriers, fresh_instance })
    }

    /// Reconstruct the concrete shape environment of the instance containing
    /// a nested call. Fresh instances are scanned before the final mutable
    /// shape-substitution pass, so their body types may still carry the
    /// template's `IndexExpr::Param` nodes. Resolving the child key through
    /// the parent's already-canonical key keeps worklist identity concrete.
    fn instance_shape_bindings(&self, function: MirFunctionId) -> MirShapeBindings {
        let Some(monomorphization) = self
            .monomorphizations
            .iter()
            .find(|monomorphization| monomorphization.function == function)
        else {
            return MirShapeBindings::default();
        };
        let Some(params) = self.generic_param_order.get(&monomorphization.key.source) else {
            return MirShapeBindings::default();
        };
        shape_bindings_for_key(params, &monomorphization.key.shape_args)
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
    ) -> Option<(MirMonomorphizationKey, Vec<RuntimeCarrierSource>)> {
        let CallWitness { caller_source, args, destination, error_place, span, scope, shape_check } = *witness;
        let (source, params, mut bindings, mut shape_bindings) =
            self.prepare_call_bindings(template, explicit_type_args, caller_source, span)?;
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
        for (index, arg) in args.iter().enumerate() {
            let Some(expected) = template.params.get(index) else {
                continue;
            };
            let actual = self.operand_ty(arg, scope, span)?;
            let mut trial_bindings = bindings.clone();
            let mut trial_shapes = shape_bindings.clone();
            if bind_generic_type_witness_with_shapes(
                self.types(),
                expected.ty,
                actual,
                &mut trial_bindings,
                &mut trial_shapes,
            ) {
                bindings = trial_bindings;
                shape_bindings = trial_shapes;
                continue;
            }

            let mut conflicts = Vec::new();
            collect_runtime_shape_conflicts(
                self.types(),
                expected.ty.semantic_id(),
                actual.semantic_id(),
                &shape_bindings,
                &mut conflicts,
            );
            if shape_check_authorizes_runtime_conflicts(
                self.types(),
                shape_check,
                &params,
                &conflicts,
                u32::try_from(index).unwrap_or(u32::MAX),
            ) {
                // The check proves equality without making the two origins the
                // same arena node. Retry type binding without the conflicting
                // origins, then preserve the first origin as the key witness.
                let conflicting_params = conflicts
                    .iter()
                    .map(|conflict| conflict.parameter)
                    .collect::<FxHashSet<_>>();
                let mut retry_bindings = bindings.clone();
                let mut retry_shapes = shape_bindings.clone();
                for parameter in &conflicting_params {
                    retry_shapes.remove(parameter);
                }
                if bind_generic_type_witness_with_shapes(
                    self.types(),
                    expected.ty,
                    actual,
                    &mut retry_bindings,
                    &mut retry_shapes,
                ) {
                    bindings = retry_bindings;
                    for (parameter, witness) in retry_shapes {
                        shape_bindings.entry(parameter).or_insert(witness);
                    }
                    continue;
                }
            }

            {
                let expected_ty = self.format_ty(expected.ty);
                let actual_ty = self.format_ty(actual);
                self.lowerer.errors.push(MirError {
                    message: format!(
                        "invalid MIR: call argument type mismatch (arg {index}: expected {expected_ty}, got {actual_ty})"
                    ),
                    issue: "invalid_mir_call_argument_type_mismatch".to_owned(),
                    span,
                    definition_span: None,
                });
                return None;
            }
        }

        self.bind_call_destination(template.return_ty, destination, scope, span, &mut bindings, &mut shape_bindings)?;

        if let (Some(expected), Some(error_place)) = (template.error_ty, error_place) {
            self.bind_call_error_place(expected, error_place, scope, span, &mut bindings, &mut shape_bindings)?;
        }

        let (type_args, shape_args, carrier_sources) = self.build_call_type_args(
            &params,
            &bindings,
            &shape_bindings,
            parent_shape_bindings,
            &explicit_shape_params,
            template.params.len(),
            span,
        )?;
        Some((MirMonomorphizationKey { source, type_args, shape_args }, carrier_sources))
    }

    /// Start inference with explicit arguments only; omitted kinds remain for
    /// operand/result inference. Missing template source/order returns `None`
    /// without adding an error, since local template construction supplies both.
    fn prepare_call_bindings(
        &mut self,
        template: &MirFunction,
        explicit_type_args: &[MirType],
        caller_source: Option<DefId>,
        span: Span,
    ) -> Option<(DefId, Vec<OrderedParam>, MirGenericBindings, MirShapeBindings)> {
        let source = template.source?;
        let params = self.generic_param_order.get(&source)?.clone();
        let mut bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        self.bind_explicit_type_args(
            caller_source,
            source,
            explicit_type_args,
            &mut bindings,
            &mut shape_bindings,
            span,
        )?;
        Some((source, params, bindings, shape_bindings))
    }

    /// Use the normal destination as a witness when present. A discarded result
    /// contributes nothing. Already-bound runtime sizes win over the result's
    /// distinct runtime origin; other rejected witnesses append an error and
    /// fail. As with argument inference, acceptance is not assignability proof.
    fn bind_call_destination(
        &mut self,
        return_ty: MirType,
        destination: Option<&MirPlace>,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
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
        if bind_generic_type_witness_with_shapes(
            self.types(),
            return_ty,
            actual,
            &mut trial_bindings,
            &mut trial_shapes,
        ) {
            *bindings = trial_bindings;
            *shape_bindings = trial_shapes;
        } else {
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
            for conflict in &conflicts {
                retry_shapes.remove(&conflict.parameter);
            }
            if conflicts.is_empty()
                || !bind_generic_type_witness_with_shapes(
                    self.types(),
                    return_ty,
                    actual,
                    &mut retry_bindings,
                    &mut retry_shapes,
                )
            {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, "destination type mismatch"));
                return None;
            }
            *bindings = retry_bindings;
            for (parameter, witness) in retry_shapes {
                shape_bindings.entry(parameter).or_insert(witness);
            }
        }
        Some(())
    }

    /// Bind the alternate-result place for a failable call. Unlike the normal
    /// destination, this uses ordinary witness matching without a runtime-origin
    /// retry; a mismatch appends an error and returns `None`.
    fn bind_call_error_place(
        &mut self,
        error_ty: MirType,
        error_place: &MirPlace,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
    ) -> Option<()> {
        let actual = self.place_ty(error_place, scope, span)?;
        if !bind_generic_type_witness_with_shapes(self.types(), error_ty, actual, bindings, shape_bindings) {
            self.lowerer
                .errors
                .push(MirError::validation(span, "error destination type mismatch"));
            return None;
        }
        Some(())
    }

    /// Serialize bindings into separate type-only and size-only argument lists,
    /// preserving declaration order within each kind. Runtime-bearing sizes use
    /// stable formal witnesses; other sizes resolve through the parent instance.
    /// Missing bindings or unstable/unresolved sizes append an error and fail.
    /// Shape canonicalization collapses structurally equal arena nodes; it does
    /// not prove algebraic equivalence. Type arguments retain their bound IDs.
    fn build_call_type_args(
        &mut self,
        params: &[OrderedParam],
        bindings: &MirGenericBindings,
        shape_bindings: &MirShapeBindings,
        parent_shape_bindings: &MirShapeBindings,
        explicit_shape_params: &FxHashSet<Symbol>,
        authored_params: usize,
        span: Span,
    ) -> Option<(Vec<MirType>, Vec<IndexId>, Vec<RuntimeCarrierSource>)> {
        let mut type_args = Vec::with_capacity(params.len());
        let mut shape_args = Vec::with_capacity(params.len());
        let mut carrier_sources = Vec::new();
        for param in params {
            match param.kind {
                ParamKind::Typus => {
                    let Some(bound) = bindings.get(&param.name).copied() else {
                        self.lowerer.errors.push(MirError::validation(
                            span,
                            "generic call signature has unresolved type parameter",
                        ));
                        return None;
                    };
                    type_args.push(bound);
                }
                ParamKind::Via => {
                    // Policy parameters specialize prior to MIR lowering and carry no runtime type/shape witness.
                }
                ParamKind::Magnitudo => {
                    let Some(bound) = shape_bindings.get(&param.name).copied() else {
                        self.lowerer.errors.push(MirError::validation(
                            span,
                            "generic call signature has unresolved type parameter",
                        ));
                        return None;
                    };
                    let explicitly_supplied = explicit_shape_params.contains(&param.name);
                    let direct_source = if explicitly_supplied {
                        match self.types().get_index(bound) {
                            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
                                Some(RuntimeCarrierSource::Binding(*binding))
                            }
                            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => {
                                Some(RuntimeCarrierSource::Parameter(*parameter))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let contains_runtime =
                        super::index_contains_runtime_extent(self.types(), bound, &mut FxHashSet::default());
                    let formal_scalar = param.runtime_witness.filter(|witness| {
                        matches!(
                            self.types().get_index(*witness),
                            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { .. })
                        )
                    });
                    let concrete = if contains_runtime {
                        if explicitly_supplied {
                            param.runtime_witness.or_else(|| {
                                direct_source.and_then(|source| {
                                    self.runtime_carrier_shape_index(
                                        authored_params,
                                        &mut carrier_sources,
                                        source,
                                        span,
                                    )
                                })
                            })
                        } else if param
                            .runtime_witness
                            .is_some_and(|witness| formal_runtime_witness(self.types(), witness))
                        {
                            if param
                                .runtime_witness
                                .is_some_and(|witness| formal_witness_is_field_axis(self.types(), witness))
                            {
                                // The size rides inside an aggregate argument, so no
                                // formal-axis wildcard can bridge the caller's runtime
                                // origin to the callee's witness. Key by the caller's
                                // own index: the instance parameter then carries the
                                // same applied size as the argument it receives.
                                Some(bound)
                            } else {
                                param.runtime_witness
                            }
                        } else {
                            None
                        }
                    } else {
                        resolve_parent_shape_binding(self.types(), bound, parent_shape_bindings)
                    };
                    let Some(mut concrete_index) = concrete else {
                        self.lowerer.errors.push(MirError::validation(
                            span,
                            if contains_runtime {
                                "runtime generic shape has no stable formal carrier witness"
                            } else {
                                "generic call signature has unresolved type parameter"
                            },
                        ));
                        return None;
                    };
                    let parent_scalar = match self.types().get_index(concrete_index) {
                        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => Some(*parameter),
                        _ => None,
                    };
                    if let Some(formal) = formal_scalar {
                        if let Some(source) = direct_source {
                            carrier_sources.push(source);
                            concrete_index = formal;
                        } else if explicitly_supplied
                            && !contains_runtime
                            && let Some(parameter) = parent_scalar
                        {
                            carrier_sources.push(RuntimeCarrierSource::Parameter(parameter));
                            concrete_index = formal;
                        } else if !contains_runtime
                            && let Some(value) = literal_size_product(self.types(), concrete_index)
                        {
                            carrier_sources.push(RuntimeCarrierSource::Literal(value));
                        }
                    }
                    if !explicitly_supplied
                        && parent_scalar.is_some()
                        && let Some(witness) = param.runtime_witness
                        && formal_runtime_witness(self.types(), witness)
                    {
                        concrete_index = witness;
                    }
                    if !explicitly_supplied
                        && let Some(_parameter) = parent_scalar
                        && !param
                            .runtime_witness
                            .is_some_and(|witness| formal_runtime_witness(self.types(), witness))
                    {
                        self.lowerer.errors.push(MirError::validation(
                            span,
                            "runtime generic shape has no stable formal carrier witness",
                        ));
                        return None;
                    }
                    shape_args.push(canonical_index(self.types(), concrete_index));
                }
            }
        }
        Some((type_args, shape_args, carrier_sources))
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
        let index = (0..self.types().index_count()).find_map(|ordinal| {
            let Ok(ordinal) = u32::try_from(ordinal) else {
                return None;
            };
            let index = IndexId(ordinal);
            matches!(
                self.types().get_index(index),
                IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: found }) if *found == parameter
            )
            .then_some(index)
        });
        let Some(index) = index else {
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
    fn bind_explicit_type_args(
        &mut self,
        caller_source: Option<DefId>,
        source: DefId,
        explicit_type_args: &[MirType],
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        span: Span,
    ) -> Option<()> {
        if explicit_type_args.is_empty() {
            return Some(());
        }
        let Some(params) = self.generic_param_order.get(&source).cloned() else {
            return Some(());
        };
        let type_params = params
            .iter()
            .filter(|param| param.kind == ParamKind::Typus)
            .collect::<Vec<_>>();
        let shape_params = params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .collect::<Vec<_>>();
        // Type, size, and policy arguments have independent declaration-order positions.
        // Forwarded symbolic size/policy markers must not accidentally consume a
        // type parameter's slot.
        let (type_args, size_args): (Vec<MirType>, Vec<MirType>) = explicit_type_args
            .iter()
            .copied()
            .filter(|concrete| !self.explicit_arg_is_policy(*concrete))
            .partition(|concrete| !self.explicit_arg_is_size(*concrete));
        if !size_args.is_empty() {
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
        }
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

    /// Add the scalar formals referenced by runtime-size key terms. Their
    /// positions are encoded in `ScalarParameter`, which lets ordinary shape
    /// substitution and execution carry the caller's value without a tensor proxy.
    fn append_runtime_carrier_params(
        &mut self,
        function: &mut MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> bool {
        let mut positions = key
            .shape_args
            .iter()
            .filter_map(|shape| match self.types().get_index(*shape) {
                IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => Some(*parameter),
                _ => None,
            })
            .filter(|parameter| (*parameter as usize) >= function.params.len())
            .collect::<Vec<_>>();
        positions.sort_unstable();
        positions.dedup();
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
        let ty = MirType::semantic(self.types().primitive(Primitive::Numerus));
        for position in positions {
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
                        _ => None,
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

    /// Reuse an exact key or append a substituted clone and its metadata.
    /// The boolean result reports freshness so only a new instance is queued.
    /// Type-only substitution precedes helper and edge-policy specialization;
    /// shape interning waits until the mutable finalization pass.
    ///
    /// The per-run key limit and specialization failures append errors and yield
    /// `None`. Missing source/order/type arguments also yield `None`; callers
    /// construct keys from the same template metadata to avoid those cases.
    /// Failed creation can consume IDs or leave appended helpers behind.
    fn ensure_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<(MirFunctionId, bool)> {
        if let Some(existing) = self.instance_index.get(key).copied() {
            return Some((existing, false));
        }
        if self.monomorphizations.len() >= MAX_MONOMORPHIZATIONS {
            self.lowerer.errors.push(MirError::validation(
                span,
                format!("generic monomorphization limit exceeded ({MAX_MONOMORPHIZATIONS})"),
            ));
            return None;
        }

        let source = template.source?;
        let params = self.generic_param_order.get(&source)?;
        let mut bindings = MirGenericBindings::default();
        let mut type_args = key.type_args.iter();
        for param in params {
            if param.kind == ParamKind::Typus {
                bindings.insert(param.name, *type_args.next()?);
            }
        }

        let id = self.next_id;
        self.next_id = MirFunctionId(self.next_id.0 + 1);
        let mut instance = template.clone();
        instance.id = id;
        if !self.append_runtime_carrier_params(&mut instance, key, span) {
            return None;
        }
        if !self.substitute_function(&mut instance, &bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(&mut instance, &bindings, span) {
            return None;
        }
        if !self.resolve_deferred_tensor_limes(template.id, key, &mut instance, span) {
            return None;
        }

        let metadata_template = self
            .lowerer
            .device_function_metadata
            .get(&template.id)
            .copied();
        let prelaunch_instance = if let Some(mut metadata) = metadata_template {
            metadata.identity.parent = id;
            if let Some(prelaunch_tpl_id) = metadata.prelaunch
                && let Some(mut prelaunch) = self.prelaunch_templates.get(&prelaunch_tpl_id).cloned()
            {
                let prelaunch_id = self.next_id;
                self.next_id = MirFunctionId(self.next_id.0 + 1);
                prelaunch.id = prelaunch_id;
                if !self.substitute_function(&mut prelaunch, &bindings, span) {
                    return None;
                }
                if !self.specialize_synthetic_callees(&mut prelaunch, &bindings, span) {
                    return None;
                }
                metadata.prelaunch = Some(prelaunch_id);
                Some((metadata, Some(prelaunch)))
            } else {
                metadata.prelaunch = None;
                Some((metadata, None))
            }
        } else {
            None
        };

        self.function_index.insert(id, self.lowerer.functions.len());
        self.lowerer.functions.push(instance);
        // Device-role rows are keyed by function id, so a minted instance
        // starts without the template's explicit facts. Copy (not move) the
        // template row with the instance as its parent — package
        // instantiation still reads the original template row.
        if let Some((metadata, prelaunch)) = prelaunch_instance {
            if let Some(prelaunch) = prelaunch {
                self.function_index
                    .insert(prelaunch.id, self.lowerer.functions.len());
                self.lowerer.functions.push(prelaunch);
            }
            self.lowerer.device_function_metadata.insert(id, metadata);
        }
        self.monomorphizations
            .push(MirMonomorphization { key: key.clone(), function: id });
        self.instance_index.insert(key.clone(), id);
        Some((id, true))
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
        let Some(params) = self.generic_param_order.get(&key.source).cloned() else {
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
            let Some(actual_policy) = typus_param_ordinal(&params, symbol)
                .and_then(|ordinal| key.type_args.get(ordinal))
                .map(|ty| ty.semantic_id())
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
                call.intrinsic = MirIntrinsic::TensorLimes(dispatch);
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
    /// each helper body; originals remain in the function vector.
    ///
    /// This walk assumes the param-bearing helper call graph is acyclic: clones
    /// are registered only after their callees have been specialized. Acyclicity
    /// is not verified here. A `false` result propagates a recorded error.
    fn specialize_synthetic_callees(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        span: Span,
    ) -> bool {
        let mut specialized: FxHashMap<MirFunctionId, MirFunctionId> = FxHashMap::default();
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if let MirStatementKind::Call { callee, .. } = &mut statement.kind
                    && !self.specialize_synthetic_callee(callee, bindings, span, &mut specialized)
                {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.specialize_synthetic_callee(callee, bindings, span, &mut specialized)
            {
                return false;
            }
        }
        true
    }

    /// Patch one eligible helper call, leaving definitions, concrete helpers,
    /// source-owned functions, and missing IDs unchanged. The local reuse map
    /// avoids duplicate clones among sibling calls; nested helper walks own
    /// their own maps. A failed clone is not published, but consumed IDs remain.
    fn specialize_synthetic_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        span: Span,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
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
        if candidate.source.is_some() || !function_contains_param(self.types(), candidate) {
            return true;
        }
        let mut clone = candidate.clone();
        let id = self.next_id;
        self.next_id = MirFunctionId(self.next_id.0 + 1);
        clone.id = id;
        if !self.substitute_function(&mut clone, bindings, span) {
            return false;
        }
        if !self.specialize_synthetic_callees(&mut clone, bindings, span) {
            return false;
        }
        self.function_index.insert(id, self.lowerer.functions.len());
        self.lowerer.functions.push(clone);
        specialized.insert(helper, id);
        *callee = MirCallee::Function(id);
        true
    }

    /// Apply read-only type substitution to declarations and statement metadata,
    /// including definition callees on ordinary and failable calls. This is a
    /// partial mutation on failure, and missing interned types can remain
    /// deferred even on success; finalization must complete them before use.
    fn substitute_function(&mut self, function: &mut MirFunction, bindings: &MirGenericBindings, span: Span) -> bool {
        if let Err(error) =
            super::bounded_byte_instantiation::preserve_index_results(self.lowerer.types, function, bindings)
        {
            self.lowerer.errors.push(error);
            return false;
        }
        for param in &mut function.params {
            if !self.substitute_ty_in_place(&mut param.ty, bindings, span) {
                return false;
            }
        }
        for local in &mut function.locals {
            if !self.substitute_ty_in_place(&mut local.ty, bindings, span) {
                return false;
            }
        }
        for temp in &mut function.temps {
            if !self.substitute_ty_in_place(&mut temp.ty, bindings, span) {
                return false;
            }
        }
        if !self.substitute_ty_in_place(&mut function.return_ty, bindings, span) {
            return false;
        }
        if let Some(error_ty) = &mut function.error_ty
            && !self.substitute_ty_in_place(error_ty, bindings, span)
        {
            return false;
        }

        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if !self.substitute_statement(statement, bindings, span) {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.substitute_callee(callee, bindings, span)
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
        span: Span,
    ) -> bool {
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => self.substitute_value(value, bindings, span),
            MirStatementKind::Call { callee, destination, args }
                if self.is_builtin_ordering_call(callee, bindings, span) =>
            {
                // Built-in and tuple ordering has no genus method to call.
                // Preserve the destination and operand order while replacing
                // the contract call with the compiler-supplied implementation.
                let destination = destination.take();
                let args = std::mem::take(args);
                let return_ty = MirType::semantic(self.types().primitive(Primitive::Numerus));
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
            MirStatementKind::Call { callee, .. } => self.substitute_callee(callee, bindings, span),
            MirStatementKind::RuntimeCall { call, .. } => self.substitute_runtime_call(call, bindings, span),
            MirStatementKind::Construct { aggregate, .. } => self.substitute_aggregate(aggregate, bindings, span),
        }
    }

    /// Substitute explicit type witnesses and resolve concrete contract methods.
    /// ID-based and indirect callees are untouched. A missing contract method
    /// can append an error while this returns `true`; the error list, not this
    /// boolean alone, determines whether the pass succeeded.
    fn substitute_callee(&mut self, callee: &mut MirCallee, bindings: &MirGenericBindings, span: Span) -> bool {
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
            *type_arg = match self.substitute_ty(*type_arg, bindings, span) {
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
    fn is_builtin_ordering_call(&mut self, callee: &MirCallee, bindings: &MirGenericBindings, span: Span) -> bool {
        let MirCallee::Definition { source, type_args } = callee else {
            return false;
        };
        if self.types().ordering_contract != Some(*source) {
            return false;
        }
        let Some(witness) = type_args.first() else {
            return false;
        };
        let Some(witness) = self.substitute_ty(*witness, bindings, span) else {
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
        let method = *self.contract_methods.get(&source)?;
        let witness = type_args.first()?.semantic_id();
        if type_contains_param(self.types(), witness) {
            return None;
        }
        let genus = struct_def_of(self.types(), witness);
        let target = genus.and_then(|genus| self.genus_methods.get(&(genus, method)).copied());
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
    fn substitute_value(&mut self, value: &mut MirValue, bindings: &MirGenericBindings, span: Span) -> bool {
        match self.substitute_ty(value.ty, bindings, span) {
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
        span: Span,
    ) -> bool {
        call.return_ty = match self.substitute_ty(call.return_ty, bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            conversion.source_ty = match self.substitute_ty(conversion.source_ty, bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
            conversion.target_ty = match self.substitute_ty(conversion.target_ty, bindings, span) {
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
        span: Span,
    ) -> bool {
        aggregate.ty = match self.substitute_ty(aggregate.ty, bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        true
    }

    /// Reuse an already-interned substitution without mutating the type arena.
    /// `Some(ty)` can still contain parameters when concrete metadata is absent;
    /// finalization retries with a mutable arena. Other generic errors append a
    /// validation error and return `None`.
    fn substitute_ty(&mut self, ty: MirType, bindings: &MirGenericBindings, span: Span) -> Option<MirType> {
        if !type_contains_param(self.types(), ty.semantic_id()) {
            return Some(ty);
        }
        match instantiate_existing_generic_type(self.types(), ty, bindings, span) {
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
    fn substitute_ty_in_place(&mut self, ty: &mut MirType, bindings: &MirGenericBindings, span: Span) -> bool {
        match self.substitute_ty(*ty, bindings, span) {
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
    fn apply_rewrites(&mut self, rewrites: Vec<Rewrite>) {
        for rewrite in rewrites {
            let Some(function) = self
                .function_index
                .function_mut(&mut self.lowerer.functions, rewrite.function)
            else {
                continue;
            };
            let Some(block) = function.blocks.get_mut(rewrite.block_index) else {
                continue;
            };
            match rewrite.location {
                CallLocation::Statement(statement_index) => {
                    if let Some(MirStatement { kind: MirStatementKind::Call { callee, args, .. }, .. }) =
                        block.statements.get_mut(statement_index)
                    {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(rewrite.shape_carriers);
                    }
                }
                CallLocation::Terminator => {
                    if let MirTerminatorKind::TryCall { callee, args, .. } = &mut block.terminator.kind {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(rewrite.shape_carriers);
                    }
                }
            }
        }
    }

    /// Retain only templates transitively named by kept definition calls.
    /// All non-template functions survive. This compacts the function vector,
    /// so the positional function index must not be used afterward.
    fn remove_templates(&mut self) {
        let mut template_ids = self
            .templates
            .values()
            .map(|function| function.id)
            .collect::<FxHashSet<_>>();
        template_ids.extend(self.prelaunch_templates.keys().copied());
        // A call site whose caller is param-polymorphic keeps the template's
        // source `DefId` (see `seed_worklist`), and the runner resolves a
        // `Definition` callee through that index. Dropping a still-referenced
        // template would leave the call with no function to run, so those are
        // retained. A concrete instance of the same source is appended after
        // its template, so the `DefId` index still prefers the concrete one.
        let retained_sources = self.referenced_template_sources(&template_ids);
        let retained_prelaunch_ids: FxHashSet<MirFunctionId> = retained_sources
            .iter()
            .filter_map(|source| self.templates.get(source))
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
                if !self.templates.contains_key(&source) || !retained_sources.insert(source) {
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
                        radix_types::AppliedArg::Via(_) => {}
                    }
                }
                let raw_ty = self.field_projection_ty(MirType::semantic(*base), field, span)?;
                instantiate_existing_generic_type_with_index(
                    self.types(),
                    raw_ty,
                    &type_bindings,
                    &shape_bindings,
                    span,
                    &self.type_index,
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
            MirConstant::Int(_) => Primitive::Numerus,
            MirConstant::UInt(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Numerus, radix_semantic::NumericWidth::U64)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Numerus)),
                ));
            }
            // An exact bignum constant is the unbounded integer.
            MirConstant::Magnus(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Numerus, radix_semantic::NumericWidth::Inf)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Numerus)),
                ));
            }
            MirConstant::Bool(_) => Primitive::Bivalens,
            MirConstant::Unit => Primitive::Vacuum,
            MirConstant::String(_) => Primitive::Textus,
            MirConstant::Ascii(_) => Primitive::Ascii,
            MirConstant::Nil => Primitive::Nihil,
            MirConstant::Octeti(_) => Primitive::Octeti,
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
            MirConstant::Float(_) | MirConstant::ShapeSize { .. } => Primitive::Fractus,
        };
        Some(MirType::semantic(self.lowerer.types.primitive(primitive)))
    }

    /// Test original-template identity, not source identity: clones retain the
    /// same source definition but must still be eligible for worklist scanning.
    fn is_template_function(&self, function: &MirFunction) -> bool {
        self.templates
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

/// Zero-based position of `name` among the `typus` parameters. A key's
/// `type_args` index only typus parameters, so `magnitudo` entries do not
/// advance the ordinal.
fn typus_param_ordinal(params: &[OrderedParam], name: Symbol) -> Option<usize> {
    let mut ordinal = 0_usize;
    for param in params {
        if param.kind != ParamKind::Typus {
            continue;
        }
        if param.name == name {
            return Some(ordinal);
        }
        ordinal += 1;
    }
    None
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
            _ => {}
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
            HirItemKind::Function(function) => {
                if !function.field_walk_template {
                    let params = generic_param_names(&function.type_params);
                    if !params.is_empty() {
                        order.insert(item.def_id, params);
                    }
                }
            }
            HirItemKind::Struct(strukt) => {
                let class_params = generic_param_names(&strukt.type_params);
                for method in &strukt.methods {
                    let method_params = generic_param_names(&method.func.type_params);
                    // A method generic shadows the class parameter with the same name.
                    let mut params = class_params
                        .iter()
                        .filter(|class_param| {
                            !method_params
                                .iter()
                                .any(|method_param| method_param.name == class_param.name)
                        })
                        .copied()
                        .collect::<Vec<_>>();
                    params.extend(method_params);
                    if !params.is_empty() {
                        order.insert(method.def_id, params);
                    }
                }
            }
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }
    order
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
            let resolved_base = resolve_parent_shape_binding(types, *base, parent_shape_bindings)?;
            if resolved_base == *base {
                return Some(shape);
            }
            if let Some(value) = radix_types::evaluate_index_dimension(resolved_base, types).ok()? {
                let value = i128::from(value).checked_add(*offset)?;
                if value < 0 {
                    return None;
                }
                return find_literal_index(types, u64::try_from(value).ok()?);
            }
            (0..types.index_count()).find_map(|index| {
                let candidate = u32::try_from(index).ok().map(IndexId)?;
                matches!(
                    types.get_index(candidate),
                    IndexExpr::Affine { base, offset: candidate_offset }
                        if *base == resolved_base && *candidate_offset == *offset
                )
                .then_some(candidate)
            })
        }
        IndexExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return None;
            }
            let resolved_numerator = resolve_parent_shape_binding(types, *numerator, parent_shape_bindings)?;
            if resolved_numerator == *numerator {
                return Some(shape);
            }
            if let Some(value) = radix_types::evaluate_index_dimension(resolved_numerator, types).ok()? {
                if value % *divisor != 0 {
                    return None;
                }
                return find_literal_index(types, value / *divisor);
            }
            (0..types.index_count()).find_map(|index| {
                let candidate = u32::try_from(index).ok().map(IndexId)?;
                matches!(
                    types.get_index(candidate),
                    IndexExpr::Divide { numerator, divisor: candidate_divisor }
                        if *numerator == resolved_numerator && *candidate_divisor == *divisor
                )
                .then_some(candidate)
            })
        }
        IndexExpr::Tuple(dims) => {
            let resolved = dims
                .iter()
                .map(|dim| resolve_parent_shape_binding(types, *dim, parent_shape_bindings))
                .collect::<Option<Vec<_>>>()?;
            (resolved == *dims).then_some(shape).or_else(|| {
                (0..types.index_count()).find_map(|index| {
                    let candidate = u32::try_from(index).ok().map(IndexId)?;
                    matches!(types.get_index(candidate), IndexExpr::Tuple(candidate_dims) if candidate_dims == &resolved)
                        .then_some(candidate)
                })
            })
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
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
                _ => None,
            }),
        _ => None,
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
                radix_syntax::GenericParamKind::Typus => ParamKind::Typus,
                radix_syntax::GenericParamKind::Magnitudo => ParamKind::Magnitudo,
                radix_syntax::GenericParamKind::Via => ParamKind::Via,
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
    finalize_monomorphized_shapes_with_device_metadata(hir, types, functions, monomorphizations, None)
}

pub(super) fn finalize_monomorphized_shapes_with_device_metadata(
    hir: &radix_hir::HirModule,
    types: &mut TypeTable,
    functions: &mut [MirFunction],
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: Option<&super::MirDeviceFunctionMetadataMap>,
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
        let shape_bindings = shape_bindings_for_key(params, &monomorphization.key.shape_args);
        if let Some(function) = function_index.function_mut(functions, monomorphization.function)
            && finalize_function_shapes(types, function, &type_bindings, &shape_bindings, &index, &mut errors)
        {
            fold_literal_tensor_extents(types, function);
            if function_contains_param(types, function) {
                errors.push(MirError::validation(
                    function.span,
                    format!("function f{} contains unresolved generic type parameter", function.id.0),
                ));
            }
        }
        if let Some(prelaunch_id) = device_function_metadata
            .and_then(|metadata| metadata.get(&monomorphization.function))
            .and_then(|row| row.prelaunch)
            && let Some(prelaunch) = function_index.function_mut(functions, prelaunch_id)
            && finalize_function_shapes(types, prelaunch, &type_bindings, &shape_bindings, &index, &mut errors)
        {
            fold_literal_tensor_extents(types, prelaunch);
            if function_contains_param(types, prelaunch) {
                errors.push(MirError::validation(
                    prelaunch.span,
                    format!("function f{} contains unresolved generic type parameter", prelaunch.id.0),
                ));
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
        super::expand_deferred_vector_ops(types, function, &mut errors);
    }
    errors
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
    let operand_key = |operand: &MirOperand| match operand {
        MirOperand::Temp(temp) => Some(PlaceKey::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(PlaceKey::of(&place.base)),
        _ => None,
    };
    let mut intrinsic_fed: FxHashSet<PlaceKey> = FxHashSet::default();
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && !matches!(call.intrinsic, MirIntrinsic::Convert(_))
        {
            intrinsic_fed.extend(call.args.iter().filter_map(operand_key));
        }
    }
    loop {
        let before = intrinsic_fed.len();
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && place.projections.is_empty()
                && intrinsic_fed.contains(&PlaceKey::of(&place.base))
                && let MirValueKind::Operand(source) = &value.kind
                && let Some(source) = operand_key(source)
            {
                intrinsic_fed.insert(source);
            }
        }
        if intrinsic_fed.len() == before {
            break;
        }
    }
    let literal_extent = |local: MirLocalId, axis: u32| -> Option<i64> {
        let decl = function.locals.iter().find(|decl| decl.id == local)?;
        let Type::Tensor(_, shape) = types.get(decl.ty.semantic_id()) else {
            return None;
        };
        let dims = radix_types::i64s_from_literal_index(*shape, types)?;
        dims.get(usize::try_from(axis).ok()?).copied()
    };
    let mut folds = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            if !place.projections.is_empty() || intrinsic_fed.contains(&PlaceKey::of(&place.base)) {
                continue;
            }
            let MirValueKind::TensorExtent { tensor: MirOperand::Place(tensor), axis } = &value.kind else {
                continue;
            };
            let (MirPlaceBase::Local(local), []) = (&tensor.base, tensor.projections.as_slice()) else {
                continue;
            };
            if let Some(extent) = literal_extent(*local, *axis) {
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

/// Finalize supported types in one instance, then repair/fold shape constants
/// and static checks. Returns `false` after the first type failure in this
/// function, preserving earlier mutations and appending the diagnostic.
fn finalize_function_shapes(
    types: &mut TypeTable,
    function: &mut MirFunction,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    index: &ExistingTypeIndex,
    errors: &mut Vec<MirError>,
) -> bool {
    let span = function.span;
    for param in &mut function.params {
        param.ty = match finalize_type_shapes(types, param.ty, type_bindings, shape_bindings, span, index, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    for local in &mut function.locals {
        local.ty = match finalize_type_shapes(types, local.ty, type_bindings, shape_bindings, span, index, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    for temp in &mut function.temps {
        temp.ty = match finalize_type_shapes(types, temp.ty, type_bindings, shape_bindings, span, index, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    function.return_ty =
        match finalize_type_shapes(types, function.return_ty, type_bindings, shape_bindings, span, index, errors) {
            Some(ty) => ty,
            None => return false,
        };
    function.error_ty = match function.error_ty {
        Some(error_ty) => {
            match finalize_type_shapes(types, error_ty, type_bindings, shape_bindings, span, index, errors) {
                Some(error_ty) => Some(error_ty),
                None => return false,
            }
        }
        None => None,
    };
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if !finalize_statement_shapes(types, statement, type_bindings, shape_bindings, span, index, errors) {
                return false;
            }
        }
    }
    // TensorFromFlat producers may carry source-local shape indices: repair
    // them from the finalized result type before the general constant walk.
    // Ignore the helpers' success flags deliberately; unresolvable terms stay
    // intact for the caller's single shape-size survivor diagnostic. Static
    // checks are folded last so they can see the rewritten scalar constants.
    let _ = substitute_tensor_from_flat_shape_size_constants(types, function, shape_bindings);
    let _ = substitute_shape_size_constants(types, function, shape_bindings);
    fold_static_shape_checks(types, function);
    true
}

/// Finalize result, aggregate, and conversion endpoint types stored directly
/// in statements, not types nested in value/operation payloads. Ordinary call
/// payloads are left alone here; call discovery and earlier substitution own
/// their callee rewrites. Terminators are not visited by this helper.
fn finalize_statement_shapes(
    types: &mut TypeTable,
    statement: &mut MirStatement,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
    index: &ExistingTypeIndex,
    errors: &mut Vec<MirError>,
) -> bool {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => {
            value.ty = match finalize_type_shapes(types, value.ty, type_bindings, shape_bindings, span, index, errors) {
                Some(ty) => ty,
                None => return false,
            };
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            call.return_ty =
                match finalize_type_shapes(types, call.return_ty, type_bindings, shape_bindings, span, index, errors) {
                    Some(ty) => ty,
                    None => return false,
                };
            if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                conversion.source_ty = match finalize_type_shapes(
                    types,
                    conversion.source_ty,
                    type_bindings,
                    shape_bindings,
                    span,
                    index,
                    errors,
                ) {
                    Some(ty) => ty,
                    None => return false,
                };
                conversion.target_ty = match finalize_type_shapes(
                    types,
                    conversion.target_ty,
                    type_bindings,
                    shape_bindings,
                    span,
                    index,
                    errors,
                ) {
                    Some(ty) => ty,
                    None => return false,
                };
            } else if let MirIntrinsic::FilumReduce(filum) = &mut call.intrinsic {
                let Some(term_ty) =
                    finalize_type_shapes(types, filum.term_ty, type_bindings, shape_bindings, span, index, errors)
                else {
                    return false;
                };
                filum.term_ty = term_ty;
                if let Some(group) = &mut filum.group {
                    for key in &mut group.keys {
                        let Some(key_ty) =
                            finalize_type_shapes(types, key.key_ty, type_bindings, shape_bindings, span, index, errors)
                        else {
                            return false;
                        };
                        key.key_ty = key_ty;
                    }
                    if !super::control::finalize_filum_group_dimensions(
                        types,
                        call.return_ty,
                        group,
                        statement.span,
                        errors,
                    ) {
                        return false;
                    }
                }
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            aggregate.ty =
                match finalize_type_shapes(types, aggregate.ty, type_bindings, shape_bindings, span, index, errors) {
                    Some(ty) => ty,
                    None => return false,
                };
        }
        MirStatementKind::Call { .. } => {}
    }
    true
}

/// Intern one type/shape substitution using the batch index, translating a
/// generic error into the lowering error surface. `None` follows a diagnostic;
/// `Some` refers to the same, possibly extended, lowering arena.
fn finalize_type_shapes(
    types: &mut TypeTable,
    ty: MirType,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
    index: &ExistingTypeIndex,
    errors: &mut Vec<MirError>,
) -> Option<MirType> {
    match instantiate_generic_type_with_shapes_with_index(types, ty, type_bindings, shape_bindings, span, index) {
        Ok(ty) => Some(ty),
        Err(error) => {
            errors.push(MirError::validation(error.span, error.message));
            None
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
        MirShapeExpr::ScalarArgument { argument } => match args.get(usize::try_from(*argument).ok()?)? {
            MirOperand::Constant(MirConstant::Int(value)) => u64::try_from(*value).ok(),
            MirOperand::Constant(MirConstant::UInt(value)) => Some(*value),
            // An extent/tuple-size fold is an integral value carried as a float;
            // bare size-parameter folds use the integer arms above.
            MirOperand::Constant(MirConstant::Float(value)) => float_shape_extent(*value),
            _ => None,
        },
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
    let (Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Vector(_, shape) | Type::Sparsa(_, shape)) =
        types.get(ty)
    else {
        return None;
    };
    let dim = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => *dims.get(usize::try_from(axis).ok()?)?,
        _ if axis == 0 => *shape,
        _ => return None,
    };
    match types.get_index(dim) {
        IndexExpr::Literal(value) => Some(*value),
        _ => None,
    }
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
                    MirIntrinsic::TensorLimes(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp))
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
        | IndexExpr::Divide { .. } => 1,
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
