//! Coordinate typed-HIR kernel legality, host launch visibility, and device-region checks.
//!
//! Input is one typechecked module with its matching resolver, type/index arenas, interner,
//! and resolved tensor-edge-policy table. The semantic coordinator runs this after literal and
//! constant folding and independence checking, before later HIR transformations can erase the
//! constructs inspected here. Optional helper IDs must already have independent eligibility
//! proofs; admitting them here does not change their authored roles or host visibility.
//!
//! This file collects local callable/member facts, dispatches body checks, checks reachable
//! exact policy callbacks and supplied helpers, and records call cycles. `kernel_legality_body`
//! owns expression/effect and call classification; `kernel_legality_types` owns recursive type
//! classification. Legacy fragment bodies receive only the raw-lane-id scan here;
//! user-authored fragment definition checks are no longer run by the coordinator.
//! `device_region` adds region-specific checks
//! and uses the selected target for its loop-control restriction.
//!
//! Output is a `KernelLegalityReport` with accumulated errors, warnings, and local call-graph
//! facts. Errors are structured lowering refusals, not early returns; callers must reject an
//! error-bearing report. Graph edges reflect the body walk's recognized calls, not arbitrary
//! dynamic dispatch or every imported body, and regions contribute no graph roots. Input HIR,
//! arenas, and side tables remain unchanged. No files are accessed, processes launched, or
//! device work executed.
//!
//! `kernel_requirements` consumes the graph and cycle set to infer per-target capability.
//! A clean legality report is not a target-admission or lowerability certificate; the later
//! device-safe MIR boundary can still reject an unsupported representation.

use super::kernel_legality_body::{
    check_host_block, check_host_function, check_kernel_function, check_policy_callback,
};
use crate::{
    ResolvedTensorEdgePolicy, Resolver, SemanticError, SemanticErrorKind, TensorEdgePolicyTable,
    Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirAnnotation, HirFunction, HirItemKind, HirModule};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;
use std::sync::LazyLock;

/// The struct definition a type names, peeling refs, applications and aliases.
/// `None` for every other type (a contract, a primitive, …).
pub fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Tensor methods withheld from the device-method vocabulary: the reduction/arg-reduction
/// family, the higher-order combine family, and attention, whose source lowering is still
/// fail-closed. The device set is derived from this list.
pub const DEVICE_EXCLUDED: &[radix_intrinsics::IntrinsicId] = &[
    // Rounding is admitted for AIR forward paths only; no device lowering is proven.
    radix_intrinsics::IntrinsicId::Round,
    radix_intrinsics::IntrinsicId::Max,
    radix_intrinsics::IntrinsicId::Min,
    radix_intrinsics::IntrinsicId::Argmax,
    radix_intrinsics::IntrinsicId::Argmin,
    radix_intrinsics::IntrinsicId::Reduce,
    radix_intrinsics::IntrinsicId::Cumulate,
    radix_intrinsics::IntrinsicId::Map,
    radix_intrinsics::IntrinsicId::Filter,
    radix_intrinsics::IntrinsicId::Attention,
];

/// Derived device-method admission set: AIR tensor intrinsics except `DEVICE_EXCLUDED`.
/// Computed once from the shared tensor rows, so there is no second literal list to drift.
static ALLOWED_DEVICE_METHODS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    super::air_tensor_intrinsics::ALLOWED_TENSOR_INTRINSICS
        .iter()
        .copied()
        .filter(|method| !DEVICE_EXCLUDED.contains(method))
        .map(radix_intrinsics::IntrinsicId::canonical_key)
        .collect()
});

/// Borrow the lazily initialized device-method name set.
///
/// This test-support surface lets intrinsic-bijection checks derive candidates from the same
/// table as device-method checking. Names come from the shared AIR tensor list with
/// `DEVICE_EXCLUDED` removed; ordering follows that list. Membership alone does not admit a
/// call: callers may also require a typed device receiver or other semantic evidence.
#[doc(hidden)]
#[must_use]
pub fn allowed_device_methods() -> &'static [&'static str] {
    ALLOWED_DEVICE_METHODS.as_slice()
}

/// Whether `method` is in the derived device-method set.
pub fn is_allowed_device_method(method: &str) -> bool {
    radix_intrinsics::IntrinsicId::from_canonical_key(method).is_some_and(|id| {
        super::air_tensor_intrinsics::ALLOWED_TENSOR_INTRINSICS.contains(&id)
            && !DEVICE_EXCLUDED.contains(&id)
    })
}

/// A kernel body performs a host operation (I/O, console, conversation).
pub const ISSUE_HOST_EFFECT: &str = "nucleum_host_effect";
/// A kernel is async, a generator, awaits, or yields.
pub const ISSUE_ASYNC: &str = "nucleum_async";
/// A kernel names a value type that needs the host (heap text, unbounded
/// collections, dynamic values, host handles).
pub const ISSUE_HOST_TYPE: &str = "nucleum_host_type";
/// A kernel names the unsized `int` (`numerus`) type; kernels require an
/// explicit integer width (`i32`, `i64`, etc.).
pub const ISSUE_KERNEL_INT: &str = "nucleum_int_not_allowed";
/// A kernel names a bare or symbolic-width `signed`, `unsigned`, or `decimal`:
/// a fixed-width host default that never allocates, but a kernel requires a
/// concrete width (`i64`, `u64`, `d64`).
pub const ISSUE_NUMERIC_WIDTH_REQUIRED: &str = "kernel_numeric_width_required";
/// A kernel names a `saturating<float>` cell: the language admits it, but
/// its device lowering is not built. The issue retires when that lowering
/// lands.
pub const ISSUE_SATURATING_FLOAT_NOT_BUILT: &str = "nucleum_saturating_float_not_built";
/// A kernel names a ranged float cell: device code applies no float range
/// enforcement yet.
pub const ISSUE_RANGED_FLOAT_NOT_BUILT: &str = "nucleum_ranged_policy_not_built";
/// A kernel names a list with no upper size (`list<T, size 1…∞>`): a kernel
/// unrolls every slot up to the maximum, so it needs a finite constant one.
pub const ISSUE_UNBOUNDED_LIST_SIZE: &str = "nucleum_unbounded_list_size";
/// A kernel uses compiler-internal workgroup state (atomics, barriers).
pub const ISSUE_WORKGROUP: &str = "nucleum_workgroup";
/// A kernel calls something that is not a kernel or an approved intrinsic.
pub const ISSUE_HOST_CALL: &str = "nucleum_host_call";
/// Host code calls a private kernel (only public kernels are launchable).
pub const ISSUE_PRIVATE_HOST_CALL: &str = "nucleum_private_host_call";
/// A kernel body installs a local handler.
pub const ISSUE_RECOVERY: &str = "nucleum_recovery";
/// A kernel declares a typed error channel `⇥ E` (any `E` other than text).
/// A kernel may declare `⇥ text` and nothing else: text is the one failure
/// channel a device dispatch can carry.
pub const ISSUE_TYPED_ERROR_CHANNEL: &str = "nucleum_typed_error_channel";
/// User source calls a thread-id builtin (`global_invocation_id()` and its
/// siblings). They are raw lane ids, a compiler-internal lowering surface;
/// the parallel pattern is a `filum` loop.
pub const ISSUE_RAW_LANE_ID: &str = "nucleum_raw_lane_id";
/// A kernel parameter is named after a thread-id builtin. The name alone
/// selects the builtin in the device ABI, so it is the raw lane id under
/// another spelling.
pub const ISSUE_RAW_LANE_ID_PARAM: &str = "nucleum_raw_lane_id_param";
/// A kernel or device region attempts a parallel write to a bit-packed
/// non-native integer tensor (`mut tensor<uK|iK, …>`), which shares 32-bit
/// storage words across adjacent lanes.
pub const ISSUE_PACKED_TENSOR_WRITE: &str = "nucleum_packed_tensor_write_unsupported";
/// A kernel, kernel helper, or device region contains an unbounded `∞` loop
/// (`for ∞` or `for range start ‥ ±∞`), which is host-only.
pub const ISSUE_UNBOUNDED_LOOP: &str = "nucleum_unbounded_loop";
/// Warning issue for the legacy positional lane ABI: a non-value-returning kernel with at
/// least three parameters ends in `u32`, not named as a raw builtin. This signature heuristic
/// recommends `filum`; a trailing `u32` in other signatures is an ordinary input.
pub const ISSUE_POSITIONAL_LANE_PARAM: &str = "positional_lane_param";

/// Outcome of the legality pass.
///
/// `errors` are hard refusals; `warnings` are advisory. The graph and cycle set feed requirement
/// inference; neither their presence nor an empty diagnostic list certifies target support.
/// The default is an empty report and does not prove that a module was checked. Definition IDs
/// remain local to the input HIR/resolver; this report owns no HIR or type arena.
#[derive(Debug, Clone, Default)]
pub struct KernelLegalityReport {
    /// Hard findings, deduplicated by issue, source byte span, and ordered argument encoding.
    /// Order follows checking order, which can include hash-ordered helper/callback traversal.
    pub errors: Vec<SemanticError>,
    /// Non-fatal findings (the positional lane parameter).
    pub warnings: Vec<SemanticError>,
    /// Graph roots on a direct or mutual call cycle, including checked helpers/callbacks.
    /// Recursion is not itself a legality error here; requirement inference reads this set.
    /// It describes recognized graph edges, not cycles hidden behind unclassified calls.
    pub recursive_kernels: FxHashSet<DefId>,
    /// Direct device-body calls, in visit order with duplicates retained. Roots include entry
    /// kernels, reached exact custom `limes` callbacks, and supplied ordinary helpers with local
    /// bodies/signatures. Fragments and regions have no root rows of their own. An empty vector
    /// means no edge was recorded; an absent root may simply be outside this walk's coverage.
    pub kernel_calls: FxHashMap<DefId, Vec<DefId>>,
}

/// What the pass knows about one kernel declared in this module.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct KernelFact {
    /// Whether the definition carries `@ publica`: only public kernels are
    /// launchable from host code.
    pub public: bool,
}

/// Module-level facts shared by the body walk and the type classifier.
#[derive(Debug, Default)]
#[doc(hidden)]
pub struct ModuleFacts {
    /// Local top-level functions and struct methods with a kernel role, keyed by definition.
    pub kernels: FxHashMap<DefId, KernelFact>,
    /// Top-level functions and struct methods with no kernel role; interface methods are absent.
    pub host_functions: FxHashSet<DefId>,
    /// Independently proven helpers admitted in device call position without changing kernel facts.
    pub eligible_helpers: FxHashSet<DefId>,
    /// Callable names for diagnostics, resolved using this module's interner.
    pub names: FxHashMap<DefId, Symbol>,
    /// Struct methods by (struct definition, method name), without distinguishing receiver mode:
    /// the static resolution surface used for method calls in kernel bodies.
    pub method_index: FxHashMap<(DefId, Symbol), DefId>,
    /// Struct field types, keyed by the struct's definition.
    pub struct_fields: FxHashMap<DefId, Vec<TypeId>>,
    /// Enum field types (commune fields plus every variant's), keyed by the
    /// enum's definition.
    pub enum_fields: FxHashMap<DefId, Vec<TypeId>>,
    /// Top-level `const` definitions in this module.
    pub module_consts: FxHashSet<DefId>,
}

/// Borrowed state from one typechecked module; handles and symbols must match these arenas.
/// Recursive alias/reference helpers assume terminating chains. This is trusted analysis input,
/// not a validator for foreign or corrupt IDs; arena lookups may panic if the association is wrong.
pub(super) struct Env<'a> {
    /// Definitions of this module.
    pub facts: &'a ModuleFacts,
    /// Symbol metadata for paths met in bodies.
    pub resolver: &'a Resolver,
    /// Type table for type classification.
    pub types: &'a TypeTable,
    /// Name resolution for symbols.
    pub interner: &'a Interner,
    /// Resolved `limes` edge policies; the callback scan reads their
    /// custom-method definitions.
    pub tensor_edge_policies: &'a TensorEdgePolicyTable,
    /// Selected target for the device-region loop-control exception, not blanket target admission.
    pub target: Target,
}

/// Collect structured diagnostics with deduplication for error identities.
///
/// Error identity is the issue slug, byte-range endpoints, and ordered `name=value` arguments
/// joined by semicolons, not localized diagnostic prose. Identical findings from separate walks
/// collapse; different argument order does not. Warnings are appended without deduplication.
#[derive(Debug, Default)]
pub(super) struct Sink {
    /// Hard refusals, each a `LoweringError` carrying its issue.
    pub errors: Vec<SemanticError>,
    /// Non-fatal findings, each a warning of its `WarningKind`.
    pub warnings: Vec<SemanticError>,
    /// Identity keys of the errors already reported.
    seen: FxHashSet<(&'static str, u32, u32, String)>,
}

impl Sink {
    /// Record a non-fatal finding of warning `kind` with structured `issue`.
    pub fn warn(
        &mut self,
        kind: WarningKind,
        issue: &'static str,
        span: Span,
        args: &[(&'static str, &str)],
    ) {
        let id = match issue {
            ISSUE_POSITIONAL_LANE_PARAM => {
                radix_diagnostics::DiagnosticId::WarnPositionalLaneParam032
            }
            super::batch_sync::ISSUE_BATCH_HOST_SYNC => {
                radix_diagnostics::DiagnosticId::WarnBatchHostSync038
            }
            _ => {
                debug_assert!(false, "unregistered kernel legality warning issue: {issue}");
                radix_diagnostics::DiagnosticId::WarnPositionalLaneParam032
            }
        };
        let mut warning = SemanticError::from_id(id, SemanticErrorKind::Warning(kind), span);
        for (name, value) in args {
            warning = warning.with_arg(name, *value);
        }
        self.warnings.push(warning);
    }

    /// Record a hard refusal of `issue` at `span`, unless its identity key was already recorded.
    /// `args` name definitions, types, and sites; argument order participates in deduplication.
    /// The diagnostic is a `LoweringError` with the issue argument followed by the supplied args.
    pub fn report(&mut self, issue: &'static str, span: Span, args: &[(&'static str, &str)]) {
        let key = (
            issue,
            span.start,
            span.end,
            args.iter()
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join(";"),
        );
        if !self.seen.insert(key) {
            return;
        }
        let id = match issue {
            ISSUE_HOST_EFFECT => radix_diagnostics::DiagnosticId::KernelHostEffect,
            ISSUE_ASYNC => radix_diagnostics::DiagnosticId::KernelAsync,
            ISSUE_HOST_TYPE => radix_diagnostics::DiagnosticId::KernelHostType,
            ISSUE_KERNEL_INT => radix_diagnostics::DiagnosticId::KernelIntNotAllowed,
            ISSUE_NUMERIC_WIDTH_REQUIRED => {
                radix_diagnostics::DiagnosticId::KernelNumericWidthRequired
            }
            ISSUE_SATURATING_FLOAT_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelSaturatingFloatNotBuilt
            }
            ISSUE_RANGED_FLOAT_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelRangedPolicyNotBuilt
            }
            ISSUE_UNBOUNDED_LIST_SIZE => radix_diagnostics::DiagnosticId::KernelUnboundedListSize,
            ISSUE_WORKGROUP => radix_diagnostics::DiagnosticId::KernelWorkgroup,
            ISSUE_HOST_CALL => radix_diagnostics::DiagnosticId::KernelHostCall,
            ISSUE_PRIVATE_HOST_CALL => radix_diagnostics::DiagnosticId::KernelPrivateHostCall,
            ISSUE_RECOVERY => radix_diagnostics::DiagnosticId::KernelRecovery,
            ISSUE_TYPED_ERROR_CHANNEL => radix_diagnostics::DiagnosticId::KernelTypedErrorChannel,
            ISSUE_RAW_LANE_ID => radix_diagnostics::DiagnosticId::KernelRawLaneId,
            ISSUE_RAW_LANE_ID_PARAM => radix_diagnostics::DiagnosticId::KernelRawLaneIdParam,
            ISSUE_PACKED_TENSOR_WRITE => {
                radix_diagnostics::DiagnosticId::KernelPackedTensorWriteUnsupported
            }
            ISSUE_UNBOUNDED_LOOP => radix_diagnostics::DiagnosticId::KernelUnboundedLoop,
            "nucleum_policy_callback_missing" => {
                radix_diagnostics::DiagnosticId::KernelPolicyCallbackMissing
            }
            super::device_region::ISSUE_MACHINA_NESTED => {
                radix_diagnostics::DiagnosticId::DoDeviceNested
            }
            super::device_region::ISSUE_EXIT_CROSSES_BOUNDARY => {
                radix_diagnostics::DiagnosticId::KernelBlockExitCrossesBoundary
            }
            super::device_region::ISSUE_LANE_LOOP_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelRegionLaneLoopNotBuilt
            }
            super::device_region::ISSUE_ALLOC_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelRegionAllocNotBuilt
            }
            super::device_region::ISSUE_LOOP_CONTROL_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelLoopControlNotBuilt
            }
            super::device_region::ISSUE_DEVICE_READ_NOT_BUILT => {
                radix_diagnostics::DiagnosticId::KernelRegionDeviceReadNotBuilt
            }
            _ => {
                debug_assert!(false, "unregistered kernel legality issue: {issue}");
                radix_diagnostics::DiagnosticId::KernelHostEffect
            }
        };
        let mut error = SemanticError::from_id(id, SemanticErrorKind::LoweringError, span);
        for (name, value) in args {
            error = error.with_arg(name, *value);
        }
        self.errors.push(error);
    }
}

/// Check authored entry kernels, host launch sites, and device regions without inferred helpers.
///
/// Uses `Target::HirFaber` for target-sensitive region rules. All inputs must describe the same
/// successfully typechecked module; see `check_with_eligible_helpers_for_target` for the full
/// inspection and failure contract. Fragments receive only the raw-lane-id scan here.
///
/// # Panics
///
/// Invalid type/index handles or interner symbols may panic in the borrowed analysis tables.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> KernelLegalityReport {
    check_with_eligible_helpers_for_target(
        hir,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        &FxHashSet::default(),
        Target::HirFaber,
    )
}

/// Check authored kernels and device regions using `target`, without inferred helper admission.
///
/// The target affects the region loop-control rule, not every backend capability. Inputs and
/// accumulated-diagnostic behavior match `check_with_eligible_helpers_for_target`.
///
/// # Panics
///
/// Invalid type/index handles or interner symbols may panic in the borrowed analysis tables.
#[must_use]
pub fn check_for_target(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
    target: Target,
) -> KernelLegalityReport {
    check_with_eligible_helpers_for_target(
        hir,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        &FxHashSet::default(),
        target,
    )
}

/// Check authored kernels while admitting independently proven ordinary helper IDs.
///
/// Uses `Target::HirFaber`; host calls retain their authored visibility and role. Supply helper
/// IDs from the same HIR's eligibility report. This wrapper trusts that proof and otherwise has
/// the contract of `check_with_eligible_helpers_for_target`.
///
/// # Panics
///
/// Invalid type/index handles or interner symbols may panic in the borrowed analysis tables.
#[must_use]
pub fn check_with_eligible_helpers(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
    eligible_helpers: &FxHashSet<DefId>,
) -> KernelLegalityReport {
    check_with_eligible_helpers_for_target(
        hir,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        eligible_helpers,
        Target::HirFaber,
    )
}

/// Inspect one typed module, admitting independently proven helpers under the selected target.
///
/// HIR, resolver, type/index arenas, interner, and resolved policies must come from one analysis.
/// `eligible_helpers` is trusted proof input, normally selected from that module's eligibility
/// report; IDs are not re-inferred here. Known helper bodies are rechecked with device rules,
/// but a supplied ID missing from the local callable map is silently skipped in that recheck.
/// Empty helper input admits only authored kernels and exact policy callbacks.
///
/// Collects facts, checks function items and struct methods, then reached custom callbacks,
/// supplied ordinary helpers, host entry code, device regions, and call cycles. Violations
/// accumulate in the returned report; no input is mutated and no error short-circuits this
/// orchestration. Missing reachable callback definitions produce a lowering error at the default
/// span. Bodyless functions receive signature checks only. Host namespace calls and imported
/// callee bodies are not exhaustively checked here; a clean report is not a whole-program proof.
///
/// # Panics
///
/// Invalid type/index handles or interner symbols can panic in arena accessors. Recursive
/// alias/reference chains used by body helpers must terminate. Region depth and traversal counters
/// use ordinary integer arithmetic and may panic on overflow when overflow checks are enabled.
#[must_use]
pub fn check_with_eligible_helpers_for_target(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
    eligible_helpers: &FxHashSet<DefId>,
    target: Target,
) -> KernelLegalityReport {
    let mut facts = collect_facts(hir, interner);
    facts.eligible_helpers.clone_from(eligible_helpers);
    let env = Env {
        facts: &facts,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        target,
    };
    let mut sink = Sink::default();
    let mut edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    // Built in the same walk: the callback pass below needs every callable
    // body, not only the kernels checked here.
    let mut callables: FxHashMap<DefId, (&HirFunction, Span)> = FxHashMap::default();

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                check_function(
                    &env,
                    &mut sink,
                    &mut edges,
                    item.def_id,
                    function,
                    item.span,
                );
                callables.insert(item.def_id, (function.as_ref(), item.span));
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    check_function(
                        &env,
                        &mut sink,
                        &mut edges,
                        method.def_id,
                        &method.func,
                        method.span,
                    );
                    callables.insert(method.def_id, (&method.func, method.span));
                }
            }
            _ => {}
        }
    }

    // Custom policy methods are ordinary zero-field methods in source, not
    // `@ nucleum` functions. Admit only exact DefIds retained by the limes
    // sidecar and check those bodies under the same host-free device rules.
    let callback_defs: FxHashSet<DefId> = tensor_edge_policies
        .calls
        .values()
        .filter_map(|policy| match policy {
            ResolvedTensorEdgePolicy::Custom {
                remap, transform, ..
            } => Some(std::iter::once(*remap).chain(transform.iter().copied())),
            ResolvedTensorEdgePolicy::Builtin(_) | ResolvedTensorEdgePolicy::Deferred { .. } => {
                None
            }
        })
        .flatten()
        .collect();
    let mut callback_queue: Vec<DefId> = edges
        .values()
        .flatten()
        .filter(|callee| callback_defs.contains(callee))
        .copied()
        .collect();
    let mut checked_callbacks = FxHashSet::default();
    while let Some(callback) = callback_queue.pop() {
        if !checked_callbacks.insert(callback) {
            continue;
        }
        // The definition must still exist in this module: a policy whose
        // retained DefId names no callable here is itself a refusal.
        let Some((function, span)) = callables.get(&callback).copied() else {
            sink.report("nucleum_policy_callback_missing", Span::default(), &[]);
            continue;
        };
        let callees = check_policy_callback(&env, &mut sink, function, span);
        callback_queue.extend(
            callees
                .iter()
                .filter(|callee| callback_defs.contains(callee))
                .copied(),
        );
        edges.insert(callback, callees);
    }
    for helper in eligible_helpers {
        if let Some((function, span)) = callables.get(helper).copied()
            && !function.is_kernel
        {
            edges.insert(
                *helper,
                check_policy_callback(&env, &mut sink, function, span),
            );
        }
    }
    if let Some(entry) = &hir.entry {
        check_host_block(&env, &mut sink, entry);
    }
    // `@ region device` bodies are device code whatever callable holds them,
    // so they get their own region walk over the whole module.
    super::device_region::check_regions(&env, &mut sink, hir);
    // Batch blocks defer kernel faults, so a host read of a written tensor
    // inside one is a synchronization the author did not spell.
    super::batch_sync::check_batch_sync(&env, &mut sink, hir);

    // Generic kernels may declare `mut tensor<U, …>` where `U` is a signed/unsigned
    // parameter; refuse concrete call sites that instantiate `U`/`I` to a bit-packed
    // non-native width (`u1`..`u63`, `i2`..`i63` excluding `{8, 16, 32}`).
    for call in &types.resolved_generic_calls {
        let Some(callee_id) = call.callee else {
            continue;
        };
        let is_device_callable = facts.kernels.contains_key(&callee_id)
            || eligible_helpers.contains(&callee_id)
            || callback_defs.contains(&callee_id);
        if !is_device_callable {
            continue;
        }
        let Some((function, _)) = callables.get(&callee_id).copied() else {
            continue;
        };
        for param in &function.params {
            if !(matches!(param.mode, radix_hir::HirParamMode::Mut) || types.is_mut_view(param.ty))
            {
                continue;
            }
            if let Some(width) = super::kernel_legality_body::packed_tensor_width_under_bindings(
                param.ty,
                types,
                &call.bindings,
            ) {
                sink.report(
                    ISSUE_PACKED_TENSOR_WRITE,
                    call.call_span,
                    &[("type", &width.faber_marker()), ("site", "parameter")],
                );
            }
        }
    }

    let recursive_kernels = kernels_on_cycles(&edges);
    KernelLegalityReport {
        errors: sink.errors,
        warnings: sink.warnings,
        recursive_kernels,
        kernel_calls: edges,
    }
}

/// Dispatch one callable to its role's checker and collect its callees.
fn check_function(
    env: &Env<'_>,
    sink: &mut Sink,
    edges: &mut FxHashMap<DefId, Vec<DefId>>,
    def_id: DefId,
    function: &HirFunction,
    span: Span,
) {
    if function.is_kernel {
        // A kernel's callees join the call graph, which the recursion scan
        // and the requirement inference read.
        let callees = check_kernel_function(env, sink, function, span);
        edges.insert(def_id, callees);
    } else {
        check_host_function(env, sink, function);
    }
}

/// Snapshot local roles, names, method targets, and nominal members without checking bodies.
/// Interface methods and imported nominal definitions are absent; `eligible_helpers` starts
/// empty and is installed separately so authored role and inferred proof remain distinct.
#[doc(hidden)]
pub fn collect_facts(hir: &HirModule, interner: &Interner) -> ModuleFacts {
    let mut facts = ModuleFacts::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                record_callable(
                    &mut facts,
                    item.def_id,
                    function,
                    &item.annotations,
                    interner,
                );
            }
            HirItemKind::Struct(strukt) => {
                facts.struct_fields.insert(
                    item.def_id,
                    strukt.fields.iter().map(|field| field.ty).collect(),
                );
                for method in &strukt.methods {
                    facts
                        .method_index
                        .insert((item.def_id, method.func.name), method.def_id);
                    record_callable(
                        &mut facts,
                        method.def_id,
                        &method.func,
                        &method.annotations,
                        interner,
                    );
                }
            }
            HirItemKind::Enum(enumeration) => {
                let fields = enumeration
                    .commune_fields
                    .iter()
                    .chain(
                        enumeration
                            .variants
                            .iter()
                            .flat_map(|variant| variant.fields.iter()),
                    )
                    .map(|field| field.ty)
                    .collect();
                facts.enum_fields.insert(item.def_id, fields);
            }
            HirItemKind::Constant(konst) if konst.statica.is_some() => {
                facts.module_consts.insert(item.def_id);
            }
            _ => {}
        }
    }
    facts
}

/// Classify one callable as kernel or host function, noting its publicity.
fn record_callable(
    facts: &mut ModuleFacts,
    def_id: DefId,
    function: &HirFunction,
    annotations: &[HirAnnotation],
    interner: &Interner,
) {
    facts.names.insert(def_id, function.name);
    if function.is_kernel {
        // `@ publica` on any of the item's annotations makes the kernel
        // launchable from host code.
        let public = annotations.iter().any(|annotation| {
            radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
                == Some(radix_syntax::AnnotationFamily::Public)
        });
        facts.kernels.insert(def_id, KernelFact { public });
    } else {
        facts.host_functions.insert(def_id);
    }
}

/// Return graph keys that reach themselves by one or more recorded edges.
/// Roots may be kernels, helpers, or callbacks. Missing adjacency is a leaf, not an error, and
/// duplicates do not affect membership. A fresh reachability walk per root can cost
/// `O(V * (V + E))`; this is not a single strongly-connected-component traversal.
pub(super) fn kernels_on_cycles(edges: &FxHashMap<DefId, Vec<DefId>>) -> FxHashSet<DefId> {
    edges
        .keys()
        .copied()
        .filter(|start| reaches(edges, *start, *start))
        .collect()
}

/// Test nonempty-path reachability, so merely starting at `target` is not evidence of a cycle.
/// Each visited node expands once per query; duplicate edges can still add stack entries.
fn reaches(edges: &FxHashMap<DefId, Vec<DefId>>, from: DefId, target: DefId) -> bool {
    let mut seen = FxHashSet::default();
    let mut stack = Vec::new();
    stack.extend(edges.get(&from).into_iter().flatten().copied());
    while let Some(next) = stack.pop() {
        if next == target {
            return true;
        }
        if seen.insert(next) {
            stack.extend(edges.get(&next).into_iter().flatten().copied());
        }
    }
    false
}
