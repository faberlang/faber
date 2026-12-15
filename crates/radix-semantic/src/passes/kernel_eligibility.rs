//! Read-only eligibility inference for scalar-f32 and fixed-shape tensor-f32 helpers.
//!
//! This pass inventories top-level functions, struct methods, and interface methods in one
//! typechecked HIR module. The resolver, type/index arenas, interner, and tensor-edge-policy
//! side table must belong to that module. The semantic coordinator calls `infer` before
//! helper admission, independence checking, and later HIR specialization; the report therefore
//! describes original typed bodies, not synthesized instances or a selected target's output.
//!
//! Shared checks from `kernel_legality_body` find host effects and illegal value families.
//! A separate whitelist narrows the proof to synchronous f32 arithmetic and bounded tensor
//! operations. An unconditional call scan retains dependencies even below refused constructs;
//! cycle detection and reverse-edge propagation prevent a locally acceptable caller from
//! inheriting proof through recursion, an unknown definition, or an unproved dependency.
//!
//! The result is a `KernelEligibilityReport`, not an emitted device function or a semantic
//! diagnostic list. Shared legality errors make a row `Rejected`; unsupported forms and missing
//! facts leave it `Unproven`. Only `Proven` admits a helper, and the public report fields do not
//! enforce that provenance for manually constructed rows. Authored roles, HIR, types, and input
//! side tables are never changed; no files, processes, or device work are involved.
//!
//! `kernel_legality` can consume the proven IDs without changing their host visibility.
//! `scalar_f32_helpers` narrows the report for portable interface contracts. MIR lowering in
//! `radix-mir-lower` independently checks representation and demand before making device variants;
//! eligibility alone is neither target support nor a lowering or execution certificate.
use super::kernel_legality::{Env, KernelFact, Sink, collect_facts};
use super::kernel_legality_body::check_policy_callback;
use crate::{
    NumericWidth, Primitive, Resolver, SemanticError, TensorEdgePolicyTable, Type, TypeId,
    TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirForMode,
    HirFunction, HirItemKind, HirLiteral, HirLocal, HirModule, HirParamMode, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_lexer::{Interner, Span};

#[path = "kernel_eligibility_device.rs"]
mod device;
pub(crate) use device::MAX_SOURCE_HELPER_FRAMES;

/// Outcome of the bounded helper proof, distinct from authored device role or target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EligibilityStatus {
    /// The local checks succeeded and every retained dependency is also proven and nonrecursive.
    Proven,
    /// Generic parameters are the only remaining local uncertainty; this is not admission.
    Conditional,
    /// The shared device-legality walk found at least one hard violation in this definition.
    Rejected,
    /// The bounded proof is incomplete, unsupported, recursive, or depends on an unproved row.
    Unproven,
}

impl EligibilityStatus {
    /// Return the lowercase report label for this status, without allocation or localization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proven => "proven",
            Self::Conditional => "conditional",
            Self::Rejected => "rejected",
            Self::Unproven => "unproven",
        }
    }
}

/// Owned structured legality diagnostic retained in an eligibility row, without localized prose.
/// Conversion from `SemanticError` preserves the typed registry identity when present, otherwise
/// falls back to the catalog code for the error kind, and retains argument order and values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EligibilityDiagnostic {
    /// Diagnostic catalog code selected from the source error's kind.
    pub code: String,
    /// First structured issue value, or `None` if the source diagnostic had no issue argument.
    /// An explicitly empty issue remains `Some("")`; no category-derived issue is invented.
    pub issue: Option<String>,
    /// Source byte range of the violation in the analyzed module.
    pub span: Span,
    /// Owned argument names and values for later rendering; empty means no arguments were supplied.
    pub args: Vec<(String, String)>,
}
// Own names as well as values so reports need not borrow the diagnostic catalog or source error.
impl From<SemanticError> for EligibilityDiagnostic {
    fn from(error: SemanticError) -> Self {
        Self {
            code: error.diagnostic_id.map_or_else(
                || crate::semantic_spec(error.kind).code.to_owned(),
                |id| id.code().to_owned(),
            ),
            issue: error.issue().map(str::to_owned),
            span: error.span,
            args: error
                .args
                .into_iter()
                .map(|arg| (arg.name.to_owned(), arg.value))
                .collect(),
        }
    }
}

/// Evidence explaining why a row is not a complete proof; multiple reasons may describe one site.
/// Definition IDs and spans retain the analyzed module's identity and source coordinate space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EligibilityReason {
    /// A hard violation reported by the shared device-legality walk.
    Legality(EligibilityDiagnostic),
    /// No implementation body is available, including signature-only interface methods.
    MissingBody,
    /// No original-body analysis exists for this ID, as when a later rewrite adds a definition.
    MissingAnalysis,
    /// A retained direct edge names no function or struct method analyzed by this proof.
    UnresolvedDependency(DefId),
    /// The definition has generic parameters; no concrete-instance proof is established here.
    Generic,
    /// The construct or its type is outside the whitelist, at the supplied source span.
    /// An unsupported local without its own span uses `Span::default()`.
    OutsideSupportedSubset(Span),
    /// A call cannot be admitted as a direct call to a known local candidate at this span.
    UnknownCall(Span),
    /// The definition participates in a direct or mutual call cycle.
    Recursion,
    /// A direct callee is not proven, so this otherwise viable caller lost its proof.
    Dependency(DefId),
}

impl EligibilityReason {
    /// Return this reason's stable category label, not its payload or nested legality issue.
    #[must_use]
    pub const fn issue(&self) -> &'static str {
        match self {
            Self::Legality(_) => "legality",
            Self::MissingBody => "missing_body",
            Self::MissingAnalysis => "missing_analysis",
            Self::UnresolvedDependency(_) => "unresolved_dependency",
            Self::Generic => "generic",
            Self::OutsideSupportedSubset(_) => "outside_supported_subset",
            Self::UnknownCall(_) => "unknown_call",
            Self::Recursion => "recursion",
            Self::Dependency(_) => "dependency",
        }
    }
}

/// One named callable's local proof and dependency inventory.
/// `infer` establishes the status; constructing or editing a row does not rerun any checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionEligibility {
    /// Final status after local checks, cycle detection, and dependency propagation.
    pub status: EligibilityStatus,
    /// Findings accumulated by the scans; not deduplicated or guaranteed to be source-sorted.
    /// In an inferred report, empty means the row is proven, not that its body was unexamined.
    pub reasons: Vec<EligibilityReason>,
    /// Direct callees and exact custom-policy callbacks, sorted by `DefId` and deduplicated by
    /// `infer`. Unknown IDs remain present; empty means no edge was recorded, not no body effects.
    pub dependencies: Vec<DefId>,
}
impl FunctionEligibility {
    /// Test only for `Proven`; conditional, rejected, and missing-proof rows never admit helpers.
    #[must_use]
    pub fn is_eligible(&self) -> bool {
        self.status == EligibilityStatus::Proven
    }
}

/// Module-local proof side table for named callables, independent of helper-admission settings.
/// The default is empty: it can mean no callables or that inference was skipped after errors.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelEligibilityReport {
    /// Rows keyed by source definition ID, with no hash-iteration ordering contract. Module entry
    /// code and anonymous closures have no separate rows; interface methods get missing-body rows.
    pub functions: FxHashMap<DefId, FunctionEligibility>,
}
impl KernelEligibilityReport {
    /// Borrow a row by module-local ID. `None` means no analysis row, never a positive proof.
    #[must_use]
    pub fn get(&self, function: DefId) -> Option<&FunctionEligibility> {
        self.functions.get(&function)
    }

    /// Fill missing named-callable rows with `Unproven` and `MissingAnalysis` after HIR rewrites.
    ///
    /// Existing rows are preserved, not revalidated or removed. Supply HIR from the same analysis
    /// with its original definition identities; a synthesized ID must not inherit a template's
    /// proof. This changes only the report and does not prove equivalence of rewritten bodies.
    pub fn cover_synthesized(&mut self, hir: &HirModule) {
        for id in callable_ids(hir) {
            self.functions
                .entry(id)
                .or_insert_with(|| FunctionEligibility {
                    status: EligibilityStatus::Unproven,
                    reasons: vec![EligibilityReason::MissingAnalysis],
                    dependencies: Vec::new(),
                });
        }
    }

    /// Return the first function, struct method, or interface method lacking a row, in HIR order.
    /// `None` proves inventory coverage only; statuses and body freshness are not checked.
    #[must_use]
    pub fn missing_function(&self, hir: &HirModule) -> Option<DefId> {
        callable_ids(hir)
            .into_iter()
            .find(|id| !self.functions.contains_key(id))
    }

    /// Collect all IDs whose rows are `Proven`, without filtering authored roles or visibility.
    /// An empty set means no retained positive rows; it is not evidence that inference ran.
    #[must_use]
    pub fn eligible_helpers(&self) -> FxHashSet<DefId> {
        self.functions
            .iter()
            .filter_map(|(id, row)| row.is_eligible().then_some(*id))
            .collect()
    }

    /// Helpers admitted in device bodies, including the separate explicit fixed-width proof.
    /// Keep the inference report unchanged: it also feeds the narrower ScalarF32V1 export.
    #[must_use]
    pub fn device_helpers(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        resolver: &Resolver,
    ) -> FxHashSet<DefId> {
        let mut helpers = self.eligible_helpers();
        helpers.extend(self.inline_helper_depths(hir, types, resolver).into_keys());
        helpers
    }

    /// Explicit ordinary helpers whose dependency chains fit the linked KIR inliner.
    #[must_use]
    pub fn inline_helper_depths(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        resolver: &Resolver,
    ) -> FxHashMap<DefId, usize> {
        device::inline_depths(hir, types, resolver, self)
    }
}

/// Infer eligibility for top-level functions, struct methods, and bodyless interface methods.
///
/// Supply successfully typechecked HIR and its matching resolver, arenas, interner, and resolved
/// tensor-edge policies. Missing expression types cannot establish a whitelist proof. Methods
/// are inventoried but remain outside the supported receiver ABI. No nested closure or entry
/// gets a separate row. Local hard violations are retained as structured reasons, not emitted
/// as semantic errors; unsupported constructs fail closed without changing any input.
///
/// A positive row proves only the bounded scalar/tensor subset and closed, nonrecursive local
/// dependencies. Temporary callable facts let the shared legality walk inspect candidates before
/// the independent graph establishes their transitive proof. Target requirements and MIR
/// representation checks remain separate.
///
/// # Panics
///
/// Invalid type/index handles or interner symbols can panic in arena accessors. Alias/reference
/// and shape chains traversed by the whitelist must terminate; this is not an arbitrary-HIR
/// validator.
#[must_use]
pub fn infer(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> KernelEligibilityReport {
    let mut facts = collect_facts(hir, interner);
    let mut callables = Vec::new();
    let mut methods = FxHashSet::default();
    let mut report = KernelEligibilityReport::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                callables.push((item.def_id, function.as_ref(), item.span));
            }
            HirItemKind::Struct(strukt) => {
                methods.extend(strukt.methods.iter().map(|method| method.def_id));
                callables.extend(
                    strukt
                        .methods
                        .iter()
                        .map(|method| (method.def_id, &method.func, method.span)),
                );
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    report.functions.insert(
                        method.def_id,
                        FunctionEligibility {
                            status: EligibilityStatus::Unproven,
                            reasons: vec![EligibilityReason::MissingBody],
                            dependencies: Vec::new(),
                        },
                    );
                }
            }
            _ => {}
        }
    }
    // Temporary callable facts admit all local candidates to the shared body
    // checks. The independent graph below establishes their transitive proof.
    let known: FxHashSet<_> = callables.iter().map(|(id, _, _)| *id).collect();
    for id in &known {
        facts.kernels.insert(*id, KernelFact { public: false });
    }
    let env = Env {
        facts: &facts,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        target: radix_target::Target::HirFaber,
    };
    let mut edges = FxHashMap::default();
    for (id, function, span) in callables {
        let mut sink = Sink::default();
        let shared_calls = check_policy_callback(&env, &mut sink, function, span);
        let tensor_mode = function
            .params
            .iter()
            .any(|param| tensor_type(types, param.ty));
        let mut scan = ScalarScan::for_function(types, &known, function, shared_calls);
        // The supported helper ABI has no receiver proof, even when a method never reads it.
        if methods.contains(&id) {
            scan.not_yet(span);
        }
        if function.body.is_none() {
            scan.reasons.push(EligibilityReason::MissingBody);
        }
        if !function.type_params.is_empty() {
            scan.reasons.push(EligibilityReason::Generic);
        }
        if !function
            .ret_ty
            .is_some_and(|ty| scalar(types, ty) || (tensor_mode && vacuum(types, ty)))
            || function.err_ty.is_some()
            || function.cli_args.is_some()
        {
            scan.not_yet(span);
        }
        for param in &function.params {
            let allowed = if tensor_mode {
                scalar_parameter(types, param.ty, param.mode)
                    || tensor_parameter(types, param.ty, param.mode)
            } else {
                scalar(types, param.ty) && matches!(param.mode, HirParamMode::Owned)
            };
            if !allowed || param.optional || param.default.is_some() {
                scan.not_yet(param.span);
            }
            if let Some(default) = &param.default {
                scan.visit_expr(default);
            }
        }
        if let Some(body) = &function.body {
            if tensor_mode && !tensor_body_shape(body) {
                scan.not_yet(span);
            }
            scan.visit_block(body);
        }
        // A separate unconditional traversal includes callee expressions and
        // every handler, trap, and default even when scalar checking declines.
        let mut graph = CallGraphScan {
            calls: Vec::new(),
            env: &env,
        };
        graph.visit_function(function);
        scan.calls.extend(graph.calls);
        for callee in &scan.calls {
            if !known.contains(callee) {
                scan.reasons
                    .push(EligibilityReason::UnresolvedDependency(*callee));
            }
        }
        scan.calls.sort_unstable_by_key(|id| id.0);
        scan.calls.dedup();
        let status = if sink.errors.is_empty() {
            if scan.reasons.is_empty() {
                EligibilityStatus::Proven
            } else if scan
                .reasons
                .iter()
                .all(|reason| matches!(reason, EligibilityReason::Generic))
            {
                EligibilityStatus::Conditional
            } else {
                EligibilityStatus::Unproven
            }
        } else {
            EligibilityStatus::Rejected
        };
        scan.reasons.extend(
            sink.errors
                .into_iter()
                .map(|error| EligibilityReason::Legality(error.into())),
        );
        edges.insert(id, scan.calls.clone());
        report.functions.insert(
            id,
            FunctionEligibility {
                status,
                reasons: scan.reasons,
                dependencies: scan.calls,
            },
        );
    }
    // Local whitelisting cannot establish termination. Reject every member of a recursive
    // component before propagating failure to callers outside that component.
    let components = radix_types::type_graph::strongly_connected_components(&known, &edges);
    let mut sizes = FxHashMap::<usize, usize>::default();
    for component in components.values() {
        *sizes.entry(*component).or_default() += 1;
    }
    for (id, component) in &components {
        let recursive =
            sizes[component] > 1 || edges.get(id).is_some_and(|callees| callees.contains(id));
        if recursive && let Some(row) = report.functions.get_mut(id) {
            if matches!(
                row.status,
                EligibilityStatus::Proven | EligibilityStatus::Conditional
            ) {
                row.status = EligibilityStatus::Unproven;
            }
            row.reasons.push(EligibilityReason::Recursion);
        }
    }
    // Reverse edges visit only callers affected by a failed proof.
    let mut reverse = FxHashMap::<DefId, Vec<DefId>>::default();
    for (caller, callees) in &edges {
        for callee in callees {
            reverse.entry(*callee).or_default().push(*caller);
        }
    }
    let mut failures: Vec<_> = reverse
        .keys()
        .copied()
        .filter(|id| {
            !report
                .functions
                .get(id)
                .is_some_and(FunctionEligibility::is_eligible)
        })
        .collect();
    failures.sort_unstable_by_key(|id| id.0);
    let mut queue: std::collections::VecDeque<_> = failures.into();
    while let Some(callee) = queue.pop_front() {
        let Some(callers) = reverse.get(&callee) else {
            continue;
        };
        for caller in callers {
            if let Some(row) = report.functions.get_mut(caller)
                && matches!(
                    row.status,
                    EligibilityStatus::Proven | EligibilityStatus::Conditional
                )
            {
                row.status = EligibilityStatus::Unproven;
                row.reasons.push(EligibilityReason::Dependency(callee));
                queue.push_back(*caller);
            }
        }
    }
    report
}

/// Select the local scalar-f32 proof domain for the portable `ScalarF32V1` interface contract.
///
/// A general positive row may also prove tensor code or an authored kernel. This projection
/// admits only ordinary, concrete, synchronous top-level scalar functions with owned required
/// f32 parameters and an f32 result. It rescans their bodies and removes candidates whose direct
/// dependencies are not also selected. An empty set is a valid result, not an analysis error.
///
/// `report` must come from `infer` for this HIR and type arena; a forged or stale positive row
/// is not authenticated here. No inputs are mutated and no diagnostics are emitted.
///
/// # Panics
///
/// Type handles visited by the signature/body scan must belong to `types`; invalid handles can
/// panic in arena accessors. Recursive alias/reference and index chains must terminate.
#[must_use]
pub fn scalar_f32_helpers(
    hir: &HirModule,
    types: &TypeTable,
    report: &KernelEligibilityReport,
) -> FxHashSet<DefId> {
    let functions: FxHashMap<_, _> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
            _ => None,
        })
        .collect();
    let known = functions.keys().copied().collect();
    let mut selected: FxHashSet<_> = functions
        .iter()
        .filter_map(|(id, function)| {
            let signature = !function.is_kernel
                && !function.is_async
                && !function.is_generator
                && !function.posture.is_async()
                && !function.posture.is_stream()
                && function.type_params.is_empty()
                && function.cli_args.is_none()
                && function.err_ty.is_none()
                && function.ret_ty.is_some_and(|ty| scalar(types, ty))
                && function.params.iter().all(|param| {
                    !param.optional
                        && param.default.is_none()
                        && scalar_parameter(types, param.ty, param.mode)
                });
            if !signature
                || !report
                    .get(*id)
                    .is_some_and(FunctionEligibility::is_eligible)
            {
                return None;
            }
            let body = function.body.as_ref()?;
            let mut scan = ScalarScan::for_function(types, &known, function, Vec::new());
            scan.visit_block(body);
            scan.reasons.is_empty().then_some(*id)
        })
        .collect();
    close_dependency_candidates(&mut selected, &known, |id| {
        report
            .get(id)
            .map(|row| row.dependencies.clone())
            .unwrap_or_default()
    });
    selected
}

/// Select the explicitly pure-static portion of the scalar-f32 proof domain.
///
/// This is a conservative building block, not the wider pure-static contract: it does not
/// admit bit, vector, or nominal signatures. Dependencies must also carry both marks.
#[must_use]
pub fn pure_static_scalar_f32_helpers(
    hir: &HirModule,
    types: &TypeTable,
    report: &KernelEligibilityReport,
) -> FxHashSet<DefId> {
    let mut selected = scalar_f32_helpers(hir, types, report);
    let known: FxHashSet<_> = hir
        .items
        .iter()
        .filter_map(|item| {
            if let HirItemKind::Function(function) = &item.kind {
                if !function.is_pure || !function.is_static {
                    selected.remove(&item.def_id);
                }
                Some(item.def_id)
            } else {
                None
            }
        })
        .collect();
    close_dependency_candidates(&mut selected, &known, |id| {
        report
            .get(id)
            .map(|row| row.dependencies.clone())
            .unwrap_or_default()
    });
    selected
}

pub use super::kernel_eligibility_pure_static::pure_static_helpers;

/// Work counters for testing closure complexity without timing-dependent assertions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
// WHY: the shared `checks` postfix names one family of counters; dropping it
// would make `candidate`, `dependency` and `propagation` read as nouns.
#[allow(clippy::struct_field_names)]
pub(super) struct DependencyClosureWork {
    /// Initial candidate visits, including candidates eventually removed.
    pub(super) candidate_checks: usize,
    /// Dependency entries returned for initial candidates, including duplicate edges.
    pub(super) dependency_checks: usize,
    /// Reverse-edge visits from rejected callees during propagation.
    pub(super) propagation_checks: usize,
}

/// Remove candidates with an edge outside the initial candidate set and propagate
/// rejection only over reverse edges. Each candidate and dependency edge is visited
/// a bounded number of times, independent of dependency-chain depth.
///
/// `known` bounds admissible callee identities; `dependencies` is called once per initial
/// candidate and must return its complete direct edges. Only `candidates` is changed; empty
/// input does no work. Cycles wholly within the set survive: this closes dependencies, not
/// recursion. Callback panics propagate, and the returned counters describe entries visited.
pub(super) fn close_dependency_candidates(
    candidates: &mut FxHashSet<DefId>,
    known: &FxHashSet<DefId>,
    mut dependencies: impl FnMut(DefId) -> Vec<DefId>,
) -> DependencyClosureWork {
    let initial = candidates.clone();
    let mut reverse = FxHashMap::<DefId, Vec<DefId>>::default();
    let mut rejected = FxHashSet::default();
    let mut queue = std::collections::VecDeque::new();
    let mut work = DependencyClosureWork::default();
    for caller in &initial {
        work.candidate_checks += 1;
        for callee in dependencies(*caller) {
            work.dependency_checks += 1;
            if !known.contains(&callee) || !initial.contains(&callee) {
                if rejected.insert(*caller) {
                    queue.push_back(*caller);
                }
            } else {
                reverse.entry(callee).or_default().push(*caller);
            }
        }
    }
    while let Some(callee) = queue.pop_front() {
        if let Some(callers) = reverse.get(&callee) {
            for caller in callers {
                work.propagation_checks += 1;
                if rejected.insert(*caller) {
                    queue.push_back(*caller);
                }
            }
        }
    }
    candidates.retain(|id| !rejected.contains(id));
    work
}

/// Inventory the same named callable kinds as `infer`, preserving item and method order.
/// Anonymous closures and entry code are deliberately absent from the definition-keyed report.
fn callable_ids(hir: &HirModule) -> Vec<DefId> {
    let mut ids = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(_) => ids.push(item.def_id),
            HirItemKind::Struct(strukt) => {
                ids.extend(strukt.methods.iter().map(|method| method.def_id));
            }
            HirItemKind::Interface(interface) => {
                ids.extend(interface.methods.iter().map(|method| method.def_id));
            }
            _ => {}
        }
    }
    ids
}

/// Unconditional structural edge collector, independent of the whitelist's early refusals.
/// Exact custom-policy callbacks and statically indexed struct methods are edges too; no body
/// is followed through a call, and unresolved dynamic calls cannot supply a target ID.
struct CallGraphScan<'a, 'b> {
    calls: Vec<DefId>,
    env: &'a Env<'b>,
}
impl HirVisitor for CallGraphScan<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(crate::ResolvedTensorEdgePolicy::Custom {
            remap, transform, ..
        }) = self.env.tensor_edge_policies.calls.get(&expr.id)
        {
            self.calls.push(*remap);
            self.calls.extend(transform.iter().copied());
        }
        if let HirExpressionKind::Call(callee, ..) = &expr.kind
            && let HirExpressionKind::Path(id) = &callee.kind
        {
            self.calls.push(*id);
        }
        if let HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
            && let Some(target) = receiver
                .ty
                .and_then(|ty| super::kernel_legality::struct_def_from_type(ty, self.env.types))
                .and_then(|id| self.env.facts.method_index.get(&(id, *method)).copied())
        {
            self.calls.push(target);
        }
        walk_expr(self, expr);
    }
}

/// Require the exact f32 cell; unlike tensor recognition, this does not peel aliases or refs.
fn scalar(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    )
}

/// Detect tensor participation to choose the body scanner, without yet proving element or shape.
fn tensor_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => tensor_type(types, *inner),
        Type::Tensor(_, _) => true,
        _ => false,
    }
}

/// Recognize only the direct unit-like result accepted for store-through tensor helpers.
pub(super) fn vacuum(types: &TypeTable, ty: TypeId) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::Void))
}

/// Require f32 elements and a positive literal shape through aliases and mutable/immutable refs.
/// Other reference postures and symbolic shapes are outside this representation proof.
fn fixed_tensor(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner)
        | Type::Ref(
            crate::SemanticMutability::Immutable | crate::SemanticMutability::Mutable,
            inner,
        ) => fixed_tensor(types, *inner),
        Type::Tensor(element, shape) if scalar(types, *element) => {
            positive_shape(types, *shape).is_some()
        }
        _ => false,
    }
}

/// Return the positive flattened extent of a literal or nonempty tuple shape.
/// `None` includes symbolic dimensions, zero/negative axes, and products exceeding `u32`;
/// checked multiplication keeps an overflowing extent from becoming a smaller admitted buffer.
fn positive_shape(types: &TypeTable, shape: crate::IndexId) -> Option<u32> {
    match types.get_index(shape) {
        crate::IndexExpr::Literal(value) => u32::try_from(*value).ok().filter(|value| *value > 0),
        crate::IndexExpr::Tuple(axes) if !axes.is_empty() => {
            axes.iter().try_fold(1_u32, |size, axis| {
                size.checked_mul(positive_shape(types, *axis)?)
            })
        }
        _ => None,
    }
}

/// Scalar helpers pass f32 values by ownership, never by a receiver or borrowing ABI.
fn scalar_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    scalar(types, ty) && matches!(mode, HirParamMode::Owned)
}

/// Admit fixed tensor carriers only with owned, read, or write parameter modes.
fn tensor_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    fixed_tensor(types, ty)
        && matches!(
            mode,
            HirParamMode::Owned | HirParamMode::Ref | HirParamMode::Mut
        )
}

/// Test the bounded tensor signature shape, not body legality or dependency closure.
///
/// At least one parameter must be a tensor with f32 elements and a positive literal shape whose
/// product fits `u32`. All parameters must be required and default-free, using the supported
/// scalar or tensor modes. The result is exactly f32 or `vacuum`, with no type parameters or
/// error channel. Role, async posture, body presence, and body behavior are not checked.
/// MIR lowering combines this predicate with the same definition's eligibility row.
///
/// # Panics
///
/// Type/index handles must belong to `types`; invalid handles can panic in arena accessors.
/// Alias/reference and shape chains must terminate.
#[must_use]
pub fn fixed_tensor_signature(function: &HirFunction, types: &TypeTable) -> bool {
    function.type_params.is_empty()
        && function.err_ty.is_none()
        && function
            .params
            .iter()
            .any(|param| tensor_type(types, param.ty))
        && function.params.iter().all(|param| {
            !param.optional
                && param.default.is_none()
                && (scalar_parameter(types, param.ty, param.mode)
                    || tensor_parameter(types, param.ty, param.mode))
        })
        && function
            .ret_ty
            .is_some_and(|ty| scalar(types, ty) || vacuum(types, ty))
}

/// Enforce the top-level single-lane-loop shape expected by tensor variant lowering.
/// After that loop only an empty return or `tacet` may remain, and there must be no tail value:
/// lane lowering has no whole-grid postlude. Nested forms are left to the expression scanner.
fn tensor_body_shape(body: &radix_hir::HirBlock) -> bool {
    let mut lane_seen = false;
    for statement in &body.statements {
        let lane = matches!(&statement.kind, HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::For { filum: Some(_), .. }));
        if lane {
            if lane_seen {
                return false;
            }
            lane_seen = true;
        } else if lane_seen
            && !matches!(
                statement.kind,
                HirStatementKind::Return(None) | HirStatementKind::Pass
            )
        {
            return false;
        }
    }
    !lane_seen || body.expr.is_none()
}

/// Fail-closed expression whitelist, with a tensor mode selected by parameter types.
/// Typed parameter/local IDs distinguish values from external state. This is not a lexical-scope
/// reconstruction: resolved definition IDs already distinguish shadowed bindings. The tensor
/// scanner handles index syntax separately because lane coordinates are integers, not f32 values.
struct ScalarScan<'a> {
    tensor_mode: bool,
    // Parameter roots may be indexed for stores but not rebound as whole tensor values.
    tensor_params: FxHashSet<DefId>,
    // Active lane-coordinate bindings, restored when leaving a lane body.
    indexes: FxHashSet<DefId>,
    // A nested lane loop has no supported helper representation.
    lane_depth: usize,
    types: &'a TypeTable,
    known: &'a FxHashSet<DefId>,
    locals: FxHashSet<DefId>,
    reasons: Vec<EligibilityReason>,
    calls: Vec<DefId>,
}
impl<'a> ScalarScan<'a> {
    /// Seed parameters and shared-check edges; local bindings enter only after their initializer.
    fn for_function(
        types: &'a TypeTable,
        known: &'a FxHashSet<DefId>,
        function: &HirFunction,
        calls: Vec<DefId>,
    ) -> Self {
        Self {
            tensor_mode: function
                .params
                .iter()
                .any(|param| tensor_type(types, param.ty)),
            tensor_params: function
                .params
                .iter()
                .filter(|param| tensor_type(types, param.ty))
                .map(|param| param.def_id)
                .collect(),
            indexes: FxHashSet::default(),
            lane_depth: 0,
            types,
            known,
            locals: function.params.iter().map(|param| param.def_id).collect(),
            reasons: Vec::new(),
            calls,
        }
    }
}

impl ScalarScan<'_> {
    /// Admit scalar arithmetic, fixed-tensor indexing/stores, direct calls, and one lane level.
    /// Refused variants need not recurse here: `CallGraphScan` still inventories all their edges.
    fn visit_tensor_expr(&mut self, expr: &HirExpression) {
        let value_type = expr.ty.is_some_and(|ty| {
            scalar(self.types, ty) || fixed_tensor(self.types, ty) || vacuum(self.types, ty)
        });
        if !value_type {
            self.not_yet(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Path(id) if self.locals.contains(id) => {}
            HirExpressionKind::Literal(_) if expr.ty.is_some_and(|ty| scalar(self.types, ty)) => {}
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
                lhs,
                rhs,
            ) => {
                if !expr.ty.is_some_and(|ty| scalar(self.types, ty)) {
                    self.not_yet(expr.span);
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            HirExpressionKind::Unary(HirUnOp::Neg, value) => self.visit_expr(value),
            HirExpressionKind::Index(receiver, index) => {
                if !receiver.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.not_yet(receiver.span);
                }
                self.visit_expr(receiver);
                self.visit_tensor_index(index);
            }
            HirExpressionKind::Assign(target, value) => {
                if !matches!(target.kind, HirExpressionKind::Index(..)) {
                    self.not_yet(target.span);
                }
                if matches!(target.kind, HirExpressionKind::Path(id) if self.tensor_params.contains(&id))
                {
                    self.not_yet(target.span);
                }
                self.visit_expr(target);
                self.visit_expr(value);
            }
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates,
                filum: Some(_),
                binding,
                iter,
                body,
                mutable: false,
                ..
            } => {
                if self.lane_depth != 0 || !iter.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.not_yet(expr.span);
                }
                self.visit_expr(iter);
                let before = self.indexes.clone();
                self.indexes.extend(coordinates.iter().map(|(id, _)| *id));
                self.locals.insert(*binding);
                self.lane_depth += 1;
                self.visit_block(body);
                self.lane_depth -= 1;
                self.indexes = before;
            }
            HirExpressionKind::Block(body) => self.visit_block(body),
            HirExpressionKind::Call(callee, bindings, args, conversion) => {
                match callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(&id) => self.calls.push(id),
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.not_yet(expr.span);
                }
                for arg in args {
                    let marker_ok = arg.marker.is_none()
                        || (arg.expr.ty.is_some_and(|ty| fixed_tensor(self.types, ty))
                            && matches!(arg.marker, Some(HirArgMarker::Ref | HirArgMarker::Mut)));
                    if arg.spread || !marker_ok {
                        self.not_yet(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
            }
            _ => self.not_yet(expr.span),
        }
    }

    /// Accept only lane coordinates, integer literals, and arrays of those index forms.
    /// This is a representation whitelist, not a bounds proof; no arbitrary integer computation
    /// or spread is admitted as an index, and the index node is not checked as an f32 value.
    fn visit_tensor_index(&mut self, index: &HirExpression) {
        match &index.kind {
            HirExpressionKind::Path(id) if self.indexes.contains(id) => {}
            HirExpressionKind::Literal(HirLiteral::Int(_)) => {}
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    if let HirArrayElement::Expr(value) = element {
                        self.visit_tensor_index(value);
                    } else {
                        self.not_yet(index.span);
                    }
                }
            }
            _ => self.not_yet(index.span),
        }
    }

    /// A valid form outside the kernel subset this analysis admits yet: a proof gap, not a
    /// language diagnostic.
    fn not_yet(&mut self, span: Span) {
        self.reasons
            .push(EligibilityReason::OutsideSupportedSubset(span));
    }
}
impl HirVisitor for ScalarScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.tensor_mode && matches!(stmt.kind, HirStatementKind::Return(None)) {
            return;
        }
        if !matches!(
            stmt.kind,
            HirStatementKind::Local(_)
                | HirStatementKind::Expr(_)
                | HirStatementKind::Return(Some(_))
        ) {
            self.not_yet(stmt.span);
        }
        walk_stmt(self, stmt);
    }
    fn visit_local(&mut self, local: &HirLocal) {
        if !local.ty.is_some_and(|ty| scalar(self.types, ty)) || local.is_await {
            self.not_yet(Span::default());
        }
        walk_local(self, local);
        self.locals.insert(local.def_id);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.tensor_mode {
            self.visit_tensor_expr(expr);
            return;
        }
        if !expr.ty.is_some_and(|ty| scalar(self.types, ty)) {
            self.not_yet(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
                if !matches!(
                    &expr.kind,
                    HirExpressionKind::Path(id) if !self.locals.contains(id)
                ) => {}
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
                _,
                _,
            )
            | HirExpressionKind::Unary(HirUnOp::Neg, _)
            | HirExpressionKind::Block(_) => {}
            HirExpressionKind::Call(callee, bindings, args, conversion) => {
                match &callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(id) => self.calls.push(*id),
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.not_yet(expr.span);
                }
                // A callee path has function type, not a runtime scalar value.
                for arg in args {
                    if arg.spread || arg.marker.is_some() {
                        self.not_yet(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            _ => self.not_yet(expr.span),
        }
        walk_expr(self, expr);
    }
}
