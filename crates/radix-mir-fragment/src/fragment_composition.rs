//! Bounded composition of concrete device calls into device-side MIR callers.
//!
//! This pass runs after specialization and shape finalization. The caller supplies functions,
//! monomorphization records, source-definition roles, explicit device-function metadata, and the
//! source definitions that must remain launchable. All IDs must belong to the same program;
//! cloned types and symbols keep their existing arenas. Metadata identifies synthetic closures
//! and inferred kernel variants that source roles alone cannot distinguish. Signature, context,
//! and effect checking belongs to `fragment_instantiation`, not to this rewriting pass.
//!
//! Resolvable device-call cycles are rejected before mutation. Expansion then binds arguments,
//! renames function-local IDs, and connects normal and error exits to the caller. Host callers
//! are not expanded: their calls remain launch boundaries. Successful composition leaves no
//! recognized device-to-device `Call` or `TryCall`; it prunes previously inlined, unreferenced
//! compute helpers, but retains launch definitions, inferred entries, and fragment bodies needed
//! by package linking. Only top-level statement calls and failable terminators participate in
//! discovery; this is not general indirect-call elimination or a reachability analysis.
//!
//! Budget, unresolved-call, lane-binding, and splice failures return structured diagnostics with
//! source spans. Budget exhaustion never falls back to an unexpanded call. Failure after cycle
//! checking can leave partial mutations, so callers must reject that program rather than emit it.
//! The pass changes only the function vector: it does not update the borrowed metadata tables,
//! validate the resulting MIR, perform I/O, or run tools. `lower::apply_device_form_lowering` and
//! `lower::package_instantiate` coordinate this pass; MIR validation follows in their callers.

use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticArg;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBlock, MirBlockId, MirCallee,
    MirConversion, MirDeviceRole, MirFilumReduceOp, MirFunction, MirFunctionId, MirFunctionOrigin,
    MirIntrinsic, MirKeyValueOperand, MirLocal, MirLocalId, MirMonomorphization, MirNamedOperand,
    MirOperand, MirOptionChainLink, MirOptionOp, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_semantic_core::arg_value;
use radix_types::TypeTable;
use std::cell::Cell;
use std::rc::Rc;

/// Diagnostic issue for a cycle in the resolved device-to-device call graph.
pub const ISSUE_CYCLE: &str = "nucleum_fragment_cycle";
/// Diagnostic issue for budget exhaustion, unresolved expansion, or a surviving device call.
///
/// The diagnostic's `reason` and named arguments distinguish these failures. Lane-binding
/// conflicts use the separate `nucleum_lane_fragment_clash` issue.
pub const ISSUE_EXPANSION: &str = "nucleum_fragment_expansion";

/// Inclusive upper bounds for one function's expansion, not for the whole program.
///
/// A fresh account is used for each expanded kernel, synthetic kernel, or remaining fragment
/// body. Despite the field names, an account is not restricted to public launch entries.
/// Zero is a real limit, not an unlimited sentinel; a call exceeding any limit is rejected.
/// Charges describe bodies as seen when cloned: a helper already expanded by an earlier root
/// contributes its current body size, not a replay of that earlier root's accounting history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpansionBudget {
    /// Maximum nested call depth; the caller's original statements start at depth zero.
    /// The first inline has depth one. Sibling calls do not increase one another's depth.
    pub max_depth: u32,
    /// Maximum charged nodes across all inlines in one expansion account.
    ///
    /// Each inline charges callee locals, temporaries, blocks, statements, terminators, and
    /// parameters. This is an accounting estimate, not the final output size: it includes lane
    /// parameters and excludes some synthesized control-flow and writeback nodes.
    pub max_cloned_nodes_per_entry: u32,
    /// Maximum charged nodes for an original call site and all calls introduced by its splice.
    /// Sibling original sites have separate allowances within the same expansion account.
    pub max_cloned_nodes_per_root_callsite: u32,
    /// Maximum inline operations per account, including repeated uses of the same callee.
    /// This does not count distinct monomorphization keys.
    pub max_concrete_instances: u32,
    /// Maximum inlines for one `(callee ID, block ID, statement index)` key in an account.
    /// A terminator uses `u32::MAX` instead of a statement index; keys are not source identities.
    pub max_inlines_per_callsite: u32,
}

impl ExpansionBudget {
    /// Default limits: depth 16, 65,536 nodes per account, 32,768 nodes per root call site,
    /// 1,024 inline operations per account, and one inline per recorded site key.
    pub const DOCUMENTED_DEFAULTS: Self = Self {
        max_depth: 16,
        max_cloned_nodes_per_entry: 65_536,
        max_cloned_nodes_per_root_callsite: 32_768,
        max_concrete_instances: 1_024,
        max_inlines_per_callsite: 1,
    };
}

// The budget override stays compiled in every configuration: the companion
// tests that drive it live in `radix-module` and run against this crate as a
// normal dependency, where a `#[cfg(test)]` copy would not exist.
thread_local! {
    static BUDGET_OVERRIDE: Cell<Option<ExpansionBudget>> = const { Cell::new(None) };
}

/// Run `f` with the composition budgets overridden to `budget`.
///
/// This affects [`active_budget`], not a composition call's explicit `budget` argument.
/// Nested overrides restore the previous value, including during panic unwinding; other
/// threads are unaffected. The closure's return value is forwarded unchanged.
///
/// # Panics
/// A panic from `f` propagates after the override is restored during unwinding.
pub fn with_budget_override<R>(budget: ExpansionBudget, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<ExpansionBudget>);
    impl Drop for Reset {
        fn drop(&mut self) {
            BUDGET_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let previous = BUDGET_OVERRIDE.with(|slot| slot.replace(Some(budget)));
    let _reset = Reset(previous);
    f()
}

/// Return the current thread's override, or [`ExpansionBudget::DOCUMENTED_DEFAULTS`] if absent.
///
/// This only reads thread-local state; explicit-budget composition APIs do not call it themselves.
#[must_use]
pub fn active_budget() -> ExpansionBudget {
    if let Some(budget) = BUDGET_OVERRIDE.with(Cell::get) {
        return budget;
    }
    ExpansionBudget::DOCUMENTED_DEFAULTS
}

/// A structured reason to reject the partially composed program.
///
/// Consumers should use the issue and named arguments for diagnostic identity, not match the
/// prose returned by [`Self::message`]. Constructing this value does not render a diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentCompositionError {
    /// Diagnostic catalog issue: a cycle, expansion failure, or lane-binding conflict.
    pub issue: &'static str,
    /// Failure discriminator, such as `depth`, `unresolved`, or `survived`.
    /// Lane conflicts currently carry descriptive text instead of a short discriminator.
    pub reason: &'static str,
    /// Primary source span: normally the call site, or a function span for cycle diagnostics.
    pub span: Span,
    /// Callee or lane-definition span when available; `None` means no secondary site was attached.
    pub definition_span: Option<Span>,
    /// Named rendering facts, such as `kind`, `observed`, `limit`, and the labeled call `chain`.
    /// Not every issue supplies every argument; an empty vector is permitted.
    pub args: Vec<DiagnosticArg>,
}

impl FragmentCompositionError {
    /// Render developer-facing English prose without emitting it.
    ///
    /// Unknown issues or missing cycle arguments fall back to `issue: reason`. Source locations
    /// and catalog help text are left to the caller's diagnostic renderer.
    #[must_use]
    pub fn message(&self) -> String {
        let rendered = match self.issue {
            ISSUE_CYCLE => nucleum_fragment_cycle_message(&self.args),
            ISSUE_EXPANSION => Some(nucleum_fragment_expansion_message(self.reason, &self.args)),
            _ => None,
        };
        rendered.unwrap_or_else(|| format!("{}: {}", self.issue, self.reason))
    }
}

/// Message prose for this module's issues lives here; the semantic catalog
/// carries only the code and help text for them.
fn nucleum_fragment_cycle_message(args: &[DiagnosticArg]) -> Option<String> {
    let cycle = arg_value(args, "cycle").or_else(|| arg_value(args, "chain"))?;
    Some(format!("nucleum fragment call cycle: {cycle}"))
}

/// Render known refusal kinds specially, then use whatever budget details are present.
fn nucleum_fragment_expansion_message(reason: &str, args: &[DiagnosticArg]) -> String {
    let kind = arg_value(args, "kind").or(Some(reason));
    let observed = arg_value(args, "observed");
    let limit = arg_value(args, "limit");
    let chain = arg_value(args, "chain");
    match (kind, observed, limit, chain) {
        (Some("survived"), _, _, _) => "nucleum fragment call survived composition".to_owned(),
        (Some("unresolved"), _, _, _) => {
            "nucleum fragment call could not be resolved for composition".to_owned()
        }
        (Some("failable"), _, _, _) => {
            "nucleum fragment call cannot use a failable terminator".to_owned()
        }
        (Some(kind), Some(observed), Some(limit), Some(chain)) => {
            format!(
                "nucleum fragment expansion exceeds {kind} limit {limit} (observed {observed}) along {chain}"
            )
        }
        (Some(kind), Some(observed), Some(limit), _) => {
            format!("nucleum fragment expansion exceeds {kind} limit {limit} (observed {observed})")
        }
        _ => "nucleum fragment expansion exceeds the documented budget".to_owned(),
    }
}

/// Compose recognized device calls in place, preserving public launch definitions.
///
/// Supply concrete, shape-finalized MIR whose calls have passed context, signature, and effect
/// checking. Function IDs must be unique; local, temporary, block, and value IDs must be coherent
/// within each function and leave room for fresh `u32` IDs. `monomorphizations`, `roles`, and
/// `metadata` must describe this same program. Each callee's first block is its entry; argument
/// counts and parameter types must already agree, and each function must have at most one lane
/// parameter.
///
/// A kernel role includes private compute helpers, not just launch entries. Synthetic closures
/// and inferred kernel variants are recognized by explicit origin metadata, never by an absent
/// source definition or a compute shader stage alone.
///
/// `launch_entries` contains source `DefId`s that must not be pruned. Previously inlined compute
/// helpers and synthetic kernels are removed only if the ordinary-call reference scan finds no
/// remaining reference. Inferred kernel entries are retained independently of `launch_entries`.
/// Fragment bodies stay available for the package body sidecar. If generic templates outside
/// `functions` still refer to helpers, use [`compose_keeping_template_callees`]. `interner` must
/// own the functions' name symbols; `None` falls back to numeric definition/function IDs.
///
/// This mutates bodies and may remove functions, but does not remap types or symbols, update
/// the borrowed side tables, or validate the result. Callers must account for pruned functions
/// and promoted lane parameters before reusing signature/identity indexes. Non-lane arguments
/// bind once; bare-local `MutRef` arguments alias the caller slot, while other `MutRef` places
/// use a mutable copy written back on normal return only. Lane parameters share the caller's
/// iteration binding and consume no argument. Pass `budget` explicitly; to honor the thread-local
/// override, obtain it with [`active_budget`].
///
/// # Errors
/// Returns an empty vector on success, or cycle, expansion, or lane-binding diagnostics on
/// rejection. A projected call destination is refused because this pass cannot recover its
/// result type; an empty callee body or incompatible lane binding is also refused. Cycles are
/// checked before rewriting; later errors do not roll back earlier splices, added storage, or
/// lane promotion. A nonempty result must prevent emission of the mutated program.
/// Success proves absence of the device call sites recognized by this module, not general MIR
/// validity or backend support. Unclassified or indirect callees require other checks.
///
/// # Panics
/// Some node-count arithmetic and fresh-ID increments are unchecked. Overflow can panic in
/// builds with overflow checks; inputs and requested expansion must fit the `u32` ID/count space.
pub fn compose_with_metadata(
    functions: &mut Vec<MirFunction>,
    monomorphizations: &[MirMonomorphization],
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
    budget: ExpansionBudget,
    interner: Option<&Interner>,
    launch_entries: &FxHashSet<DefId>,
) -> Vec<FragmentCompositionError> {
    compose_keeping_template_callees(
        functions,
        monomorphizations,
        roles,
        metadata,
        budget,
        interner,
        launch_entries,
        &[],
        None,
    )
}

/// [`compose_with_metadata`] with the semantic arena of `functions`, so read-only arguments
/// that are caller locals of the parameter's type alias in place instead of being copied.
#[allow(clippy::too_many_arguments)]
pub fn compose_with_metadata_and_types(
    functions: &mut Vec<MirFunction>,
    monomorphizations: &[MirMonomorphization],
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
    budget: ExpansionBudget,
    interner: Option<&Interner>,
    launch_entries: &FxHashSet<DefId>,
    types: &TypeTable,
) -> Vec<FragmentCompositionError> {
    compose_keeping_template_callees(
        functions,
        monomorphizations,
        roles,
        metadata,
        budget,
        interner,
        launch_entries,
        &[],
        Some(types),
    )
}

/// Compose as in [`compose_with_metadata`], retaining helpers referenced by generic templates.
///
/// `templates` are bodies excluded from the executable `functions` vector and instantiated
/// later by package linking. Their `Call` and `TryCall` targets are treated as live references
/// during pruning, using function IDs or source `DefId`s in the same namespace as `functions`.
/// The templates themselves are neither rewritten nor checked for cycles here. An empty slice
/// is equivalent to [`compose_with_metadata`]. All other input and mutation contracts are shared.
///
/// # Errors
/// Returns the same diagnostics as [`compose_with_metadata`], with the same lack of rollback.
///
/// # Panics
/// The same `u32` arithmetic limits as [`compose_with_metadata`] apply.
pub fn compose_keeping_template_callees(
    functions: &mut Vec<MirFunction>,
    monomorphizations: &[MirMonomorphization],
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
    budget: ExpansionBudget,
    interner: Option<&Interner>,
    launch_entries: &FxHashSet<DefId>,
    templates: &[MirFunction],
    types: Option<&TypeTable>,
) -> Vec<FragmentCompositionError> {
    let template_callees = {
        templates
            .iter()
            .flat_map(Resolver::all_callees)
            .map(|site| site.callee)
            .collect::<Vec<_>>()
    };
    let mut pass = CompositionPass {
        functions,
        monomorphizations,
        roles,
        metadata,
        budget,
        interner,
        launch_entries,
        types,
        template_callees,
        inlined: FxHashSet::default(),
        errors: Vec::new(),
    };
    pass.run();
    pass.errors
}

/// Find remaining recognized device-to-device `Call` and `TryCall` sites without mutation.
///
/// The companion identity/role tables must describe `functions`, as for [`compose_with_metadata`].
/// Results contain the caller's function ID and call-site span, in function/block/statement order
/// with each block's terminator last. Multiple sites can have the same caller ID and span.
///
/// Host callers are excluded because their device calls form launch boundaries. Unresolved
/// definitions count only when a same-source function establishes device identity; indirect
/// callees and unknown sources do not count. Empty means no recognized survivor, not full MIR
/// validity or proof that all callees were resolved.
#[must_use]
pub fn surviving_fragment_calls_with_metadata(
    functions: &[MirFunction],
    monomorphizations: &[MirMonomorphization],
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Vec<(MirFunctionId, Span)> {
    let resolver = Resolver {
        functions,
        monomorphizations,
        roles,
        metadata,
    };
    let mut survivors = Vec::new();
    for function in functions {
        if !matches!(
            role_of(function, roles, metadata),
            RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel
        ) {
            continue;
        }
        for site in resolver.device_sites(function) {
            survivors.push((function.id, site.span));
        }
    }
    survivors
}

/// Convert each site found by [`surviving_fragment_calls_with_metadata`] into a refusal.
///
/// Shares that scan's table requirements and recognition limits. Every result has
/// [`ISSUE_EXPANSION`], reason `survived`, the call-site span, and no definition span. An empty
/// vector passes this gate; the function neither mutates nor validates the program.
#[must_use]
pub fn reject_surviving_fragment_calls_with_metadata(
    functions: &[MirFunction],
    monomorphizations: &[MirMonomorphization],
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Vec<FragmentCompositionError> {
    surviving_fragment_calls_with_metadata(functions, monomorphizations, roles, metadata)
        .into_iter()
        .map(|(_, span)| {
            error(
                ISSUE_EXPANSION,
                "survived",
                span,
                vec![
                    DiagnosticArg::new("kind", "survived"),
                    DiagnosticArg::new("observed", "1"),
                    DiagnosticArg::new("limit", "0"),
                ],
            )
        })
        .collect()
}

/// One invocation's mutable program and borrowed identity tables.
///
/// `inlined` spans all expansion roots so pruning runs only after the final survivor check.
/// Each root's budget accounting is separate and lives in `expand_function`.
struct CompositionPass<'a> {
    functions: &'a mut Vec<MirFunction>,
    monomorphizations: &'a [MirMonomorphization],
    roles: &'a FxHashMap<DefId, MirDeviceRole>,
    metadata: &'a MirDeviceFunctionMetadataMap,
    budget: ExpansionBudget,
    interner: Option<&'a Interner>,
    launch_entries: &'a FxHashSet<DefId>,
    /// The semantic arena of the composed functions, when the caller supplies it. With it, a
    /// read-only argument that is a caller local of the same type aliases in place; without it
    /// every read-only argument keeps its typed bind.
    types: Option<&'a TypeTable>,
    /// Callees named by this unit's generic templates (never pruned).
    template_callees: Vec<MirCallee>,
    /// Functions inlined at least once during this pass (prune candidates).
    inlined: FxHashSet<MirFunctionId>,
    errors: Vec<FragmentCompositionError>,
}

impl CompositionPass<'_> {
    /// Reject recursion first, expand kernels before remaining device helpers, then gate and prune.
    /// Earlier roots may already have changed when a later root fails; this is not transactional.
    fn run(&mut self) {
        if !self.reject_cycles() {
            return;
        }
        let entry_ids = self
            .functions
            .iter()
            .filter(|function| self.is_entry(function))
            .map(|function| function.id)
            .collect::<Vec<_>>();
        for id in entry_ids {
            self.expand_function(id);
            if !self.errors.is_empty() {
                return;
            }
        }
        // Only device callers expand: a host caller's call to a device entry
        // is the launch boundary, not a composition input.
        let leftover = self
            .functions
            .iter()
            .filter(|function| {
                self.is_device_callee(function) && self.resolver().has_device_call(function)
            })
            .map(|function| function.id)
            .collect::<Vec<_>>();
        for id in leftover {
            self.expand_function(id);
            if !self.errors.is_empty() {
                return;
            }
        }
        self.errors
            .extend(reject_surviving_fragment_calls_with_metadata(
                self.functions,
                self.monomorphizations,
                self.roles,
                self.metadata,
            ));
        if self.errors.is_empty() {
            self.prune_composed_helpers();
        }
    }

    /// Remove only previously inlined kernel/synthetic helpers with no recorded reference.
    /// Launch definitions, inferred entries, fragment bodies needed by package linking, and
    /// functions never inlined all stay. References are collected once from Call/TryCall targets
    /// in both executable functions and retained templates, by function ID or source definition.
    /// This is conservative rather than transitive dead-code elimination; closure/value
    /// references are not part of the scan.
    fn prune_composed_helpers(&mut self) {
        if self.inlined.is_empty() {
            return;
        }
        let mut referenced_ids = FxHashSet::default();
        let mut referenced_sources = FxHashSet::default();
        for callee in &self.template_callees {
            match callee {
                MirCallee::Function(id) => {
                    referenced_ids.insert(*id);
                }
                MirCallee::Definition { source, .. } => {
                    referenced_sources.insert(*source);
                }
                MirCallee::Closure(_) | MirCallee::Value(_) => {}
            }
        }
        for function in self.functions.iter() {
            for site in Resolver::all_callees(function) {
                match site.callee {
                    MirCallee::Function(id) => {
                        referenced_ids.insert(id);
                    }
                    MirCallee::Definition { source, .. } => {
                        referenced_sources.insert(source);
                    }
                    MirCallee::Closure(_) | MirCallee::Value(_) => {}
                }
            }
        }
        self.functions.retain(|function| {
            if !self.inlined.contains(&function.id) {
                return true;
            }
            // Only device helpers prune: fragment bodies are the package body
            // sidecar's input and stay in the lowered program; synthetic
            // kernel closures prune like the private compute helpers they are.
            if !matches!(
                role_of(function, self.roles, self.metadata),
                RoleKind::Entry | RoleKind::SyntheticKernel
            ) {
                return true;
            }
            let referenced = referenced_ids.contains(&function.id)
                || function
                    .source
                    .is_some_and(|source| referenced_sources.contains(&source));
            let launchable = function
                .source
                .is_some_and(|source| self.launch_entries.contains(&source));
            let inferred_entry = self
                .metadata
                .get(&function.id)
                .is_some_and(|row| row.origin == MirFunctionOrigin::InferredKernelEntry);
            referenced || launchable || inferred_entry
        });
    }

    /// Return whether the resolvable device graph is acyclic without changing any function.
    /// Roots include private and otherwise unreferenced device functions, not just launch entries.
    fn reject_cycles(&mut self) -> bool {
        let graph = self.fragment_graph();
        let mut visiting = FxHashSet::default();
        let mut visited = FxHashSet::default();
        let mut stack = Vec::new();
        let mut seen_cycles = FxHashSet::default();
        let nodes = graph.keys().copied().collect::<Vec<_>>();
        for start in nodes {
            self.dfs_cycles(
                start,
                &graph,
                &mut visiting,
                &mut visited,
                &mut stack,
                &mut seen_cycles,
            );
        }
        self.errors.is_empty()
    }

    /// Build deduplicated edges only between resolved device functions.
    /// Unresolved device calls remain expansion errors rather than graph edges.
    fn fragment_graph(&self) -> FxHashMap<MirFunctionId, Vec<MirFunctionId>> {
        let resolver = self.resolver();
        let mut graph = FxHashMap::default();
        for function in self.functions.iter() {
            if !self.is_device_callee(function) {
                continue;
            }
            let mut edges = Vec::new();
            for site in resolver.device_sites(function) {
                if let Some(callee) = resolver.resolve_function(&site.callee)
                    && self.is_device_callee(callee)
                    && !edges.contains(&callee.id)
                {
                    edges.push(callee.id);
                }
            }
            graph.insert(function.id, edges);
        }
        graph
    }

    /// Detect back edges with an active-path set, deduplicating closed cycles by rotation.
    /// Once an error exists, finish the active traversal but do not start a disconnected root.
    fn dfs_cycles(
        &mut self,
        node: MirFunctionId,
        graph: &FxHashMap<MirFunctionId, Vec<MirFunctionId>>,
        visiting: &mut FxHashSet<MirFunctionId>,
        visited: &mut FxHashSet<MirFunctionId>,
        stack: &mut Vec<MirFunctionId>,
        seen: &mut FxHashSet<Vec<MirFunctionId>>,
    ) {
        if visited.contains(&node) || (!self.errors.is_empty() && visiting.is_empty()) {
            return;
        }
        if !visiting.insert(node) {
            if let Some(start) = stack.iter().position(|id| *id == node) {
                let mut cycle = stack[start..].to_vec();
                cycle.push(node);
                let key = normalize_cycle(&cycle);
                if seen.insert(key) {
                    let span = self
                        .function(node)
                        .map(|function| function.span)
                        .unwrap_or_default();
                    let chain = self.chain_labels(&cycle);
                    self.errors.push(error(
                        ISSUE_CYCLE,
                        "cycle",
                        span,
                        vec![
                            DiagnosticArg::new("cycle", &chain),
                            DiagnosticArg::new("chain", &chain),
                        ],
                    ));
                }
            }
            return;
        }
        stack.push(node);
        if let Some(edges) = graph.get(&node) {
            for next in edges {
                self.dfs_cycles(*next, graph, visiting, visited, stack, seen);
            }
        }
        stack.pop();
        visiting.remove(&node);
        visited.insert(node);
    }

    /// Rescan the rewritten caller after each splice so newly exposed device calls also expand.
    /// The account charges every splice, even repeated calls to the same concrete function.
    fn expand_function(&mut self, caller_id: MirFunctionId) {
        let mut account = Account::new();
        // Nesting is tracked per statement, not per block: sibling calls in
        // one block share their enclosing depth, and only the statements a
        // splice introduces sit one level deeper than the call they replace.
        let root = Rc::new(vec![caller_id]);
        let mut nesting: FxHashMap<MirBlockId, BlockNesting> = FxHashMap::default();
        if let Some(function) = self.function(caller_id) {
            for block in &function.blocks {
                nesting.insert(block.id, BlockNesting::root(block.statements.len(), &root));
            }
        }
        // Never retain a body reference across a splice: expansion mutates both the caller
        // and the function set that resolution searches. Re-resolve against the current MIR.
        let mut steps = 0;
        loop {
            // This guard bounds rescans even if a successful splice failed to remove its site;
            // Account::instances separately limits completed inline operations.
            steps += 1;
            if steps > self.budget.max_concrete_instances.saturating_add(2) {
                let span = self
                    .function(caller_id)
                    .map(|function| function.span)
                    .unwrap_or_default();
                self.push_expansion(
                    "instances",
                    span,
                    steps,
                    self.budget.max_concrete_instances,
                    &[caller_id],
                );
                return;
            }
            let site = {
                let resolver = self.resolver();
                self.function(caller_id)
                    .and_then(|function| resolver.device_sites(function).into_iter().next())
            };
            let Some(site) = site else {
                return;
            };
            let Some(callee) = self.resolver().resolve_function(&site.callee).cloned() else {
                self.push_expansion("unresolved", site.span, 1, 0, &[caller_id]);
                return;
            };
            if !self.is_device_callee(&callee) {
                return;
            }
            // Lane parameters are not call arguments. Resolve their shared iteration binding
            // before copying the body; an explicit lane may promote a caller that has no lane.
            // Promotion precedes budget checks and is another reason errors cannot roll back.
            if let Some(fragment_lane) = lane_param(&callee) {
                let caller_had_lane = self.function(caller_id).and_then(lane_param).is_some();
                let promoted = !caller_had_lane && fragment_lane.mode == MirParamMode::Lane;
                if promoted {
                    self.add_propagated_lane_param(caller_id, fragment_lane);
                }
                let caller_lane = self.function(caller_id).and_then(lane_param);
                let same_name = caller_lane
                    .and_then(|caller| caller.name)
                    .zip(fragment_lane.name)
                    .is_some_and(|(caller, fragment)| caller == fragment);
                // Inherited bindings identify the enclosing lane by interned name. Two
                // independently explicit bindings clash even if their names happen to agree.
                let allowed = match caller_lane {
                    None => false,
                    Some(_) if fragment_lane.mode == MirParamMode::LaneInherited => same_name,
                    Some(bound) => {
                        promoted || (bound.mode == MirParamMode::LaneInherited && same_name)
                    }
                };
                if !allowed {
                    let mut diagnostic = error(
                        "nucleum_lane_fragment_clash",
                        "fragment lane binding conflicts with caller lane binding",
                        site.span,
                        vec![
                            DiagnosticArg::new(
                                "caller",
                                caller_lane
                                    .and_then(|param| param.name)
                                    .and_then(|name| {
                                        self.interner.map(|interner| interner.resolve(name))
                                    })
                                    .unwrap_or("none"),
                            ),
                            DiagnosticArg::new(
                                "fragment",
                                fragment_lane
                                    .name
                                    .and_then(|name| {
                                        self.interner.map(|interner| interner.resolve(name))
                                    })
                                    .unwrap_or("lane"),
                            ),
                        ],
                    );
                    diagnostic.definition_span = Some(fragment_lane.span);
                    self.errors.push(diagnostic);
                    return;
                }
            }
            if !Self::expand_step(
                self,
                caller_id,
                &site,
                &callee,
                &mut account,
                &mut nesting,
                &root,
            ) {
                return;
            }
        }
    }

    /// One expansion step: gate `site` against every budget, compose it, and
    /// record the splice. `false` means an expansion error was pushed and the
    /// caller must stop expanding.
    fn expand_step(
        pass: &mut CompositionPass<'_>,
        caller_id: MirFunctionId,
        site: &CallSite,
        callee: &MirFunction,
        account: &mut Account,
        nesting: &mut FxHashMap<MirBlockId, BlockNesting>,
        root: &Rc<Vec<MirFunctionId>>,
    ) -> bool {
        let enclosing = nesting
            .get(&site.block_id)
            .and_then(|block| block.site(site.stmt_index))
            .cloned()
            .unwrap_or_else(|| Nesting {
                depth: 0,
                chain: Rc::clone(root),
                root_site: 0,
            });
        let depth = enclosing.depth.saturating_add(1);
        let mut chain = enclosing.chain.as_ref().clone();
        chain.push(callee.id);
        if depth > pass.budget.max_depth {
            pass.push_expansion("depth", site.span, depth, pass.budget.max_depth, &chain);
            return false;
        }
        let cloned_nodes = count_nodes(callee) + saturating_u32(callee.params.len());
        if account.nodes.saturating_add(cloned_nodes) > pass.budget.max_cloned_nodes_per_entry {
            pass.push_expansion(
                "nodes",
                site.span,
                account.nodes.saturating_add(cloned_nodes),
                pass.budget.max_cloned_nodes_per_entry,
                &chain,
            );
            return false;
        }
        let root_site = if enclosing.depth == 0 {
            account.next_root = account.next_root.saturating_add(1);
            account.next_root
        } else {
            enclosing.root_site
        };
        let site_nodes = account
            .root_nodes
            .get(&root_site)
            .copied()
            .unwrap_or(0)
            .saturating_add(cloned_nodes);
        if site_nodes > pass.budget.max_cloned_nodes_per_root_callsite {
            pass.push_expansion(
                "callsite_nodes",
                site.span,
                site_nodes,
                pass.budget.max_cloned_nodes_per_root_callsite,
                &chain,
            );
            return false;
        }
        if account.instances.saturating_add(1) > pass.budget.max_concrete_instances {
            pass.push_expansion(
                "instances",
                site.span,
                account.instances.saturating_add(1),
                pass.budget.max_concrete_instances,
                &chain,
            );
            return false;
        }
        let site_key = (
            callee.id,
            site.block_id,
            site.stmt_index.map_or(u32::MAX, saturating_u32),
        );
        let inlines = account
            .sites
            .get(&site_key)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        if inlines > pass.budget.max_inlines_per_callsite {
            pass.push_expansion(
                "callsite",
                site.span,
                inlines,
                pass.budget.max_inlines_per_callsite,
                &chain,
            );
            return false;
        }
        // A TryCall needs a callee error channel to reconnect its alternate exit.
        // The preceding instantiation check owns the stricter text-error and caller checks;
        // this pass does not repeat signature/effect validation.
        if site.is_try_call && callee.error_ty.is_none() {
            pass.push_expansion("failable", site.span, 1, 0, &chain);
            return false;
        }
        let Some(new_blocks) = pass.inline_call(caller_id, site, callee) else {
            pass.push_expansion("survived", site.span, 1, 0, &chain);
            return false;
        };
        account.nodes = account.nodes.saturating_add(cloned_nodes);
        account.instances = account.instances.saturating_add(1);
        account.sites.insert(site_key, inlines);
        account.root_nodes.insert(root_site, site_nodes);
        pass.inlined.insert(callee.id);
        let spliced = Nesting {
            depth,
            chain: Rc::new(chain),
            root_site,
        };
        if let Some(function) = pass.function(caller_id) {
            splice_nesting(nesting, function, site, &new_blocks, &spliced);
        }
        true
    }

    /// Add the local/parameter pair needed to share a callee's explicit lane with its caller.
    /// Kernel and synthetic-kernel roots own the lane; fragment callers inherit it.
    fn add_propagated_lane_param(&mut self, caller_id: MirFunctionId, fragment_lane: &MirParam) {
        let Some(index) = self
            .functions
            .iter()
            .position(|function| function.id == caller_id)
        else {
            return;
        };
        let entry = self.is_entry(&self.functions[index]);
        let mode = if entry {
            MirParamMode::Lane
        } else {
            MirParamMode::LaneInherited
        };
        let mut ids = IdGen::from_function(&self.functions[index]);
        let local = ids.next_local();
        let function = &mut self.functions[index];
        function.params.push(MirParam {
            local,
            name: fragment_lane.name,
            ty: fragment_lane.ty,
            mode,
            span: fragment_lane.span,
        });
        function.locals.push(MirLocal {
            id: local,
            name: fragment_lane.name,
            ty: fragment_lane.ty,
            mutable: false,
            span: fragment_lane.span,
        });
    }

    /// Prepare argument bindings and fresh storage, then splice a nonempty callee body.
    /// `None` means the recorded site/body cannot be spliced, not that mutation was rolled back.
    fn inline_call(
        &mut self,
        caller_id: MirFunctionId,
        site: &CallSite,
        callee: &MirFunction,
    ) -> Option<InlineBlocks> {
        let caller_index = self
            .functions
            .iter()
            .position(|function| function.id == caller_id)?;
        if callee.blocks.is_empty() {
            return None;
        }
        let caller_lane_local = self
            .function(caller_id)
            .and_then(lane_param)
            .map(|param| param.local);
        let target = &mut self.functions[caller_index];
        if site.block_index >= target.blocks.len() {
            return None;
        }
        let try_route = try_route_of(target, site);
        if site.is_try_call && try_route.is_none() {
            return None;
        }
        let stmt_index = match site.stmt_index {
            Some(index) => index,
            None if try_route.is_some() => target.blocks[site.block_index].statements.len(),
            None => return None,
        };
        if try_route.is_none() && stmt_index >= target.blocks[site.block_index].statements.len() {
            return None;
        }
        let types = self.types;
        let mut ids = IdGen::from_function(target);
        let mut alpha = Alpha::default();
        let mut binds = Vec::new();
        // A MutRef parameter carries mutating ownership, so
        // its binding may not terminate at a fresh immutable clone — the
        // callee's writes must reach the caller's actual place. A bare caller
        // local aliases in place (the runner's MutRef place-alias contract);
        // any other place, e.g. an indexed `buf[i]`, binds a fresh *mutable*
        // local that writes back to the caller place once the callee body
        // finishes.
        // Argument operands and destinations already belong to the caller. Do not pass the
        // binds through Alpha: a numerically identical callee ID denotes different storage.
        // A read-only argument must snapshot any caller local also passed to a written MutRef
        // parameter. Bare MutRef locals alias in place; projected MutRef places write back through
        // their base local, so conservatively treating the whole base as mutable preserves value
        // semantics for overlapping arguments.
        let mutref_written_locals = callee
            .params
            .iter()
            .filter(|param| !is_lane_param(param))
            .zip(site.args.iter())
            .filter_map(|(param, arg)| {
                if param.mode != MirParamMode::MutRef || !callee_writes_local(callee, param.local) {
                    return None;
                }
                match arg {
                    MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(local),
                        ..
                    }) => Some(*local),
                    MirOperand::Place(_)
                    | MirOperand::Temp(_)
                    | MirOperand::Value(_)
                    | MirOperand::Constant(_) => None,
                }
            })
            .collect::<FxHashSet<_>>();
        // Arity was checked before composition; zip is not an arity check or default binding.
        let mut mut_writebacks: Vec<(MirPlace, MirLocalId, MirType)> = Vec::new();
        for (param, arg) in callee
            .params
            .iter()
            .filter(|param| !is_lane_param(param))
            .zip(site.args.iter())
        {
            let mut mut_target = None;
            // A read-only parameter the callee never writes aliases a bare caller local of the
            // same type in place, like a `mut` one: a copy would only duplicate the value (on a
            // device, a whole tensor) and hide the caller's buffer from the kernels that read
            // it. A caller local of another type keeps the typed bind, which converts.
            if param.mode != MirParamMode::MutRef
                && let MirOperand::Place(place) = arg
                && place.projections.is_empty()
                && let MirPlaceBase::Local(caller_local) = place.base
                && types.is_some_and(|types| {
                    local_type(target, caller_local).is_some_and(|caller_ty| {
                        caller_ty.layout_id() == param.ty.layout_id()
                            && types.equals(caller_ty.semantic_id(), param.ty.semantic_id())
                    })
                })
                && !callee_writes_local(callee, param.local)
                && !mutref_written_locals.contains(&caller_local)
            {
                alpha.locals.insert(param.local, caller_local);
                continue;
            }
            if param.mode == MirParamMode::MutRef
                && let MirOperand::Place(place) = arg
            {
                if place.projections.is_empty()
                    && let MirPlaceBase::Local(caller_local) = place.base
                {
                    alpha.locals.insert(param.local, caller_local);
                    continue;
                }
                mut_target = Some((place.clone(), param.ty));
            }
            let new_local = ids.next_local();
            alpha.locals.insert(param.local, new_local);
            target.locals.push(MirLocal {
                id: new_local,
                name: param.name,
                ty: param.ty,
                mutable: mut_target.is_some(),
                span: param.span,
            });
            binds.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(new_local),
                    value: MirValue {
                        id: ids.next_value(),
                        kind: MirValueKind::Operand(arg.clone()),
                        ty: param.ty,
                        span: site.span,
                    },
                },
                span: site.span,
            });
            if let Some((place, ty)) = mut_target {
                mut_writebacks.push((place, new_local, ty));
            }
        }
        Self::rename_inline_locals(target, &mut alpha, &mut ids, callee, caller_lane_local);
        Self::emit_inline(
            target,
            site,
            callee,
            &mut alpha,
            &mut ids,
            binds,
            &mut_writebacks,
        )
    }

    /// Reuse prepared parameter bindings so their mappings win over declarations in
    /// `callee.locals`. A lane maps to the already checked caller binding; every other unmapped
    /// local and every temporary receives fresh caller-owned storage.
    fn rename_inline_locals(
        target: &mut MirFunction,
        alpha: &mut Alpha,
        ids: &mut IdGen,
        callee: &MirFunction,
        caller_lane_local: Option<MirLocalId>,
    ) {
        if let Some(fragment_lane) = lane_param(callee)
            && let Some(caller_lane_local) = caller_lane_local
        {
            alpha.locals.insert(fragment_lane.local, caller_lane_local);
        }
        for local in &callee.locals {
            if alpha.locals.contains_key(&local.id) {
                continue;
            }
            let new_local = ids.next_local();
            alpha.locals.insert(local.id, new_local);
            target.locals.push(MirLocal {
                id: new_local,
                name: local.name,
                ty: local.ty,
                mutable: local.mutable,
                span: local.span,
            });
        }
        for temp in &callee.temps {
            let new_temp = ids.next_temp();
            alpha.temps.insert(temp.id, new_temp);
            target.temps.push(MirTemp {
                id: new_temp,
                ty: temp.ty,
                span: temp.span,
            });
        }
    }

    /// Splice the alpha-renamed callee body into `target`'s call block,
    /// connecting the cloned return edges to the caller continuation.
    fn emit_inline(
        target: &mut MirFunction,
        site: &CallSite,
        callee: &MirFunction,
        alpha: &mut Alpha,
        ids: &mut IdGen,
        binds: Vec<MirStatement>,
        mut_writebacks: &[(MirPlace, MirLocalId, MirType)],
    ) -> Option<InlineBlocks> {
        // A destination with projections has the projection's result type, not
        // its base type, and this pass carries no projection-type table to
        // compute it. Splicing would type the result assign with the base
        // type, so the site stays unresolved and reports `survived` instead.
        if site
            .destination
            .as_ref()
            .is_some_and(|place| !place.projections.is_empty())
        {
            return None;
        }
        let try_route = try_route_of(target, site);
        let stmt_index = match site.stmt_index {
            Some(index) => index,
            None if try_route.is_some() => target.blocks[site.block_index].statements.len(),
            None => return None,
        };
        let dest_ty = site
            .destination
            .as_ref()
            .and_then(|place| place_ty(target, place))
            .unwrap_or(callee.return_ty);
        let block = &mut target.blocks[site.block_index];
        if try_route.is_none() && stmt_index >= block.statements.len() {
            return None;
        }
        let mut tail = Vec::new();
        if try_route.is_none() {
            tail = block.statements.split_off(stmt_index);
            if tail.is_empty() || !matches!(tail[0].kind, MirStatementKind::Call { .. }) {
                block.statements.append(&mut tail);
                return None;
            }
            tail.remove(0);
        }
        // A single-block Return-terminated callee splices directly
        // into the caller block — arg binds, remapped statements, result
        // assign, then the caller's own tail and original terminator. No
        // entry Goto, no continue block, no fresh block ids, so the composed
        // caller keeps the single-block shape the device-safe gate admits.
        if try_route.is_none()
            && callee.blocks.len() == 1
            && matches!(
                callee.blocks[0].terminator.kind,
                MirTerminatorKind::Return(_)
            )
        {
            let spliced = Self::direct_splice_statements(
                &callee.blocks[0],
                site,
                dest_ty,
                alpha,
                ids,
                mut_writebacks,
            );
            block.statements.extend(binds);
            block.statements.extend(spliced);
            block.statements.extend(tail);
            return Some(InlineBlocks {
                cloned: Vec::new(),
                continue_id: None,
            });
        }
        // Seed every block mapping before copying any terminator: forward edges and back
        // edges must both refer to the cloned graph, never to numerically matching caller IDs.
        for block in &callee.blocks {
            alpha.blocks.insert(block.id, ids.next_block());
        }
        // A failable call continues in its own `ok` block; the callee's
        // throws leave through the caller's error edge.
        let continue_id = match &try_route {
            Some(route) => route.ok_block,
            None => ids.next_block(),
        };
        let cloned_entry = *alpha.blocks.get(&callee.blocks[0].id)?;
        let mut cloned = Vec::new();
        let mut cloned_ids = Vec::new();
        for block in &callee.blocks {
            let mapped = remap_and_connect(
                block,
                alpha,
                ids,
                site.destination.as_ref(),
                continue_id,
                dest_ty,
                mut_writebacks,
                try_route
                    .as_ref()
                    .map(|route| (route, callee.error_ty.unwrap_or(callee.return_ty))),
            );
            cloned_ids.push(mapped.id);
            cloned.push(mapped);
        }
        let old_term = std::mem::replace(
            &mut block.terminator,
            MirTerminator {
                kind: MirTerminatorKind::Goto(cloned_entry),
                span: site.span,
            },
        );
        block.statements.extend(binds);
        if let Some(route) = &try_route {
            target.blocks.extend(cloned);
            if route.propagates {
                drop_unreferenced_block(target, route.error_block);
            }
            return Some(InlineBlocks {
                cloned: cloned_ids,
                continue_id: None,
            });
        }
        target.blocks.push(MirBlock {
            id: continue_id,
            statements: tail,
            terminator: old_term,
            span: site.span,
        });
        target.blocks.extend(cloned);
        Some(InlineBlocks {
            cloned: cloned_ids,
            continue_id: Some(continue_id),
        })
    }

    /// Build a straight-line splice without changing the caller's original terminator.
    /// Normal-return writebacks precede the optional result assignment, just as in a call.
    fn direct_splice_statements(
        callee_block: &MirBlock,
        site: &CallSite,
        dest_ty: MirType,
        alpha: &mut Alpha,
        ids: &mut IdGen,
        mut_writebacks: &[(MirPlace, MirLocalId, MirType)],
    ) -> Vec<MirStatement> {
        let mut spliced: Vec<_> = callee_block
            .statements
            .iter()
            .map(|stmt| remap_stmt(stmt, alpha, ids))
            .collect();
        // Publish mut-output clones after the callee body and
        // before the result assign, so a destination overlapping a mut
        // place keeps call semantics (param writes precede the
        // return-value assign).
        for (place, local, ty) in mut_writebacks {
            spliced.push(writeback_stmt(
                place,
                *local,
                *ty,
                callee_block.terminator.span,
                ids,
            ));
        }
        if let (Some(dest), MirTerminatorKind::Return(Some(operand))) =
            (site.destination.as_ref(), &callee_block.terminator.kind)
        {
            spliced.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: dest.clone(),
                    value: MirValue {
                        id: ids.next_value(),
                        kind: MirValueKind::Operand(alpha.operand(operand, ids)),
                        ty: dest_ty,
                        span: callee_block.terminator.span,
                    },
                },
                span: callee_block.terminator.span,
            });
        }
        spliced
    }

    /// Attach budget facts and, when the chain includes a callee, its definition span.
    fn push_expansion(
        &mut self,
        reason: &'static str,
        span: Span,
        observed: u32,
        limit: u32,
        chain: &[MirFunctionId],
    ) {
        // The innermost chain link is the callee that tripped the budget; its
        // definition is the secondary span. A one-link chain names only the
        // caller, which has no callee to point at.
        let definition_span = match chain {
            [_, .., callee] => self.function(*callee).map(|function| function.span),
            _ => None,
        };
        let chain = self.chain_labels(chain);
        let mut diagnostic = error(
            ISSUE_EXPANSION,
            reason,
            span,
            vec![
                DiagnosticArg::new("kind", reason),
                DiagnosticArg::new("observed", observed.to_string()),
                DiagnosticArg::new("limit", limit.to_string()),
                DiagnosticArg::new("chain", &chain),
            ],
        );
        diagnostic.definition_span = definition_span;
        self.errors.push(diagnostic);
    }

    /// Join interned or numeric function labels for diagnostics; missing IDs stay visible as
    /// `fn#N` rather than disappearing from an expansion chain.
    fn chain_labels(&self, ids: &[MirFunctionId]) -> String {
        ids.iter()
            .map(|id| {
                self.function(*id).map_or_else(
                    || format!("fn#{}", id.0),
                    |function| function_label(function, self.interner),
                )
            })
            .collect::<Vec<_>>()
            .join(" → ")
    }

    fn resolver(&self) -> Resolver<'_> {
        Resolver {
            functions: self.functions,
            monomorphizations: self.monomorphizations,
            roles: self.roles,
            metadata: self.metadata,
        }
    }

    fn function(&self, id: MirFunctionId) -> Option<&MirFunction> {
        self.functions.iter().find(|function| function.id == id)
    }

    fn is_device_callee(&self, function: &MirFunction) -> bool {
        matches!(
            role_of(function, self.roles, self.metadata),
            RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel
        )
    }

    /// First-pass expansion roots: every kernel-role function, including private compute
    /// helpers, plus synthetic kernel closures. Launch visibility matters only for pruning.
    fn is_entry(&self, function: &MirFunction) -> bool {
        matches!(
            role_of(function, self.roles, self.metadata),
            RoleKind::Entry | RoleKind::SyntheticKernel
        )
    }
}

/// Read-only call resolution shared by graph construction, expansion, and survivor checks.
/// This recognizes direct calls only; it does not devirtualize closure or value callees.
struct Resolver<'a> {
    functions: &'a [MirFunction],
    monomorphizations: &'a [MirMonomorphization],
    roles: &'a FxHashMap<DefId, MirDeviceRole>,
    metadata: &'a MirDeviceFunctionMetadataMap,
}

impl Resolver<'_> {
    fn has_device_call(&self, function: &MirFunction) -> bool {
        !self.device_sites(function).is_empty()
    }

    /// Find direct calls with resolved device identity, also retaining unmatched explicit
    /// specializations when a same-source body proves that identity. The containing function's
    /// role is not tested here: callers of this helper exclude host launch boundaries.
    fn device_sites(&self, function: &MirFunction) -> Vec<CallSite> {
        Self::all_callees(function)
            .into_iter()
            .filter(|site| self.is_device_callee(&site.callee))
            .collect()
    }

    /// Collect only top-level `Call` statements and `TryCall` terminators, in traversal order.
    /// Calls inside optional-chain values or captured intrinsic bodies are not discovery sites.
    /// The same restricted scan supplies pruning references and cycle-graph edges.
    fn all_callees(function: &MirFunction) -> Vec<CallSite> {
        let mut sites = Vec::new();
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (stmt_index, stmt) in block.statements.iter().enumerate() {
                if let MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } = &stmt.kind
                {
                    sites.push(CallSite {
                        block_index,
                        block_id: block.id,
                        stmt_index: Some(stmt_index),
                        is_try_call: false,
                        destination: destination.clone(),
                        callee: callee.clone(),
                        args: args.clone(),
                        span: stmt.span,
                    });
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                ..
            } = &block.terminator.kind
            {
                sites.push(CallSite {
                    block_index,
                    block_id: block.id,
                    stmt_index: None,
                    is_try_call: true,
                    destination: destination.clone(),
                    callee: callee.clone(),
                    args: args.clone(),
                    span: block.terminator.span,
                });
            }
        }
        sites
    }

    /// Keep unresolved explicit specializations discoverable when a same-source body proves
    /// device identity. A role-table entry without any body is insufficient for this scan.
    fn is_device_callee(&self, callee: &MirCallee) -> bool {
        let is_device = |function: &MirFunction| {
            matches!(
                role_of(function, self.roles, self.metadata),
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel
            )
        };
        match self.resolve_function(callee) {
            Some(function) => is_device(function),
            // A generic call whose type args match no instance of a device
            // source is still a device call: it stays a site so expansion
            // reports it `unresolved` instead of leaving it behind unchecked.
            None => matches!(callee, MirCallee::Definition { source, .. }
                if self.functions.iter().any(|function| function.source == Some(*source) && is_device(function))),
        }
    }

    /// Resolve a function ID or the first matching source/type-argument monomorphization.
    /// Empty type arguments permit a same-source fallback; explicit unmatched arguments do not.
    /// Shape arguments are not present on `MirCallee` and are not compared here.
    fn resolve_function(&self, callee: &MirCallee) -> Option<&MirFunction> {
        match callee {
            MirCallee::Function(id) => self.functions.iter().find(|function| function.id == *id),
            MirCallee::Definition { source, type_args } => self
                .monomorphizations
                .iter()
                .find(|mono| {
                    mono.key.source == *source
                        && (type_args.is_empty() || &mono.key.type_args == type_args)
                })
                .and_then(|mono| {
                    self.functions
                        .iter()
                        .find(|function| function.id == mono.function)
                })
                .or_else(|| {
                    // Only a callee without explicit type args names its
                    // source plainly; explicit args that match no
                    // monomorphization are unresolved, never an arbitrary
                    // same-source function.
                    if !type_args.is_empty() {
                        return None;
                    }
                    self.functions
                        .iter()
                        .find(|function| function.source == Some(*source))
                }),
            MirCallee::Closure(_) | MirCallee::Value(_) => None,
        }
    }
}

/// Snapshot of one ordinary or failable call before its surrounding body is rewritten.
/// Recollect after each splice: vector positions are not persistent call-site identities.
#[derive(Clone)]
struct CallSite {
    /// Position in the caller's block vector; distinct from the block's MIR identity.
    block_index: usize,
    block_id: MirBlockId,
    /// `None` selects the block's `TryCall` terminator instead of a statement.
    stmt_index: Option<usize>,
    is_try_call: bool,
    /// `None` discards the normal return value, not the callee's effects.
    destination: Option<MirPlace>,
    callee: MirCallee,
    args: Vec<MirOperand>,
    span: Span,
}

/// Structural changes needed to update nesting after a successful splice.
struct InlineBlocks {
    /// Fresh block ids the splice added (cloned callee blocks).
    cloned: Vec<MirBlockId>,
    /// Fresh continuation holding an ordinary call's original tail and terminator.
    /// `None` means either an in-place splice or a `TryCall` reusing its existing `ok` block;
    /// the latter can still add cloned blocks.
    continue_id: Option<MirBlockId>,
}

/// Call-nesting context of one statement (or terminator): how many calls
/// deep the code sits, and the call chain that put it there.
#[derive(Clone)]
struct Nesting {
    depth: u32,
    chain: Rc<Vec<MirFunctionId>>,
    /// Root call site this code is charged to; 0 for the entry's own
    /// statements before any root site has been allocated.
    root_site: u32,
}

/// Per-block nesting, parallel to the block's statements plus its terminator.
struct BlockNesting {
    statements: Vec<Nesting>,
    terminator: Nesting,
}

impl BlockNesting {
    /// Initialize original code at depth zero, sharing one immutable diagnostic chain.
    fn root(statements: usize, root: &Rc<Vec<MirFunctionId>>) -> Self {
        let at_root = Nesting {
            depth: 0,
            chain: Rc::clone(root),
            root_site: 0,
        };
        Self {
            statements: vec![at_root.clone(); statements],
            terminator: at_root,
        }
    }

    /// The nesting of a call site: its statement, or the terminator for a
    /// `TryCall`.
    fn site(&self, stmt_index: Option<usize>) -> Option<&Nesting> {
        match stmt_index {
            Some(index) => self.statements.get(index),
            None => Some(&self.terminator),
        }
    }
}

/// Update the per-statement nesting after `site` was inlined. Only the
/// statements the splice introduced take `spliced`; the caller's own tail and
/// terminator keep the nesting they already had.
fn splice_nesting(
    nesting: &mut FxHashMap<MirBlockId, BlockNesting>,
    caller: &MirFunction,
    site: &CallSite,
    new_blocks: &InlineBlocks,
    spliced: &Nesting,
) {
    let Some(block) = caller.blocks.get(site.block_index) else {
        return;
    };
    let Some(entry) = nesting.get_mut(&site.block_id) else {
        return;
    };
    let Some(stmt_index) = site.stmt_index else {
        // Failable call: the block's `TryCall` became a jump into the cloned
        // callee blocks; only the argument binds were appended to its head.
        let binds = block
            .statements
            .len()
            .saturating_sub(entry.statements.len());
        entry.statements.extend(vec![spliced.clone(); binds]);
        entry.terminator = spliced.clone();
        nest_cloned_blocks(nesting, caller, &new_blocks.cloned, spliced);
        return;
    };
    let inserted = |kept: usize| vec![spliced.clone(); block.statements.len().saturating_sub(kept)];
    match new_blocks.continue_id {
        // No-new-blocks splice: binds and the callee body replace the call
        // statement in place; the caller's tail follows unchanged.
        None => {
            let tail = entry.statements.split_off(stmt_index + 1);
            entry.statements.truncate(stmt_index);
            let kept = stmt_index + tail.len();
            entry.statements.extend(inserted(kept));
            entry.statements.extend(tail);
        }
        // Goto-join splice: the block keeps its head and the argument binds,
        // the caller's tail and terminator move to the continue block, and
        // the cloned callee blocks sit at the spliced nesting.
        Some(continue_id) => {
            let mut tail = entry.statements.split_off(stmt_index);
            tail.remove(0);
            entry.statements.truncate(stmt_index);
            entry.statements.extend(inserted(stmt_index));
            let old_terminator = std::mem::replace(&mut entry.terminator, spliced.clone());
            nesting.insert(
                continue_id,
                BlockNesting {
                    statements: tail,
                    terminator: old_terminator,
                },
            );
            nest_cloned_blocks(nesting, caller, &new_blocks.cloned, spliced);
        }
    }
}

/// Register the cloned callee blocks at the spliced nesting: every statement
/// and the terminator sit one call deeper than the site they came from.
fn nest_cloned_blocks(
    nesting: &mut FxHashMap<MirBlockId, BlockNesting>,
    caller: &MirFunction,
    cloned: &[MirBlockId],
    spliced: &Nesting,
) {
    for cloned_id in cloned {
        let len = caller
            .blocks
            .iter()
            .find(|block| block.id == *cloned_id)
            .map_or(0, |block| block.statements.len());
        nesting.insert(
            *cloned_id,
            BlockNesting {
                statements: vec![spliced.clone(); len],
                terminator: spliced.clone(),
            },
        );
    }
}

/// Budget charges for one expanded function, independent of other expansion roots.
struct Account {
    /// Sum of estimates charged by successful inline operations, not final MIR size.
    nodes: u32,
    /// Number of successful inline operations, not distinct callee identities.
    instances: u32,
    /// Per-caller expansion steps; the key omits the caller id because one
    /// `Account` never spans two expansion roots. `u32::MAX` denotes a terminator site.
    sites: FxHashMap<(MirFunctionId, MirBlockId, u32), u32>,
    /// Next root call-site id; ids stay stable for the life of the account so
    /// nested sites can charge back to the site that pulled them in.
    next_root: u32,
    /// Cloned nodes charged to each root call site and everything it pulled in.
    root_nodes: FxHashMap<u32, u32>,
}

impl Account {
    fn new() -> Self {
        Self {
            nodes: 0,
            instances: 0,
            sites: FxHashMap::default(),
            next_root: 0,
            root_nodes: FxHashMap::default(),
        }
    }
}

/// Call-graph classification, not public visibility or a backend-admission decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoleKind {
    /// A source kernel or inferred kernel entry/helper; not necessarily a launch entry.
    Entry,
    /// A source fragment or inferred fragment-role helper; its body survives helper pruning.
    Fragment,
    /// A source-less synthetic kernel closure: device-side for composition
    /// (its direct call composes into kernel callers, and it composes its
    /// own device calls), never a launch entry. Classified only through the
    /// explicit metadata carrier — never from `source: None`, a name, or the
    /// compute stage.
    SyntheticKernel,
    /// No device role established by the supplied source roles or recognized origin metadata.
    Other,
}

/// Recognize inferred entries first, then source roles, synthetic closures, and inferred helpers.
/// Inferred helpers use their metadata role. Without a source role, an unrecognized origin
/// supplies no device identity.
/// This precedence must agree with `fragment_instantiation::InstantiationChecker::role_of_function`
/// so the checker and rewriter select the same device call graph. A shader stage, visibility,
/// name, or missing source alone is insufficient evidence of a device role.
fn role_of(
    function: &MirFunction,
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> RoleKind {
    if metadata
        .get(&function.id)
        .is_some_and(|row| row.origin == MirFunctionOrigin::InferredKernelEntry)
    {
        return RoleKind::Entry;
    }
    if let Some(source) = function.source {
        match roles.get(&source) {
            Some(MirDeviceRole::Kernel) => return RoleKind::Entry,
            Some(MirDeviceRole::Fragment) => return RoleKind::Fragment,
            None => {}
        }
    }
    if metadata
        .get(&function.id)
        .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::KernelCallBody)
    {
        return RoleKind::Fragment;
    }
    if metadata
        .get(&function.id)
        .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::SyntheticKernelClosure)
    {
        return RoleKind::SyntheticKernel;
    }
    if metadata
        .get(&function.id)
        .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::InferredKernelHelper)
    {
        return if metadata
            .get(&function.id)
            .is_some_and(|row| row.role == MirDeviceRole::Kernel)
        {
            RoleKind::Entry
        } else {
            RoleKind::Fragment
        };
    }
    RoleKind::Other
}

/// Prefer a nonempty interned name, falling back to source identity and then MIR function identity.
fn function_label(function: &MirFunction, interner: Option<&Interner>) -> String {
    if let (Some(interner), Some(name)) = (interner, function.name) {
        let resolved = interner.resolve(name);
        if !resolved.is_empty() {
            return resolved.to_owned();
        }
    }
    match function.source {
        Some(def) => format!("#{}", def.0),
        None => format!("fn#{}", function.id.0),
    }
}

/// Rotate a closed cycle to start at its smallest function ID without reversing edge direction.
/// The final repeated node is restored so differently chosen DFS roots deduplicate equally.
fn normalize_cycle(cycle: &[MirFunctionId]) -> Vec<MirFunctionId> {
    if cycle.len() < 2 {
        return cycle.to_vec();
    }
    let body = &cycle[..cycle.len() - 1];
    let min_at = body
        .iter()
        .enumerate()
        .min_by_key(|(_, id)| id.0)
        .map_or(0, |(index, _)| index);
    let mut rotated = body[min_at..].to_vec();
    rotated.extend_from_slice(&body[..min_at]);
    if let Some(first) = rotated.first().copied() {
        rotated.push(first);
    }
    rotated
}

/// Both explicit and inherited lanes are implicit call bindings, not positional arguments.
fn is_lane_param(param: &MirParam) -> bool {
    matches!(param.mode, MirParamMode::Lane | MirParamMode::LaneInherited)
}

/// The declared type of `local` in `function`, from its parameters or locals.
fn local_type(function: &MirFunction, local: MirLocalId) -> Option<MirType> {
    function
        .params
        .iter()
        .find(|param| param.local == local)
        .map(|param| param.ty)
        .or_else(|| {
            function
                .locals
                .iter()
                .find(|candidate| candidate.id == local)
                .map(|candidate| candidate.ty)
        })
}

/// Whether any statement of `callee` stores to `local` (as a whole or through a projection).
fn callee_writes_local(callee: &MirFunction, local: MirLocalId) -> bool {
    let writes = |place: &MirPlace| place.base == MirPlaceBase::Local(local);
    callee
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| match &statement.kind {
            MirStatementKind::Assign { place, .. } => writes(place),
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => {
                destination.as_ref().is_some_and(writes)
            }
            MirStatementKind::Construct { destination, .. } => writes(destination),
        })
}

/// Recover the single iteration binding expected by composition. Multiple lane parameters
/// are not diagnosed here: input qualification must have established uniqueness.
fn lane_param(function: &MirFunction) -> Option<&MirParam> {
    function.params.iter().find(|param| is_lane_param(param))
}

/// Start a diagnostic without a secondary site; callers with a known callee/lane attach it.
fn error(
    issue: &'static str,
    reason: &'static str,
    span: Span,
    args: Vec<DiagnosticArg>,
) -> FragmentCompositionError {
    FragmentCompositionError {
        issue,
        reason,
        span,
        definition_span: None,
        args,
    }
}

/// `usize` → `u32` for budget accounting: a value past `u32::MAX` counts as
/// the ceiling rather than wrapping.
fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Estimate a clone as declarations plus blocks, statements, and one terminator per block.
/// The caller adds parameter charges; values and synthesized splice/writeback nodes are not
/// counted separately. Additions assume totals fit `u32`, despite length conversion saturating.
fn count_nodes(function: &MirFunction) -> u32 {
    let stmts = function
        .blocks
        .iter()
        .map(|block| saturating_u32(block.statements.len()) + 1)
        .sum::<u32>();
    stmts
        + saturating_u32(function.locals.len())
        + saturating_u32(function.temps.len())
        + saturating_u32(function.blocks.len())
}

/// Look up the base slot's type, or `None` if the slot is absent from this function.
/// Callers refuse destinations with projections before calling this, so the returned
/// type is always the destination's type: this does not compute a projection's result
/// type.
fn place_ty(function: &MirFunction, place: &MirPlace) -> Option<MirType> {
    match place.base {
        MirPlaceBase::Local(id) => function
            .params
            .iter()
            .find(|param| param.local == id)
            .map(|param| param.ty)
            .or_else(|| {
                function
                    .locals
                    .iter()
                    .find(|local| local.id == id)
                    .map(|local| local.ty)
            }),
        MirPlaceBase::Temp(id) => function.temp_ty(id),
    }
}

/// One callee clone's function-local renaming maps; semantic types, symbols, and function IDs
/// are program-wide inputs and stay unchanged. Storage/blocks are seeded before copying uses;
/// values are allocated lazily so every reference to one old value receives the same fresh ID.
#[derive(Default)]
struct Alpha {
    locals: FxHashMap<MirLocalId, MirLocalId>,
    temps: FxHashMap<MirTempId, MirTempId>,
    blocks: FxHashMap<MirBlockId, MirBlockId>,
    values: FxHashMap<MirValueId, MirValueId>,
}

/// Fresh function-local IDs above the caller's current maxima, including parameter locals.
/// `from_function` scans existing declarations/assignments, not vector lengths, so sparse IDs
/// are valid. Subsequent increments assume expansion will not exhaust the `u32` namespace.
struct IdGen {
    local: u32,
    temp: u32,
    block: u32,
    value: u32,
}

impl IdGen {
    /// Seed counters from caller declarations and top-level assignments. The counters reserve
    /// no IDs in a side table; the surrounding splice must publish every generated declaration.
    fn from_function(function: &MirFunction) -> Self {
        let mut r#gen = Self {
            local: 0,
            temp: 0,
            block: 0,
            value: 0,
        };
        for param in &function.params {
            r#gen.local = r#gen.local.max(param.local.0.saturating_add(1));
        }
        for local in &function.locals {
            r#gen.local = r#gen.local.max(local.id.0.saturating_add(1));
        }
        for temp in &function.temps {
            r#gen.temp = r#gen.temp.max(temp.id.0.saturating_add(1));
        }
        for block in &function.blocks {
            r#gen.block = r#gen.block.max(block.id.0.saturating_add(1));
            for stmt in &block.statements {
                if let MirStatementKind::Assign { value, .. } = &stmt.kind {
                    r#gen.value = r#gen.value.max(value.id.0.saturating_add(1));
                }
            }
        }
        r#gen
    }

    fn next_local(&mut self) -> MirLocalId {
        let id = MirLocalId(self.local);
        self.local += 1;
        id
    }

    fn next_temp(&mut self) -> MirTempId {
        let id = MirTempId(self.temp);
        self.temp += 1;
        id
    }

    fn next_block(&mut self) -> MirBlockId {
        let id = MirBlockId(self.block);
        self.block += 1;
        id
    }

    fn next_value(&mut self) -> MirValueId {
        let id = MirValueId(self.value);
        self.value += 1;
        id
    }
}

impl Alpha {
    // Storage and block lookups preserve unmapped IDs. The preparation pass must seed every
    // callee-local identity that needs renaming; this fallback is not a validity check.
    fn local(&self, id: MirLocalId) -> MirLocalId {
        self.locals.get(&id).copied().unwrap_or(id)
    }

    fn temp(&self, id: MirTempId) -> MirTempId {
        self.temps.get(&id).copied().unwrap_or(id)
    }

    fn block(&self, id: MirBlockId) -> MirBlockId {
        self.blocks.get(&id).copied().unwrap_or(id)
    }

    /// Allocate one value identity per clone, even when an operand is encountered before the
    /// corresponding definition. This keeps references consistent; it does not prove use order.
    fn value(&mut self, id: MirValueId, ids: &mut IdGen) -> MirValueId {
        *self.values.entry(id).or_insert_with(|| ids.next_value())
    }

    /// Rename local uses recursively; constants retain their program-wide types, symbols,
    /// and function identities rather than entering the function-local renaming maps.
    fn operand(&mut self, operand: &MirOperand, ids: &mut IdGen) -> MirOperand {
        match operand {
            MirOperand::Place(place) => MirOperand::Place(self.place(place, ids)),
            MirOperand::Temp(id) => MirOperand::Temp(self.temp(*id)),
            MirOperand::Value(id) => MirOperand::Value(self.value(*id, ids)),
            MirOperand::Constant(constant) => MirOperand::Constant(constant.clone()),
        }
    }

    /// Rename both storage and computed index operands; field/projection descriptors stay intact.
    fn place(&mut self, place: &MirPlace, ids: &mut IdGen) -> MirPlace {
        MirPlace {
            base: match place.base {
                MirPlaceBase::Local(id) => MirPlaceBase::Local(self.local(id)),
                MirPlaceBase::Temp(id) => MirPlaceBase::Temp(self.temp(id)),
            },
            projections: place
                .projections
                .iter()
                .map(|projection| match projection {
                    MirProjection::Index(operand) => {
                        MirProjection::Index(self.operand(operand, ids))
                    }
                    MirProjection::ProvenIndex(operand) => {
                        MirProjection::ProvenIndex(self.operand(operand, ids))
                    }
                    other => other.clone(),
                })
                .collect(),
        }
    }

    fn opt_place(&mut self, place: Option<&MirPlace>, ids: &mut IdGen) -> Option<MirPlace> {
        place.map(|place| self.place(place, ids))
    }

    /// Keep global callee identities while renaming captured environments or indirect operands.
    fn callee(&mut self, callee: &MirCallee, ids: &mut IdGen) -> MirCallee {
        match callee {
            MirCallee::Function(id) => MirCallee::Function(*id),
            MirCallee::Definition { source, type_args } => MirCallee::Definition {
                source: *source,
                type_args: type_args.clone(),
            },
            MirCallee::Closure(closure) => {
                let mut closure = closure.clone();
                closure.environment = self.operand(&closure.environment, ids);
                MirCallee::Closure(closure)
            }
            MirCallee::Value(operand) => MirCallee::Value(self.operand(operand, ids)),
        }
    }

    /// Clone a computation with fresh local uses/identity and unchanged semantic type and span.
    fn value_node(&mut self, value: &MirValue, ids: &mut IdGen) -> MirValue {
        MirValue {
            id: self.value(value.id, ids),
            kind: match &value.kind {
                MirValueKind::Operand(operand) => MirValueKind::Operand(self.operand(operand, ids)),
                MirValueKind::Closure(closure) => {
                    let mut closure = closure.clone();
                    closure.environment = self.operand(&closure.environment, ids);
                    MirValueKind::Closure(closure)
                }
                MirValueKind::Unary { op, operand } => MirValueKind::Unary {
                    op: *op,
                    operand: self.operand(operand, ids),
                },
                MirValueKind::Binary { op, lhs, rhs } => MirValueKind::Binary {
                    op: *op,
                    lhs: self.operand(lhs, ids),
                    rhs: self.operand(rhs, ids),
                },
                MirValueKind::Option(op) => MirValueKind::Option(self.option_op(op, ids)),
                MirValueKind::TensorExtent { tensor, axis } => MirValueKind::TensorExtent {
                    tensor: self.operand(tensor, ids),
                    axis: *axis,
                },
            },
            ty: value.ty,
            span: value.span,
        }
    }

    /// Rename nested optional operands, including call/index operands inside a chain link.
    fn option_op(&mut self, op: &MirOptionOp, ids: &mut IdGen) -> MirOptionOp {
        match op {
            MirOptionOp::None => MirOptionOp::None,
            MirOptionOp::Some(operand) => MirOptionOp::Some(self.operand(operand, ids)),
            MirOptionOp::IsNil(operand) => MirOptionOp::IsNil(self.operand(operand, ids)),
            MirOptionOp::IsNotNil(operand) => MirOptionOp::IsNotNil(self.operand(operand, ids)),
            MirOptionOp::Unwrap { value, mode } => MirOptionOp::Unwrap {
                value: self.operand(value, ids),
                mode: *mode,
            },
            MirOptionOp::Coalesce { value, fallback } => MirOptionOp::Coalesce {
                value: self.operand(value, ids),
                fallback: self.operand(fallback, ids),
            },
            MirOptionOp::Chain { base, link } => MirOptionOp::Chain {
                base: self.operand(base, ids),
                link: self.link(link, ids),
            },
        }
    }

    /// A field link contains only global identity; index and call links also contain local uses.
    fn link(&mut self, link: &MirOptionChainLink, ids: &mut IdGen) -> MirOptionChainLink {
        match link {
            MirOptionChainLink::Index(operand) => {
                MirOptionChainLink::Index(self.operand(operand, ids))
            }
            MirOptionChainLink::Call { callee, args } => MirOptionChainLink::Call {
                callee: self.callee(callee, ids),
                args: args.iter().map(|arg| self.operand(arg, ids)).collect(),
            },
            other => other.clone(),
        }
    }

    /// Preserve aggregate shape and field order while renaming every payload, spread, and key.
    fn aggregate(&mut self, aggregate: &MirAggregate, ids: &mut IdGen) -> MirAggregate {
        MirAggregate {
            kind: aggregate.kind.clone(),
            ty: aggregate.ty,
            fields: match &aggregate.fields {
                MirAggregateFields::Ordered(items) => MirAggregateFields::Ordered(
                    items
                        .iter()
                        .map(|item| match item {
                            MirAggregateItem::Operand(operand) => {
                                MirAggregateItem::Operand(self.operand(operand, ids))
                            }
                            MirAggregateItem::Spread(operand) => {
                                MirAggregateItem::Spread(self.operand(operand, ids))
                            }
                        })
                        .collect(),
                ),
                MirAggregateFields::Named(items) => MirAggregateFields::Named(
                    items
                        .iter()
                        .map(|item| MirNamedOperand {
                            name: item.name,
                            value: self.operand(&item.value, ids),
                        })
                        .collect(),
                ),
                MirAggregateFields::Keyed(items) => MirAggregateFields::Keyed(
                    items
                        .iter()
                        .map(|item| MirKeyValueOperand {
                            key: self.operand(&item.key, ids),
                            value: self.operand(&item.value, ids),
                        })
                        .collect(),
                ),
            },
        }
    }

    /// Intrinsic descriptors can hide local operands too, so renaming only `args` is insufficient.
    /// Return types remain in the unchanged semantic arena.
    fn runtime(&mut self, call: &MirRuntimeCall, ids: &mut IdGen) -> MirRuntimeCall {
        MirRuntimeCall {
            intrinsic: self.intrinsic(&call.intrinsic, ids),
            args: call.args.iter().map(|arg| self.operand(arg, ids)).collect(),
            return_ty: call.return_ty,
        }
    }

    /// Most intrinsic descriptors contain no local IDs; conversions and thread bodies do.
    fn intrinsic(&mut self, intrinsic: &MirIntrinsic, ids: &mut IdGen) -> MirIntrinsic {
        match intrinsic {
            MirIntrinsic::Convert(conversion) => {
                MirIntrinsic::Convert(self.conversion(conversion, ids))
            }
            MirIntrinsic::ThreadReduce(filum) => {
                MirIntrinsic::ThreadReduce(self.filum_reduce(filum, ids))
            }
            other => other.clone(),
        }
    }

    /// A declared `filum` carries its own binder locals and the captured term
    /// body, all in the enclosing function's id space, so cloning the node into
    /// a caller renames them with the rest of the callee. The term-function
    /// form (`term_captures` set) names the term function's own parameter
    /// locals instead, which the clone does not touch.
    fn filum_reduce(&mut self, filum: &MirFilumReduceOp, ids: &mut IdGen) -> MirFilumReduceOp {
        let mut filum = filum.clone();
        if filum.term_captures.is_some() {
            return filum;
        }
        filum.term_binder = self.local(filum.term_binder);
        filum.term_result = self.local(filum.term_result);
        for coordinate in &mut filum.coordinates {
            coordinate.local = self.local(coordinate.local);
        }
        filum.term_body = filum
            .term_body
            .iter()
            .map(|stmt| remap_stmt(stmt, self, ids))
            .collect();
        filum
    }

    /// Conversion recovery operands and defaults are local uses; the failure edge is block-local too.
    fn conversion(&mut self, conversion: &MirConversion, ids: &mut IdGen) -> MirConversion {
        let mut conversion = conversion.clone();
        conversion.recovery = conversion
            .recovery
            .as_ref()
            .map(|operand| self.operand(operand, ids));
        conversion.recovery_block = conversion.recovery_block.map(|block| self.block(block));
        conversion.struct_defaults = conversion
            .struct_defaults
            .iter()
            .map(|defaults| radix_mir::MirStructFieldDefaults {
                def_id: defaults.def_id,
                fields: defaults
                    .fields
                    .iter()
                    .map(|field| MirNamedOperand {
                        name: field.name,
                        value: self.operand(&field.value, ids),
                    })
                    .collect(),
            })
            .collect();
        conversion
    }
}

/// Clone a block using the preallocated CFG map and preserve its source span.
fn remap_block(block: &MirBlock, alpha: &mut Alpha, ids: &mut IdGen) -> MirBlock {
    MirBlock {
        id: alpha.block(block.id),
        statements: block
            .statements
            .iter()
            .map(|stmt| remap_stmt(stmt, alpha, ids))
            .collect(),
        terminator: remap_terminator(&block.terminator, alpha, ids),
        span: block.span,
    }
}

/// Rename destinations as well as inputs: leaving either in the callee namespace can alias
/// an unrelated caller slot. Keep the original statement span for diagnostics.
fn remap_stmt(stmt: &MirStatement, alpha: &mut Alpha, ids: &mut IdGen) -> MirStatement {
    MirStatement {
        kind: match &stmt.kind {
            MirStatementKind::Assign { place, value } => MirStatementKind::Assign {
                place: alpha.place(place, ids),
                value: alpha.value_node(value, ids),
            },
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => MirStatementKind::Call {
                destination: alpha.opt_place(destination.as_ref(), ids),
                callee: alpha.callee(callee, ids),
                args: args.iter().map(|arg| alpha.operand(arg, ids)).collect(),
            },
            MirStatementKind::RuntimeCall { destination, call } => MirStatementKind::RuntimeCall {
                destination: alpha.opt_place(destination.as_ref(), ids),
                call: alpha.runtime(call, ids),
            },
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => MirStatementKind::Construct {
                destination: alpha.place(destination, ids),
                aggregate: alpha.aggregate(aggregate, ids),
            },
        },
        span: stmt.span,
    }
}

/// Rename local operands and every successor while retaining the original exit kind.
/// Return-to-continuation rewriting is separate because it needs the caller's call-site route.
fn remap_terminator(
    terminator: &MirTerminator,
    alpha: &mut Alpha,
    ids: &mut IdGen,
) -> MirTerminator {
    MirTerminator {
        kind: match &terminator.kind {
            MirTerminatorKind::Return(operand) => MirTerminatorKind::Return(
                operand.as_ref().map(|operand| alpha.operand(operand, ids)),
            ),

            MirTerminatorKind::ReturnError(operand) => {
                MirTerminatorKind::ReturnError(alpha.operand(operand, ids))
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                ok_block,
                error_place,
                error_block,
            } => MirTerminatorKind::TryCall {
                destination: alpha.opt_place(destination.as_ref(), ids),
                callee: alpha.callee(callee, ids),
                args: args.iter().map(|arg| alpha.operand(arg, ids)).collect(),
                ok_block: alpha.block(*ok_block),
                error_place: alpha.place(error_place, ids),
                error_block: alpha.block(*error_block),
            },
            MirTerminatorKind::Goto(block) => MirTerminatorKind::Goto(alpha.block(*block)),
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => MirTerminatorKind::Branch {
                condition: alpha.operand(condition, ids),
                then_block: alpha.block(*then_block),
                else_block: alpha.block(*else_block),
            },
            MirTerminatorKind::Switch {
                value,
                cases,
                default,
            } => MirTerminatorKind::Switch {
                value: alpha.operand(value, ids),
                cases: cases
                    .iter()
                    .map(|case| radix_mir::MirSwitchCase {
                        value: case.value.clone(),
                        target: alpha.block(case.target),
                    })
                    .collect(),
                default: alpha.block(*default),
            },
            MirTerminatorKind::Unreachable => MirTerminatorKind::Unreachable,
        },
        span: terminator.span,
    }
}

/// Publish a copied `MutRef` parameter to an already caller-relative place on normal return.
fn writeback_stmt(
    place: &MirPlace,
    local: MirLocalId,
    ty: MirType,
    span: Span,
    ids: &mut IdGen,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: place.clone(),
            value: MirValue {
                id: ids.next_value(),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(local))),
                ty,
                span,
            },
        },
        span,
    }
}

/// Reconnect exits after alpha-renaming. Normal returns publish mutable copies, optionally
/// assign the result, and join the continuation. Error returns either propagate unchanged or
/// assign the existing error slot and branch to its handler; without a route they become
/// unreachable. This relies on prior effect checking to rule out an unexpected error channel.
fn rewrite_return_into(
    block: &mut MirBlock,
    destination: Option<&MirPlace>,
    continue_id: MirBlockId,
    dest_ty: MirType,
    ids: &mut IdGen,
    mut_writebacks: &[(MirPlace, MirLocalId, MirType)],
    error_route: Option<(&TryRoute, MirType)>,
) {
    match &block.terminator.kind {
        MirTerminatorKind::Return(operand) => {
            // Publish mut-output clones at the return edge, before
            // the result assign, so param writes precede the return-value
            // assign exactly as the uncomposed call ordered them.
            for (place, local, ty) in mut_writebacks {
                block.statements.push(writeback_stmt(
                    place,
                    *local,
                    *ty,
                    block.terminator.span,
                    ids,
                ));
            }
            if let (Some(dest), Some(operand)) = (destination, operand.clone()) {
                block.statements.push(MirStatement {
                    kind: MirStatementKind::Assign {
                        place: dest.clone(),
                        value: MirValue {
                            id: ids.next_value(),
                            kind: MirValueKind::Operand(operand),
                            ty: dest_ty,
                            span: block.terminator.span,
                        },
                    },
                    span: block.terminator.span,
                });
            }
            block.terminator = MirTerminator {
                kind: MirTerminatorKind::Goto(continue_id),
                span: block.terminator.span,
            };
        }
        MirTerminatorKind::ReturnError(operand) => {
            let span = block.terminator.span;
            let Some((route, error_ty)) = error_route else {
                block.terminator = MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span,
                };
                return;
            };
            // The caller returns the error unchanged: the clone keeps its
            // own `ReturnError`, so a constant text stays a constant throw.
            if route.propagates {
                return;
            }
            let operand = operand.clone();
            block.statements.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: route.error_place.clone(),
                    value: MirValue {
                        id: ids.next_value(),
                        kind: MirValueKind::Operand(operand),
                        ty: error_ty,
                        span,
                    },
                },
                span,
            });
            block.terminator = MirTerminator {
                kind: MirTerminatorKind::Goto(route.error_block),
                span,
            };
        }
        _ => {}
    }
}

/// Keep caller destinations/routes outside the callee's renaming map by reconnecting last.
fn remap_and_connect(
    block: &MirBlock,
    alpha: &mut Alpha,
    ids: &mut IdGen,
    destination: Option<&MirPlace>,
    continue_id: MirBlockId,
    dest_ty: MirType,
    mut_writebacks: &[(MirPlace, MirLocalId, MirType)],
    error_route: Option<(&TryRoute, MirType)>,
) -> MirBlock {
    let mut mapped = remap_block(block, alpha, ids);
    rewrite_return_into(
        &mut mapped,
        destination,
        continue_id,
        dest_ty,
        ids,
        mut_writebacks,
        error_route,
    );
    mapped
}

/// Where a failable call site continues, expressed entirely in the caller's namespace.
struct TryRoute {
    /// Existing success continuation; no fresh ordinary-call join is needed.
    ok_block: MirBlockId,
    /// Error destination kept only when the handler cannot be bypassed.
    error_place: MirPlace,
    /// Existing handler or propagation block; may have other incoming edges.
    error_block: MirBlockId,
    /// The error block only returns the error place, so a callee throw can
    /// leave the caller directly.
    propagates: bool,
}

/// Remove an old error block only after all incoming CFG edges have disappeared.
/// Propagated callee errors can bypass it, but another call may still share that block.
fn drop_unreferenced_block(function: &mut MirFunction, target: MirBlockId) {
    let referenced = function.blocks.iter().any(|block| {
        let mut hit = false;
        visit_successors(&block.terminator.kind, |successor| {
            hit |= successor == target
        });
        hit
    });
    if !referenced {
        function.blocks.retain(|block| block.id != target);
    }
}

/// Enumerate explicit CFG edges for the conservative error-block deletion check.
fn visit_successors(kind: &MirTerminatorKind, mut visit: impl FnMut(MirBlockId)) {
    match kind {
        MirTerminatorKind::Goto(block) => visit(*block),
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => {
            visit(*then_block);
            visit(*else_block);
        }
        MirTerminatorKind::Switch { cases, default, .. } => {
            for case in cases {
                visit(case.target);
            }
            visit(*default);
        }
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => {
            visit(*ok_block);
            visit(*error_block);
        }
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Whether `operand` reads exactly `place` (a temp operand names its temp slot).
fn operand_is_place(operand: &MirOperand, place: &MirPlace) -> bool {
    match operand {
        MirOperand::Place(read) => read == place,
        MirOperand::Temp(temp) => {
            place.projections.is_empty() && place.base == MirPlaceBase::Temp(*temp)
        }
        _ => false,
    }
}

/// Recover a `TryCall`'s existing continuations, or `None` for an ordinary/stale call site.
/// Only a statement-free block returning the identical error place can be bypassed: a handler
/// with work to do must remain on the error path.
fn try_route_of(caller: &MirFunction, site: &CallSite) -> Option<TryRoute> {
    if !site.is_try_call {
        return None;
    }
    let MirTerminatorKind::TryCall {
        ok_block,
        error_place,
        error_block,
        ..
    } = &caller.blocks.get(site.block_index)?.terminator.kind
    else {
        return None;
    };
    let propagates = caller
        .blocks
        .iter()
        .find(|block| block.id == *error_block)
        .is_some_and(|block| {
            block.statements.is_empty()
                && matches!(
                    &block.terminator.kind,
                    MirTerminatorKind::ReturnError(operand) if operand_is_place(operand, error_place)
                )
        });
    Some(TryRoute {
        ok_block: *ok_block,
        error_place: error_place.clone(),
        error_block: *error_block,
        propagates,
    })
}

#[cfg(test)]
#[path = "fragment_composition_test.rs"]
mod host_lane_tests;
