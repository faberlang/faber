//! Concrete HIR instance materialization for generic AIR-lane functions.
//!
//! Typechecking retains symbolic templates and records generic-call witnesses in
//! `TypeTable::resolved_generic_calls`. This pass reads that table, typed HIR, and matching
//! lane/interner state, then appends non-generic clones for direct AIR calls with concrete
//! witnesses. Package planners may supply additional roots through `specialize_requested`;
//! package call discovery and cross-module identity remapping live in `radix-program`.
//!
//! Work is driven by syntactic direct calls throughout the module, not entry-point reachability.
//! A worklist also discovers calls in new clones after substituting the enclosing witnesses.
//! The per-invocation key is a template `DefId` plus ordered arena-local witnesses, without
//! structural normalization of index values. Source declarations are retained, but matching
//! call sites can be retargeted to clones or their backward companions even in a template body.
//! Signature/body type rewriting, new item/expression/statement IDs, and lane/backward rows
//! are produced here. Bound definition IDs and source spans are copied, not globally remapped;
//! resolver, presentation, resolved-call rows, and other semantic side tables are not rebuilt.
//!
//! Entry requires coherent, successfully typechecked state, valid arena handles, acyclic type
//! and index references, and available identity space. Missing templates or non-concrete
//! witnesses are skipped without diagnostics; success of this pass alone does not certify an
//! executable call. Reports enumerate only instances created in this invocation, and
//! deduplication is not retained across invocations. Reports also record cloned conversion and
//! operator (`Reduction`/`Scan`/`Sort`) `<via V>` policy slots so post-specialization validators
//! (`numeric_specialize::validate_specialized_conversion_policies` and
//! `numeric_specialize::validate_specialized_operator_policies`) resolve concrete words against
//! the active reader locale pack, rewrite concrete HIR operators/directions, and surface
//! compatibility diagnostics while this pass stays diagnostic-free and locale-agnostic. There is
//! no file/process I/O or rollback of mutations. The semantic coordinator runs this on selected
//! MIR-backed routes before `air_unroll` and `air_purity`, which own concrete control-flow and
//! subset admission. Package callers must likewise run those gates over newly materialized
//! functions before lowering.

use std::collections::VecDeque;

use crate::{
    GenericWitness, IndexExpr, IndexId, RadixLane, RadixLaneMetadata, ResolvedGenericBinding, Type,
    TypeId, TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral,
    HirLocal, HirModule, HirParam, HirStatement, HirTypeParam,
};
use radix_lexer::{Interner, Span, Symbol};

/// Deduplication identity for one template/witness combination within a specialization call.
///
/// Equality uses the witness handles and their order, not cross-arena structural equivalence.
/// Distinct index IDs with equal numeric values therefore remain different keys even within
/// one table. Binding names and inference sources are omitted because callers must supply
/// template parameter order. The key is neither portable nor stable across independent arenas.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AirInstanceKey {
    /// Source generic AIR function in the module being specialized, not an instance definition.
    pub template: DefId,
    /// Concrete witnesses in the template's declared generic-parameter order.
    /// Type and index handles belong to the template module's `TypeTable`. For a well-formed
    /// generic request this vector is nonempty and has one entry per parameter; this public
    /// field does not itself enforce arity, witness sorts, or concreteness.
    pub witnesses: Vec<GenericWitness>,
}

/// Instances created by one specialization invocation, in first-materialization order.
///
/// Repeated requests/calls with equal keys contribute one entry. Empty vectors mean no clone
/// was created, not that all calls were proven non-generic or every request was satisfied.
/// These facts do not certify purity or lowering support; callers must run the later gates.
/// The parallel-vector invariant describes reports returned by this pass, not arbitrary values
/// assembled or modified through the public fields. The report does not own the HIR or arenas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AirSpecializationReport {
    /// Unique created keys, parallel to `instance_defs`; order follows worklist discovery.
    /// A companion call contributes its primal template's key, not a separate companion key.
    pub instances: Vec<AirInstanceKey>,
    /// Each created key paired with its concrete, module-local HIR definition identity.
    /// Keys match `instances` in the same order. These IDs name appended function items, not
    /// their backward companions. Package linking uses the pairs to assign package-owned
    /// synthetic identities; the returned `DefId`s are not already package IDs.
    pub instance_defs: Vec<(AirInstanceKey, DefId)>,
    /// Original-to-cloned expression identities, separately for each materialized body.
    /// Checked materialization omits clones removed by subsequent constant folding.
    pub cloned_expr_ids: Vec<Vec<(HirId, HirId)>>,
    /// Concrete bindings corresponding to each newly cloned body.
    pub cloned_bindings: Vec<Vec<ResolvedGenericBinding>>,
    /// Expression IDs no longer present after numeric-template pruning.
    pub removed_expr_ids: FxHashSet<HirId>,
    /// Fresh expression IDs whose conversion hints originated in policy parameters.
    /// Includes still-symbolic bindings; inspect the rewritten params before validation.
    pub conversion_policy_exprs: Vec<HirId>,
    /// Fresh operator expression IDs and their simultaneous policy substitutions.
    /// Bindings may remain symbolic and require later compatibility validation.
    pub operator_policy_exprs: Vec<(HirId, radix_types::GenericPolicyArg)>,
    /// Spans of compile-time policy dispatches whose concrete witness matched no arm.
    ///
    /// Exhaustiveness checking rejects incomplete dispatches at definition time, so a
    /// non-empty list indicates an invalid specialization request or broken invariant;
    /// callers must surface a structured refusal rather than lowering an untouched dispatch.
    pub unmatched_policy_dispatches: Vec<Span>,
    // Concrete scalar folds share the worklist’s node allocation cursor.
    #[doc(hidden)]
    pub next_hir_id: u32,
}

impl AirSpecializationReport {
    /// Transfer checked control facts to each newly cloned expression identity space.
    /// Missing source facts remain missing; repeated application does not duplicate rows.
    /// Call before execution-oriented rewrites, with the presentation of the same module.
    pub fn transfer_control_destinations(&self, loops: &mut radix_hir::HirLoopPresentation) {
        use radix_hir::{ControlBoundary, ControlDestinations, ControlTargetId};
        let mut present: FxHashSet<_> = loops
            .control_destinations
            .iter()
            .map(|(id, _)| *id)
            .collect();
        for pairs in &self.cloned_expr_ids {
            let ids: FxHashMap<_, _> = pairs.iter().copied().collect();
            let remap = |id: HirId| ids.get(&id).copied().unwrap_or(id);
            let mut added = Vec::new();
            for (owner, fact) in &loops.control_destinations {
                let Some(&new_owner) = ids.get(owner) else {
                    continue;
                };
                if !present.insert(new_owner) {
                    continue;
                }
                let mut fact = fact.clone();
                if let ControlDestinations::Targetable(groups) = &mut fact {
                    for group in groups {
                        group.target_id = match group.target_id {
                            ControlTargetId::Sequential(id, level) => {
                                ControlTargetId::Sequential(remap(id), level)
                            }
                            ControlTargetId::Lane(id) => ControlTargetId::Lane(remap(id)),
                            ControlTargetId::Breakable(id) => ControlTargetId::Breakable(remap(id)),
                        };
                        if let ControlBoundary::Lane(id) = group.boundary {
                            group.boundary = ControlBoundary::Lane(remap(id));
                        }
                    }
                }
                added.push((new_owner, fact));
            }
            loops.control_destinations.extend(added);
        }
        loops
            .control_destinations
            .retain(|(id, _)| !self.removed_expr_ids.contains(id));
    }

    /// Transfer checked tensor dispatch to cloned calls, resolving concrete policy witnesses
    /// only against the providers validated by typechecking.
    pub fn transfer_tensor_edge_policies(
        &self,
        table: &mut crate::TensorEdgePolicyTable,
        hir: &HirModule,
        types: &mut TypeTable,
        interner: &Interner,
        resolver: &crate::Resolver,
        locale: Option<&crate::LocalePack>,
    ) {
        struct ExprTypes(FxHashMap<HirId, TypeId>);
        impl HirVisitor for ExprTypes {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let Some(ty) = expr.ty {
                    self.0.insert(expr.id, ty);
                }
                walk_expr(self, expr);
            }
        }
        let mut exprs = ExprTypes(FxHashMap::default());
        exprs.visit_program(hir);
        for (pairs, bindings) in self.cloned_expr_ids.iter().zip(&self.cloned_bindings) {
            let ids: FxHashMap<_, _> = pairs.iter().copied().collect();
            let index_map: FxHashMap<_, _> = bindings
                .iter()
                .filter_map(|binding| match binding.witness {
                    GenericWitness::Size(index) => Some((binding.name, index)),
                    _ => None,
                })
                .collect();
            for &(old, new) in pairs {
                if table.shifted_expressions.contains(&old) {
                    table.shifted_expressions.insert(new);
                }
                if let Some(mut ctx) = table.shifted_view_expressions.get(&old).copied() {
                    ctx.source_shape = substitute_index(ctx.source_shape, &index_map, types);
                    ctx.shift_expression = ids
                        .get(&ctx.shift_expression)
                        .copied()
                        .unwrap_or(ctx.shift_expression);
                    table.shifted_view_expressions.insert(new, ctx);
                }
                let Some(policy) = table.calls.get(&old).copied() else {
                    continue;
                };
                let policy = match policy {
                    crate::ResolvedTensorEdgePolicy::Deferred { policy_type } => {
                        let Type::Param(param) = types.get(policy_type) else {
                            continue;
                        };
                        let Some(witness) = bindings
                            .iter()
                            .find(|b| b.name == *param)
                            .map(|b| b.witness)
                        else {
                            continue;
                        };
                        let symbol = match witness {
                            GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(
                                symbol,
                            )) => Some(symbol),
                            GenericWitness::Type(_) => None,
                            _ => continue,
                        };
                        let word = symbol.map(|symbol| interner.resolve(symbol));
                        let builtin = match witness {
                            GenericWitness::Type(ty) => types.tensor_edge_policy_kind(ty),
                            _ => word.and_then(|word| {
                                locale
                                    .and_then(|pack| match pack.type_binding_kind(word) {
                                        Some(crate::locale::TypeBindingKind::TensorEdgePolicy(
                                            p,
                                        )) => Some(p),
                                        _ => None,
                                    })
                                    .or_else(|| {
                                        radix_types::BuiltinTensorEdgePolicy::from_latin(word)
                                    })
                            }),
                        };
                        let Some(&result) = exprs.0.get(&new) else {
                            continue;
                        };
                        let mut result = result;
                        while let Type::Alias(_, inner) = types.get(result) {
                            result = *inner;
                        }
                        let Type::Tensor(element, shape) = types.get(result) else {
                            continue;
                        };
                        let rank = match types.get_index(*shape) {
                            IndexExpr::Tuple(dims) => dims.len(),
                            IndexExpr::Infer(_) | IndexExpr::Unspecified => continue,
                            _ => 1,
                        };
                        let mut providers = table.provider_impls.iter().filter(|p| {
                            let identity = match p.policy {
                                crate::ResolvedTensorEdgePolicy::Builtin(p) => builtin == Some(p),
                                crate::ResolvedTensorEdgePolicy::Custom { policy_def, .. } => {
                                    match witness {
                                        GenericWitness::Type(ty) => types.equals(p.policy_type, ty),
                                        _ => {
                                            symbol.and_then(|symbol| resolver.lookup(symbol))
                                                == Some(policy_def)
                                        }
                                    }
                                }
                                _ => false,
                            };
                            identity && p.rank == rank && types.equals(p.element_type, *element)
                        });
                        let Some(provider) = providers.next() else {
                            continue;
                        };
                        let dispatch = provider.policy;
                        if providers.any(|other| other.policy != dispatch) {
                            continue;
                        }
                        dispatch
                    }
                    other => other,
                };
                table.calls.insert(new, policy);
                if let Some(mut ctx) = table.limes_contexts.get(&old).copied() {
                    ctx.source_shape = substitute_index(ctx.source_shape, &index_map, types);
                    ctx.shift_expression = ids
                        .get(&ctx.shift_expression)
                        .copied()
                        .unwrap_or(ctx.shift_expression);
                    table.limes_contexts.insert(new, ctx);
                }
            }
        }
    }

    /// Structured semantic refusals for any concrete policy dispatch that matched no arm.
    pub fn unmatched_policy_dispatch_errors(&self) -> Vec<crate::SemanticError> {
        self.unmatched_policy_dispatches
            .iter()
            .map(|&span| {
                crate::SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                    crate::SemanticErrorKind::OperandTypesInvalid,
                    span,
                )
            })
            .collect()
    }
}

/// A callee-owned generic binding vector requested by a package-level caller.
///
/// Same-module direct calls are discovered from HIR by `specialize`. Package linking discovers
/// namespace calls before namespace rewriting and supplies these extra roots, keeping
/// substitution and subsequent AIR preparation in the callee module. This is not a call-site
/// rewrite request: package callers still arrange their own call retargeting from the report.
#[derive(Debug, Clone)]
pub struct AirSpecializationRequest {
    /// Generic AIR function identity in the HIR module passed to `specialize_requested`.
    /// An absent or non-template identity is silently ignored. A backward-companion request
    /// must name its primal template here; companion-to-primal lookup is only done for calls.
    pub template: DefId,
    /// Complete bindings in declared parameter order, with matching names and witness sorts.
    /// Handles and symbols must already be rehomed into the callee's arenas/interner. Empty or
    /// partial vectors are not valid for a generic template; this API does not fully validate
    /// request length/names. Non-concrete witnesses cause the request to be skipped.
    pub bindings: Vec<ResolvedGenericBinding>,
}

/// Snapshot of a generic AIR declaration before calls and clones mutate the live HIR.
#[derive(Clone)]
struct GenericAirTemplate {
    function: HirFunction,
    span: Span,
    /// Preserve authored visibility and other declaration metadata on each concrete item,
    /// rather than making a public template's instances implicitly private.
    annotations: Vec<radix_hir::HirAnnotation>,
}

/// Direct call identity plus enough source context to recover its generic witness row.
/// Clone ownership disambiguates bodies that intentionally retain template source spans.
#[doc(hidden)]
pub struct GenericCallSite {
    /// Identity of the call expression in the live body (including concrete clones).
    #[doc(hidden)]
    pub call_id: HirId,
    /// Direct path target before retargeting; may be a template's backward companion.
    #[doc(hidden)]
    pub callee: DefId,
    /// Authored generic slots, used only if stronger resolved/inherited evidence is unavailable.
    explicit_args: Vec<TypeId>,
    /// A nested call collected from a concrete clone carries the original
    /// binder row after the enclosing instance's substitutions. This is
    /// needed when the nested call had no authored generic prefix.
    inherited: Option<Vec<ResolvedGenericBinding>>,
    /// `None` means the call belongs to the original module; `Some` points at
    /// the concrete clone whose body must be retargeted without changing the
    /// symbolic source template with the same source spans.
    owner: Option<DefId>,
}

/// Which family of generic top-level functions a specialization pass targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecializationSelector {
    /// Generic AIR-lane functions (specialized before `air_unroll` / `air_purity`).
    AirLane,
    /// Host functions with at least one numeric-family (`float F`, `signed I`, `unsigned U`,
    /// `bits B`) type parameter that are neither kernels nor already on the AIR lane (specialized
    /// in `qualify_for_target` for MIR targets).
    NumericHost,
    /// All non-AIR functions and kernels with at least one numeric-family type parameter
    /// (specialized in `qualify_for_target` for source-language HIR targets).
    NumericAll,
    /// Functions and kernels whose only generic parameters are sizes. Portable package MIR
    /// needs concrete bodies in the owning module without importing a caller's type arena.
    SizeOnly,
}

impl SpecializationSelector {
    fn requires_concrete_sizes(self) -> bool {
        matches!(self, Self::AirLane | Self::SizeOnly)
    }
}

/// Materialize concrete generic AIR instances discovered from direct calls in `hir`.
///
/// Supply one successfully typechecked module and its matching arenas/lane metadata. Resolved
/// generic-call rows provide inferred/defaulted arguments; the explicit-argument fallback is
/// narrower. All syntactic direct calls are considered, including calls in unused functions.
/// Missing or symbolic binding evidence is skipped without returning an error.
///
/// Appends clones, interns substituted types/indices/names as needed, adds AIR/backward metadata,
/// and retargets selected calls. Templates remain present. Returns only this invocation's new
/// instances; calling again does not reuse a persistent instance cache. No diagnostics or I/O
/// are produced. The caller must run concrete unrolling/purity afterward and use this mutation
/// only where specialized HIR is appropriate; the coordinator selects MIR-backed routes.
///
/// This is not an idempotent preparation API. A later invocation starts a fresh cache, and
/// additional package roots may materialize another clone of a previously requested key.
/// Definition/node allocation assumes room above the scanned IDs; backward companion allocation
/// also relies on the caller's correctly seeded lane metadata counter.
///
/// # Panics
///
/// Panics if a visited type/index ID or resolved symbol is out of bounds in the supplied arenas.
/// Type/index edges must be acyclic; substitution does not detect cycles. Identity exhaustion
/// has no diagnostic and can reuse saturated IDs rather than panic.
pub fn specialize(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        &[],
        SpecializationSelector::AirLane,
        false,
        None,
    )
}

/// Materialize concrete instances of numeric-generic non-kernel host functions.
///
/// Selects functions with at least one `float F`, `signed I` or `unsigned U` type parameter that are
/// neither kernels nor already on the AIR lane, names each clone `<name>__<width>`,
/// retargets concrete calls, and removes templates with no remaining non-retargeted call site.
pub fn specialize_numeric_hosts(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        &[],
        SpecializationSelector::NumericHost,
        true,
        None,
    )
}

/// Materialize concrete instances of all numeric-generic functions and kernels.
///
/// Used by source-language HIR targets (`target.is_source_language()`) that emit HIR directly
/// without running the MIR monomorphizer.
pub fn specialize_numeric_all(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        &[],
        SpecializationSelector::NumericAll,
        true,
        None,
    )
}

/// Build the deduplication key for one template/binding pair under `selector`.
///
/// Mirrors the key normalization used internally by [`specialize_requested_with_selector`] so
/// package planners and the semantic pass agree on instance identity, including runtime-sized
/// `magnitudo` parameters on numeric-generic templates.
#[must_use]
pub fn instance_key(
    template: DefId,
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
    selector: SpecializationSelector,
) -> AirInstanceKey {
    let require_concrete_sizes = selector.requires_concrete_sizes();
    AirInstanceKey {
        template,
        witnesses: bindings
            .iter()
            .map(|binding| match binding.witness {
                GenericWitness::Size(index)
                    if !require_concrete_sizes
                        && !concrete_index(index, types, &mut FxHashSet::default()) =>
                {
                    GenericWitness::Size(IndexId(u32::MAX))
                }
                other => other,
            })
            .collect(),
    }
}

fn is_numeric_selector(selector: SpecializationSelector) -> bool {
    matches!(
        selector,
        SpecializationSelector::NumericHost
            | SpecializationSelector::NumericAll
            | SpecializationSelector::SizeOnly
    )
}

/// Materialize local direct-call instances plus additional package-requested instances.
///
/// Has the same state, mutation, and diagnostic policy as `specialize`; an empty `requests`
/// slice is equivalent to that entry point. Requests must contain complete, correctly named
/// and ordered bindings in the callee module's type/index table and interner, as described on
/// `AirSpecializationRequest`. Unknown templates and non-concrete witnesses are skipped, not
/// diagnosed. Package callers must check that required keys occur in the returned report.
///
/// Local calls are queued before requests; both share deduplication and recursively discover
/// calls in new clones. A request has no local call site to retarget: cross-module call rewriting
/// remains the package planner's responsibility. This does not run unrolling or purity checks.
/// Malformed binding lengths/names are not diagnosed: satisfying the request contract is a
/// caller obligation, and a report entry alone does not prove that obligation was met.
///
/// # Panics
///
/// Has the same arena-handle panic conditions and acyclic-reference requirements as `specialize`.
pub fn specialize_requested(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        requests,
        SpecializationSelector::AirLane,
        false,
        None,
    )
}

/// Materialize local direct-call instances plus package-requested instances for `selector`.
///
/// When `selector` is a numeric-generic selector and `remove_unused_templates` is `false`,
/// unreferenced templates remain in `hir` so later cross-module rounds can still instantiate them.
/// Existing concrete clones matching a numeric instance name are reused instead of duplicated.
pub fn specialize_requested_with_selector(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        requests,
        selector,
        remove_unused_templates,
        None,
    )
}

/// Like [`specialize_requested_with_selector`], resolving built-in `via` policy witness
/// words through `locale_pack` when naming a clone, so every reader spelling of one
/// built-in policy yields the same English specialization suffix.
pub fn specialize_requested_with_selector_and_locale(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
    locale_pack: Option<&crate::LocalePack>,
) -> AirSpecializationReport {
    specialize_with_requests(
        hir,
        lanes,
        types,
        interner,
        requests,
        selector,
        remove_unused_templates,
        locale_pack,
    )
}

/// Remove unreferenced numeric-generic templates matching `selector` from `hir`.
///
/// Called by package routes after all cross-module specialization rounds have finished so
/// uninstantiated templates are not emitted to source targets. Templates still referenced by
/// a non-template item (such as a generic kernel) or transitively by a kept template remain.
/// Returns expression identities removed with the templates for presentation pruning.
pub fn remove_unused_numeric_templates_in_module(
    hir: &mut HirModule,
    lanes: &RadixLaneMetadata,
    selector: SpecializationSelector,
) -> FxHashSet<HirId> {
    if !is_numeric_selector(selector) {
        return FxHashSet::default();
    }
    let templates = collect_templates(hir, lanes, selector);
    remove_unused_numeric_templates(hir, &templates)
}

/// Specialize with checked nominal metadata from the same module and type arena.
///
/// Other contracts and limitations are as for [`specialize_requested_with_selector_and_locale`].
#[allow(clippy::too_many_arguments)]
pub fn specialize_checked(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
    locale_pack: Option<&crate::LocalePack>,
    resolver: &crate::scope::Resolver,
) -> AirSpecializationReport {
    specialize_with_requests_impl(
        hir,
        lanes,
        types,
        interner,
        requests,
        selector,
        remove_unused_templates,
        locale_pack,
        Some(resolver),
    )
}

fn specialize_with_requests(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
    locale_pack: Option<&crate::LocalePack>,
) -> AirSpecializationReport {
    specialize_with_requests_impl(
        hir,
        lanes,
        types,
        interner,
        requests,
        selector,
        remove_unused_templates,
        locale_pack,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
/// Worklist cache is local to this invocation; nested calls extend the queue.
fn specialize_with_requests_impl(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
    locale_pack: Option<&crate::LocalePack>,
    resolver: Option<&crate::scope::Resolver>,
) -> AirSpecializationReport {
    let templates = collect_templates(hir, lanes, selector);
    if templates.is_empty() {
        return AirSpecializationReport::default();
    }

    // A declared `@ radix backward` companion of a generic template is called
    // by its own identity; a concrete caller's call to it plans through the
    // template's instance and retargets to that instance's companion.
    let companion_primals = templates
        .keys()
        .filter_map(|template| {
            lanes
                .backward_for(*template)
                .map(|backward| (backward.companion_def_id, *template))
        })
        .collect::<FxHashMap<_, _>>();

    let mut ids = IdAllocator::from_module(hir);
    let mut work = collect_calls(hir)
        .into_iter()
        .map(SpecializationWork::Call)
        .collect::<VecDeque<_>>();
    work.extend(requests.iter().cloned().map(SpecializationWork::Request));
    let mut planned = FxHashMap::<AirInstanceKey, DefId>::default();
    let mut report = AirSpecializationReport::default();

    let require_concrete_sizes = selector.requires_concrete_sizes();
    while let Some(item) = work.pop_front() {
        let (template, template_id, bindings, site) = match item {
            SpecializationWork::Call(site) => {
                let template_id = if templates.contains_key(&site.callee) {
                    site.callee
                } else if let Some(primal) = companion_primals.get(&site.callee) {
                    *primal
                } else {
                    continue;
                };
                let Some(template) = templates.get(&template_id) else {
                    continue;
                };
                let Some(bindings) =
                    binding_vector(&site, template, types, interner, require_concrete_sizes)
                else {
                    continue;
                };
                if !bindings_are_concrete(
                    &template.function.type_params,
                    &bindings,
                    types,
                    require_concrete_sizes,
                ) {
                    continue;
                }
                (template, template_id, bindings, Some(site))
            }
            SpecializationWork::Request(request) => {
                let Some(template) = templates.get(&request.template) else {
                    continue;
                };
                if !bindings_are_concrete(
                    &template.function.type_params,
                    &request.bindings,
                    types,
                    require_concrete_sizes,
                ) {
                    continue;
                }
                (template, request.template, request.bindings, None)
            }
        };
        let key = instance_key(template_id, &bindings, types, selector);
        let instance = if let Some(instance) = planned.get(&key).copied() {
            instance
        } else if is_numeric_selector(selector)
            && let Some(existing) = lanes.numeric_instance(key.template, &key.witnesses)
            && hir.items.iter().any(|item| item.def_id == existing)
        {
            planned.insert(key.clone(), existing);
            report.instances.push(key.clone());
            report.instance_defs.push((key, existing));
            existing
        } else {
            let instance = ids.next_def();
            let (type_map, mut index_map, policy_bindings) =
                binding_maps(&bindings, types, require_concrete_sizes);
            if let Some(resolver) = resolver {
                // Only checked supplies on each bound nominal type participate.
                // Each instance gets its own map, preserving forwarded witness handles.
                for (&name, &ty) in &type_map {
                    let (_, peeled) = types.peel_access_marker(ty);
                    let owner = match types.get(peeled) {
                        Type::Struct(owner) => Some(*owner),
                        Type::Applied(base, _) => match types.get(*base) {
                            Type::Struct(owner) => Some(*owner),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(rows) = owner.and_then(|owner| resolver.assoc_size_supplies(owner))
                    {
                        for row in rows {
                            let spelling = radix_types::spell_assoc_size(
                                interner.resolve(name),
                                interner.resolve(row.name),
                            );
                            if let Some(symbol) = interner.lookup(&spelling)
                                && let Some(witness) =
                                    resolver.resolve_assoc_size(ty, row.name, types)
                            {
                                index_map.insert(symbol, witness);
                            }
                        }
                    }
                }
            }
            let size_values =
                concrete_size_values(&template.function.type_params, &bindings, types);
            let width_values =
                concrete_width_values(&template.function.type_params, &type_map, types);
            let allow_inf_envelope = !template.function.is_kernel;
            let integer_envelopes = integer_param_envelopes(
                &template.function.type_params,
                &type_map,
                types,
                allow_inf_envelope,
            );
            let mut function = template.function.clone();
            if require_concrete_sizes {
                function.type_params.clear();
            } else {
                function.type_params.retain(|param| {
                    param.kind == radix_syntax::GenericParamKind::Size
                        && !index_map.contains_key(&param.name)
                });
            }
            // Clearing the substituted binders makes this clone eligible for the concrete-only
            // unroll and purity gates, while retaining runtime-sized `magnitudo` parameters so
            // HIR targets preserve size-generic signatures.
            let mut source_expr_ids = FxHashMap::default();
            substitute_function(
                &mut function,
                &type_map,
                &index_map,
                &policy_bindings,
                &size_values,
                &width_values,
                &integer_envelopes,
                allow_inf_envelope,
                types,
                interner,
                &mut ids,
                &mut report.conversion_policy_exprs,
                &mut report.operator_policy_exprs,
                &mut report.unmatched_policy_dispatches,
                &mut source_expr_ids,
            );
            let expr_id_pairs: Vec<(HirId, HirId)> = source_expr_ids
                .iter()
                .map(|(&fresh, &source)| (source, fresh))
                .collect();
            remap_control_target_ids(&mut function, &expr_id_pairs);
            report.cloned_bindings.push(bindings.clone());
            report.cloned_expr_ids.push(expr_id_pairs);
            if is_numeric_selector(selector) {
                function.name = unique_numeric_instance_name(
                    template.function.name,
                    &bindings,
                    hir,
                    types,
                    interner,
                    locale_pack,
                );
            }
            let item = HirItem {
                annotations: template.annotations.clone(),
                id: ids.next_hir(),
                def_id: instance,
                span: template.span,
                kind: HirItemKind::Function(Box::new(function.clone())),
            };
            hir.items.push(item);
            if is_numeric_selector(selector) {
                lanes.insert_numeric_instance(key.template, key.witnesses.clone(), instance);
            }
            if selector == SpecializationSelector::AirLane {
                lanes.insert(instance, RadixLane::Air);
                if let Some(backward) = lanes.backward_for(template_id).cloned() {
                    // INVALID asks the metadata allocator for a fresh companion identity;
                    // copying the template's companion ID would alias distinct instances.
                    lanes.insert_backward(
                        instance,
                        crate::RadixBackward {
                            companion_name: backward.companion_name,
                            companion_def_id: radix_hir::DefId::INVALID,
                            selected_params: backward.selected_params.clone(),
                            forward_saved: backward.forward_saved.map(|saved| {
                                crate::radix_lane::RadixForwardSaved {
                                    companion_name: saved.companion_name,
                                    companion_def_id: radix_hir::DefId::INVALID,
                                    saves_def_id: radix_hir::DefId::INVALID,
                                    saves_type: saved.saves_type,
                                }
                            }),
                        },
                    );
                }
            }
            let nested = collect_function_calls(
                &function,
                instance,
                &source_expr_ids,
                &type_map,
                &index_map,
                &policy_bindings,
                types,
                interner,
            );
            work.extend(nested.into_iter().map(SpecializationWork::Call));
            // Publish the key before nested calls are processed. A recursive call with
            // the same witnesses must reuse this clone rather than make another one.
            planned.insert(key.clone(), instance);
            report.instances.push(key.clone());
            report.instance_defs.push((key, instance));
            instance
        };

        if let Some(site) = site {
            let target = if site.callee == template_id {
                instance
            } else {
                // The call names the template's companion: it runs the
                // instance's companion.
                lanes
                    .backward_for(instance)
                    .map_or(instance, |backward| backward.companion_def_id)
            };
            retarget_call(hir, site.callee, target, site.call_id, site.owner);
        }
    }

    if is_numeric_selector(selector) && remove_unused_templates {
        report.removed_expr_ids = remove_unused_numeric_templates(hir, &templates);
    }

    report.next_hir_id = ids.next_hir_id;
    report
}

/// A discovered local call needs retargeting; an external request only needs materialization.
enum SpecializationWork {
    /// A syntactic call, retaining its owner/span so the accepted instance can replace it.
    Call(GenericCallSite),
    /// A callee-owned materialization root without a corresponding local rewrite site.
    Request(AirSpecializationRequest),
}

/// Whether all generic binders of this function are sizes, with at least one binder.
pub fn has_only_size_params(function: &radix_hir::HirFunction) -> bool {
    !function.type_params.is_empty()
        && function
            .type_params
            .iter()
            .all(|param| param.kind == radix_syntax::GenericParamKind::Size)
}

/// Kernels normally retain their numeric parameters for MIR monomorphization. A width
/// member needs a concrete HIR witness before lowering, so specialize those kernels earlier.
fn kernel_has_width_constant(function: &HirFunction) -> bool {
    struct Finder {
        params: FxHashSet<DefId>,
        found: bool,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Field(base, _) = &expr.kind
                && let HirExpressionKind::Path(id) = base.kind
                && self.params.contains(&id)
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        params: function
            .type_params
            .iter()
            .filter(|p| p.constraint.numeric_family().is_some())
            .map(|p| p.def_id)
            .collect(),
        found: false,
    };
    finder.visit_function(function);
    finder.found
}

/// Copy generic top-level functions matching `selector`, preserving authored annotations.
fn collect_templates(
    hir: &HirModule,
    lanes: &RadixLaneMetadata,
    selector: SpecializationSelector,
) -> FxHashMap<DefId, GenericAirTemplate> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            let matches = match selector {
                SpecializationSelector::AirLane => {
                    lanes.lane_for(item.def_id) == Some(RadixLane::Air)
                        && !function.type_params.is_empty()
                }
                SpecializationSelector::NumericHost => {
                    lanes.lane_for(item.def_id) != Some(RadixLane::Air)
                        && (!function.is_kernel
                            || kernel_has_width_constant(function)
                            || function
                                .type_params
                                .iter()
                                .any(|param| param.kind == radix_syntax::GenericParamKind::Policy))
                        && function.type_params.iter().any(|param| {
                            param.constraint.numeric_family().is_some()
                                || param.kind == radix_syntax::GenericParamKind::Policy
                        })
                }
                SpecializationSelector::SizeOnly => {
                    lanes.lane_for(item.def_id) != Some(RadixLane::Air)
                        && has_only_size_params(function)
                }
                SpecializationSelector::NumericAll => {
                    lanes.lane_for(item.def_id) != Some(RadixLane::Air)
                        && function.type_params.iter().any(|param| {
                            param.constraint.numeric_family().is_some()
                                || param.kind == radix_syntax::GenericParamKind::Policy
                        })
                }
            };
            matches.then(|| {
                (
                    item.def_id,
                    GenericAirTemplate {
                        function: (**function).clone(),
                        span: item.span,
                        annotations: item.annotations.clone(),
                    },
                )
            })
        })
        .collect()
}

/// English spelling of a built-in `via` policy for a generated specialization name.
///
/// Downstream names use one English spelling per built-in policy, whichever reader
/// pack spelled the word, so `sum`/`summa` and `asc`/`ascendens` never name two clones.
/// Authored scoped-domain members that are not built-in policies return `None`.
fn specialization_policy_word(
    word: &str,
    locale_pack: Option<&crate::LocalePack>,
) -> Option<&'static str> {
    use radix_lexer::KeywordId as Key;
    // Typechecking already canonicalizes some witnesses to Latin keys; a reader
    // spelling resolves through the pack, and a canonical key resolves directly.
    let key = locale_pack
        .and_then(|pack| {
            pack.keyword_latin_key(word)
                .or_else(|| pack.type_latin_key(word))
        })
        .unwrap_or(word);
    // Tensor-edge policies are type spellings, not keywords, so they resolve
    // through the type registry rather than `KeywordId`.
    if let Some(policy) = radix_types::BuiltinTensorEdgePolicy::from_latin(key) {
        return Some(match policy {
            radix_types::BuiltinTensorEdgePolicy::Clamp => "clamp",
            radix_types::BuiltinTensorEdgePolicy::Reflect => "reflect",
            radix_types::BuiltinTensorEdgePolicy::Wrap => "wrap",
        });
    }
    Some(match Key::from_canonical_key(key)? {
        Key::Summa => "sum",
        Key::Factum => "product",
        Key::Maxima => "max",
        Key::Minima => "min",
        Key::Omnia => "all",
        Key::Quilibet => "any",
        Key::Numeratio => "count",
        Key::Argmaxima => "argmax",
        Key::Argminima => "argmin",
        Key::Prima => "first",
        Key::Ascendens => "asc",
        Key::Descendens => "desc",
        Key::Inferior => "lower",
        Key::Superior => "upper",
        Key::Le => "le",
        Key::Be => "be",
        Key::Hex => "hex",
        Key::Bin => "bin",
        Key::Oct => "oct",
        Key::Code => "code",
        Key::Floor => "floor",
        Key::Ceil => "ceil",
        Key::Trunc => "trunc",
        Key::HalfEven => "half_even",
        Key::Interleaved => "interleaved",
        Key::Half => "half",
        Key::Full => "full",
        Key::Causal => "causal",
        _ => return None,
    })
}

/// Intern `<name>__<width>` (one suffix per binding, e.g. `<name>__f32__i32`) for a concrete
/// numeric-generic clone. A built-in `via` policy suffix is its English spelling.
fn numeric_instance_name(
    template_name: Symbol,
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::LocalePack>,
) -> Symbol {
    let base = interner.resolve(template_name).to_owned();
    let suffixes = bindings
        .iter()
        .filter_map(|binding| match binding.witness {
            GenericWitness::Type(ty) => Some(match types.get(ty) {
                Type::Pages { count } => match types.get_index(*count) {
                    radix_types::IndexExpr::Literal(n) => format!("p{n}"),
                    _ => format!("t{}", ty.0),
                },
                Type::Bits(width) => width.faber_marker().into_owned(),
                _ => radix_types::effective_width(types, ty).map_or_else(
                    || format!("t{}", ty.0),
                    |w| match w {
                        radix_types::NumericWidth::DecimalBits(fmt) => {
                            format!("dec_{}_{}", fmt.bits(), fmt.scale())
                        }
                        radix_types::NumericWidth::FloatBits(fmt) => format!(
                            "flt_{}_{}_{}",
                            fmt.sign_bits(),
                            fmt.exp_bits(),
                            fmt.mant_bits()
                        ),
                        _ => w.faber_marker().into_owned(),
                    },
                ),
            }),
            GenericWitness::Size(index) => concrete_size_value(index, types).map(|v| v.to_string()),
            GenericWitness::Policy(
                radix_types::GenericPolicyArg::Policy(sym)
                | radix_types::GenericPolicyArg::Param(sym),
            ) => Some(
                specialization_policy_word(interner.resolve(sym), locale_pack)
                    .map_or_else(|| interner.resolve(sym).to_owned(), str::to_owned),
            ),
            // An unsolved hole is never specializable; the suffix is defensive.
            GenericWitness::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                Some("via_hole".to_owned())
            }
        })
        .collect::<Vec<_>>()
        .join("__");
    interner.intern(&format!("{base}__{suffixes}"))
}

/// Choose a collision-free symbol for a newly cloned numeric-generic instance.
///
/// Prefers the canonical `<name>__<width>` spelling; if an authored top-level function already
/// occupies that name, disambiguates with `<name>__<width>__1`, `__2`, ... so generated clones
/// never collide with or alias unrelated authored declarations.
fn unique_numeric_instance_name(
    template_name: Symbol,
    bindings: &[ResolvedGenericBinding],
    hir: &HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::LocalePack>,
) -> Symbol {
    let base_sym = numeric_instance_name(template_name, bindings, types, interner, locale_pack);
    let existing_names: FxHashSet<Symbol> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(func.name),
            _ => None,
        })
        .collect();
    if !existing_names.contains(&base_sym) {
        return base_sym;
    }
    let base = interner.resolve(base_sym).to_owned();
    let mut disambiguator: u32 = 1;
    loop {
        let candidate = interner.intern(&format!("{base}__{disambiguator}"));
        if !existing_names.contains(&candidate) {
            return candidate;
        }
        disambiguator = disambiguator.saturating_add(1);
    }
}

/// Remove numeric-generic templates that have no remaining non-retargeted call site
/// reachable from the entry block or any non-template item.
fn remove_unused_numeric_templates(
    hir: &mut HirModule,
    templates: &FxHashMap<DefId, GenericAirTemplate>,
) -> FxHashSet<HirId> {
    struct CalleeCollector(FxHashSet<DefId>);
    impl HirVisitor for CalleeCollector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(def_id) = callee.kind
            {
                self.0.insert(def_id);
            }
            walk_expr(self, expr);
        }
    }

    let mut kept = FxHashSet::default();
    let mut worklist = Vec::new();
    if let Some(entry) = &hir.entry {
        let mut collector = CalleeCollector(FxHashSet::default());
        collector.visit_block(entry);
        for callee in collector.0 {
            if templates.contains_key(&callee) && kept.insert(callee) {
                worklist.push(callee);
            }
        }
    }

    let mut template_edges: FxHashMap<DefId, FxHashSet<DefId>> = FxHashMap::default();
    for item in &hir.items {
        let mut collector = CalleeCollector(FxHashSet::default());
        collector.visit_item(item);
        if templates.contains_key(&item.def_id) {
            template_edges.insert(item.def_id, collector.0);
        } else {
            for callee in collector.0 {
                if templates.contains_key(&callee) && kept.insert(callee) {
                    worklist.push(callee);
                }
            }
        }
    }

    while let Some(template_id) = worklist.pop() {
        if let Some(callees) = template_edges.get(&template_id) {
            for &callee in callees {
                if templates.contains_key(&callee) && kept.insert(callee) {
                    worklist.push(callee);
                }
            }
        }
    }

    struct Removed(FxHashSet<HirId>);
    impl HirVisitor for Removed {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0.insert(expr.id);
            walk_expr(self, expr);
        }
    }
    let mut removed = Removed(FxHashSet::default());
    hir.items.retain(|item| {
        let keep = !templates.contains_key(&item.def_id) || kept.contains(&item.def_id);
        if !keep {
            removed.visit_item(item);
        }
        keep
    });
    let mut live = Removed(FxHashSet::default());
    live.visit_program(hir);
    removed.0.retain(|id| !live.0.contains(id));
    removed.0
}

/// Collect syntactic direct calls across the module, without call-graph reachability filtering.
#[doc(hidden)]
pub fn collect_calls(hir: &HirModule) -> Vec<GenericCallSite> {
    let mut collector = CallCollector::default();
    collector.visit_program(hir);
    collector.calls
}

/// Discover nested instance calls and substitute the enclosing witnesses into their binder rows.
/// Only the function body is scanned here; `owner` confines later retargeting to this clone.
fn collect_function_calls(
    function: &HirFunction,
    owner: DefId,
    source_expr_ids: &FxHashMap<HirId, HirId>,
    type_map: &FxHashMap<Symbol, TypeId>,
    index_map: &FxHashMap<Symbol, IndexId>,
    policy_bindings: &[(Symbol, radix_types::GenericPolicyArg)],
    types: &mut TypeTable,
    interner: &mut Interner,
) -> Vec<GenericCallSite> {
    let mut collector = CallCollector::default();
    if let Some(body) = &function.body {
        collector.visit_block(body);
    }
    for site in &mut collector.calls {
        site.owner = Some(owner);
        site.inherited = inherited_bindings(
            site,
            source_expr_ids,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        );
    }
    collector.calls
}

/// Traversal-order call collector; indirect callees and methods are not specialization roots.
#[derive(Default)]
#[doc(hidden)]
pub struct CallCollector {
    #[doc(hidden)]
    pub calls: Vec<GenericCallSite>,
}

impl HirVisitor for CallCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, explicit_args, _, _) = &expr.kind
            && let HirExpressionKind::Path(def_id) = callee.kind
        {
            self.calls.push(GenericCallSite {
                call_id: expr.id,
                callee: def_id,
                explicit_args: explicit_args.clone(),
                inherited: None,
                owner: None,
            });
        }
        walk_expr(self, expr);
    }
}

/// Prefer inherited concrete bindings, then matching resolved rows, then explicit fallback.
/// Resolved vectors must match parameter count, names, sorts, and concreteness. Explicit
/// fallback vectors still need the caller's concreteness check before materialization.
/// `None` leaves the call untouched; it is not itself an unresolved-call diagnostic.
fn binding_vector(
    site: &GenericCallSite,
    template: &GenericAirTemplate,
    types: &TypeTable,
    interner: &Interner,
    require_concrete_sizes: bool,
) -> Option<Vec<ResolvedGenericBinding>> {
    let params = &template.function.type_params;
    if let Some(bindings) = &site.inherited
        && bindings.len() == params.len()
        && bindings
            .iter()
            .zip(params)
            .all(|(binding, param)| binding.name == param.name)
        && bindings_have_declared_sorts(bindings, params)
        && bindings_are_concrete(params, bindings, types, require_concrete_sizes)
    {
        return Some(bindings.clone());
    }
    let mut candidates = Vec::new();
    // Resolved vectors are authoritative for inferred and defaulted slots. Legacy rows
    // without callee identity remain eligible by call id; an explicit conflicting identity
    // is never used as evidence for this call.
    for row in &types.resolved_generic_calls {
        if row.callee.is_some_and(|callee| callee != site.callee)
            || row.call_id != Some(site.call_id)
        {
            continue;
        }
        if row.bindings.len() == params.len()
            && row
                .bindings
                .iter()
                .zip(params)
                .all(|(binding, param)| binding.name == param.name)
        {
            candidates.push(row.clone());
        }
    }
    // Recorded row order resolves ties. The lexicographic source-rank vector prefers
    // Explicit to Inferred to Defaulted evidence, without comparing witness values.
    candidates.sort_by_key(|row| {
        row.bindings
            .iter()
            .map(|binding| binding.source as u8)
            .collect::<Vec<_>>()
    });
    if let Some(row) = candidates.into_iter().find(|row| {
        bindings_have_declared_sorts(&row.bindings, params)
            && bindings_are_concrete(params, &row.bindings, types, require_concrete_sizes)
    }) {
        return Some(row.bindings);
    }

    explicit_binding_vector(params, &site.explicit_args, types, interner)
}

/// Recover a nested call's original row by callee and template expression id, then substitute it.
/// `None` means no matching row; the later binding lookup may still use explicit arguments.
fn inherited_bindings(
    site: &GenericCallSite,
    source_expr_ids: &FxHashMap<HirId, HirId>,
    type_map: &FxHashMap<Symbol, TypeId>,
    index_map: &FxHashMap<Symbol, IndexId>,
    policy_bindings: &[(Symbol, radix_types::GenericPolicyArg)],
    types: &mut TypeTable,
    interner: &mut Interner,
) -> Option<Vec<ResolvedGenericBinding>> {
    let source_id = *source_expr_ids.get(&site.call_id)?;
    let bindings = types
        .resolved_generic_calls
        .iter()
        .find(|row| row.callee == Some(site.callee) && row.call_id == Some(source_id))
        .map(|row| row.bindings.clone())?;
    Some(
        bindings
            .iter()
            .map(|binding| ResolvedGenericBinding {
                name: binding.name,
                source: binding.source,
                witness: match binding.witness {
                    GenericWitness::Type(ty) => GenericWitness::Type(substitute_type(
                        ty,
                        type_map,
                        index_map,
                        policy_bindings,
                        types,
                        interner,
                    )),
                    GenericWitness::Size(index) => {
                        GenericWitness::Size(substitute_index(index, index_map, types))
                    }
                    GenericWitness::Policy(policy) => {
                        GenericWitness::Policy(policy.substitute_bindings(policy_bindings))
                    }
                },
            })
            .collect(),
    )
}

/// Compatibility fallback for all-type or all-size explicit argument vectors.
/// Empty, mixed-sort, partial, or unrepresentable size vectors return `None`; defaults and
/// inference require resolved-call evidence rather than being reconstructed here.
fn explicit_binding_vector(
    params: &[HirTypeParam],
    explicit_args: &[TypeId],
    types: &TypeTable,
    interner: &Interner,
) -> Option<Vec<ResolvedGenericBinding>> {
    if explicit_args.is_empty() {
        return None;
    }
    let size_only = params
        .iter()
        .all(|param| param.kind == radix_syntax::GenericParamKind::Size);
    if size_only {
        if explicit_args.len() != params.len() {
            return None;
        }
        return params
            .iter()
            .zip(explicit_args)
            .map(|(param, ty)| {
                Some(ResolvedGenericBinding {
                    name: param.name,
                    source: radix_types::GenericBindingSource::Explicit,
                    witness: GenericWitness::Size(explicit_size_index(*ty, types, interner)?),
                })
            })
            .collect();
    }

    let typus_count = params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Type)
        .count();
    if explicit_args.len() != typus_count
        || params
            .iter()
            .any(|param| param.kind != radix_syntax::GenericParamKind::Type)
    {
        return None;
    }
    Some(
        params
            .iter()
            .zip(explicit_args.iter().copied())
            .map(|(param, ty)| ResolvedGenericBinding {
                name: param.name,
                source: radix_types::GenericBindingSource::Explicit,
                witness: GenericWitness::Type(ty),
            })
            .collect(),
    )
}

/// Decode a legacy natural-size spelling stored as `Type::Param` into an existing index ID.
/// Names/shapes and a literal not already in the index arena yield `None`; no arena is mutated.
fn explicit_size_index(ty: TypeId, types: &TypeTable, interner: &Interner) -> Option<IndexId> {
    let Type::Param(symbol) = types.get(ty) else {
        return None;
    };
    // Old-artifact fallback: only a natural size has a literal witness here;
    // a shape or a name stays fail-closed.
    let radix_types::ExplicitSize::Natural(value) =
        radix_types::parse_explicit_size(interner.resolve(*symbol))?
    else {
        return None;
    };
    find_or_intern_literal(value, types)
}

/// Find a literal already present in the index arena, choosing the first matching ordinal.
///
/// Explicit fallback planning supports artifacts without resolved-call rows. Their type table
/// is immutable here, so the historical name does not imply interning: a missing value returns
/// `None` rather than minting a new index or emitting a diagnostic.
fn find_or_intern_literal(value: u64, types: &TypeTable) -> Option<IndexId> {
    (0..types.index_count())
        .filter_map(|ordinal| u32::try_from(ordinal).ok().map(IndexId))
        .find(|id| matches!(types.get_index(*id), IndexExpr::Literal(found) if *found == value))
}

/// Check witness sorts for zipped slots only; callers must separately establish arity/names.
fn bindings_have_declared_sorts(
    bindings: &[ResolvedGenericBinding],
    params: &[HirTypeParam],
) -> bool {
    bindings.iter().zip(params).all(|(binding, param)| {
        matches!(
            (param.kind, binding.witness),
            (
                radix_syntax::GenericParamKind::Type,
                GenericWitness::Type(_)
            ) | (
                radix_syntax::GenericParamKind::Size,
                GenericWitness::Size(_)
            ) | (
                radix_syntax::GenericParamKind::Policy,
                GenericWitness::Policy(_)
            )
        )
    })
}

/// Require compatible sorts and witnesses without unresolved type/index/policy structure.
/// This helper does not enforce binding length or names. Nominal type definitions are opaque,
/// and recovery `Type::Error` is not considered unresolved: this is not a type-validity proof.
fn bindings_are_concrete(
    params: &[HirTypeParam],
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
    require_concrete_sizes: bool,
) -> bool {
    bindings_have_declared_sorts(bindings, params)
        && bindings.iter().all(|binding| match binding.witness {
            GenericWitness::Type(ty) => !contains_unresolved_type(
                ty,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            ),
            GenericWitness::Size(index) => {
                !require_concrete_sizes || concrete_index(index, types, &mut FxHashSet::default())
            }
            GenericWitness::Policy(policy) => {
                matches!(policy, radix_types::GenericPolicyArg::Policy(_))
            }
        })
}

fn index_is_specializable(
    index: IndexId,
    types: &TypeTable,
    seen: &mut FxHashSet<IndexId>,
    require_concrete_sizes: bool,
) -> bool {
    if require_concrete_sizes {
        return concrete_index(index, types, seen);
    }
    if !seen.insert(index) {
        return false;
    }
    let ok = match types.get_index(index) {
        IndexExpr::Literal(_) | IndexExpr::Runtime(_) => true,
        IndexExpr::Tuple(dims) => dims
            .iter()
            .all(|dim| index_is_specializable(*dim, types, seen, false)),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_is_specializable(*base, types, seen, false)
        }
        IndexExpr::Divide { numerator, .. } => {
            index_is_specializable(*numerator, types, seen, false)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_is_specializable(*lhs, types, seen, false)
                && index_is_specializable(*rhs, types, seen, false)
        }
        IndexExpr::LengthRange { .. } => true,
        IndexExpr::Param(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    };
    seen.remove(&index);
    ok
}

/// Recognize literal/evaluable dimensions and tuples thereof, refusing symbolic/runtime indices.
/// `seen` tracks the current recursion path, so repeated handles in separate tuple axes are
/// accepted while cycles are rejected. Affine/divide terms delegate evaluation and require a
/// known value without an evaluation error; their child edges bypass `seen`.
#[doc(hidden)]
pub fn concrete_index(index: IndexId, types: &TypeTable, seen: &mut FxHashSet<IndexId>) -> bool {
    if !seen.insert(index) {
        return false;
    }
    let concrete = match types.get_index(index) {
        IndexExpr::Literal(_) => true,
        IndexExpr::Tuple(dims) => dims.iter().all(|dim| concrete_index(*dim, types, seen)),
        IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => {
            radix_types::evaluate_index_dimension(index, types).is_ok_and(|value| value.is_some())
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    };
    seen.remove(&index);
    concrete
}

/// Search structural type children for holes/parameters and non-concrete capacity/shape indices.
/// Repeated type IDs terminate traversal as already inspected, unlike index concreteness.
/// Struct/enum/interface bodies are not expanded; interval step indices are not examined here.
fn contains_unresolved_type(
    type_id: TypeId,
    types: &TypeTable,
    seen: &mut FxHashSet<TypeId>,
    require_concrete_sizes: bool,
) -> bool {
    if !seen.insert(type_id) {
        return false;
    }
    match types.get(type_id) {
        Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
        Type::Rational
        | Type::Primitive(_)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::TensorEdgePolicy(_)
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::SizedNumeric(_, _)
        | Type::Error => false,
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn space_unresolved(
                space: &radix_types::SpaceRef,
                types: &TypeTable,
                seen: &mut FxHashSet<TypeId>,
                require_concrete_sizes: bool,
            ) -> bool {
                match space {
                    radix_types::SpaceRef::Named(_) => false,
                    radix_types::SpaceRef::Apply { .. } | radix_types::SpaceRef::Binder { .. } => {
                        true
                    }
                    radix_types::SpaceRef::Specialize { base, args } => {
                        space_unresolved(base, types, seen, require_concrete_sizes)
                            || args.iter().any(|arg| match arg {
                                radix_types::AppliedArg::Type(ty) => contains_unresolved_type(
                                    *ty,
                                    types,
                                    seen,
                                    require_concrete_sizes,
                                ),
                                radix_types::AppliedArg::Size(size) => !index_is_specializable(
                                    *size,
                                    types,
                                    &mut FxHashSet::default(),
                                    require_concrete_sizes,
                                ),
                                radix_types::AppliedArg::Policy(policy) => matches!(
                                    policy,
                                    radix_types::GenericPolicyArg::Param(_)
                                        | radix_types::GenericPolicyArg::Infer(_)
                                ),
                            })
                    }
                    radix_types::SpaceRef::Refine { base, .. } => {
                        space_unresolved(base, types, seen, require_concrete_sizes)
                    }
                    radix_types::SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | radix_types::SpaceRef::Binary { left, right, .. }
                    | radix_types::SpaceRef::Relation { left, right } => {
                        space_unresolved(left, types, seen, require_concrete_sizes)
                            || space_unresolved(right, types, seen, require_concrete_sizes)
                    }
                }
            }
            space_unresolved(space, types, seen, require_concrete_sizes)
                || matches!(types.get(type_id), Type::Field { element, .. } if contains_unresolved_type(*element, types, seen, require_concrete_sizes))
        }
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner) => {
            contains_unresolved_type(*inner, types, seen, require_concrete_sizes)
        }
        Type::RangedArray { element, .. } => {
            contains_unresolved_type(*element, types, seen, require_concrete_sizes)
        }
        Type::Heap {
            element, capacity, ..
        } => {
            contains_unresolved_type(*element, types, seen, require_concrete_sizes)
                || capacity.is_some_and(|capacity| {
                    !index_is_specializable(
                        capacity,
                        types,
                        &mut FxHashSet::default(),
                        require_concrete_sizes,
                    )
                })
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            contains_unresolved_type(*element, types, seen, require_concrete_sizes)
                || !index_is_specializable(
                    *capacity,
                    types,
                    &mut FxHashSet::default(),
                    require_concrete_sizes,
                )
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => !index_is_specializable(
            *capacity,
            types,
            &mut FxHashSet::default(),
            require_concrete_sizes,
        ),
        Type::SymbolicFloat { sign, exp, mant } => {
            !index_is_specializable(
                *sign,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            ) || !index_is_specializable(
                *exp,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            ) || !index_is_specializable(
                *mant,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            )
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => !index_is_specializable(
            *width,
            types,
            &mut FxHashSet::default(),
            require_concrete_sizes,
        ),
        Type::SymbolicDecimal { width, scale } => {
            !index_is_specializable(
                *width,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            ) || !index_is_specializable(
                *scale,
                types,
                &mut FxHashSet::default(),
                require_concrete_sizes,
            )
        }
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => {
            contains_unresolved_type(*key, types, seen, require_concrete_sizes)
                || contains_unresolved_type(*value, types, seen, require_concrete_sizes)
        }
        Type::Record(fields) => fields
            .values()
            .any(|ty| contains_unresolved_type(*ty, types, seen, require_concrete_sizes)),
        Type::Tensor(element, shape)
        | Type::Vector(element, shape)
        | Type::Matrix(element, shape)
        | Type::Sparse(element, shape) => {
            contains_unresolved_type(*element, types, seen, require_concrete_sizes)
                || !index_is_specializable(
                    *shape,
                    types,
                    &mut FxHashSet::default(),
                    require_concrete_sizes,
                )
        }
        Type::Ref(_, inner) | Type::Alias(_, inner) => {
            contains_unresolved_type(*inner, types, seen, require_concrete_sizes)
        }
        Type::Func(sig) => {
            sig.params.iter().any(|param| {
                contains_unresolved_type(param.ty, types, seen, require_concrete_sizes)
            }) || contains_unresolved_type(sig.ret, types, seen, require_concrete_sizes)
                || sig.err.is_some_and(|ty| {
                    contains_unresolved_type(ty, types, seen, require_concrete_sizes)
                })
        }
        Type::Applied(base, args) => {
            contains_unresolved_type(*base, types, seen, require_concrete_sizes)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(ty) => {
                        contains_unresolved_type(*ty, types, seen, require_concrete_sizes)
                    }
                    radix_types::AppliedArg::Size(index) => !index_is_specializable(
                        *index,
                        types,
                        &mut FxHashSet::default(),
                        require_concrete_sizes,
                    ),
                    radix_types::AppliedArg::Policy(policy) => {
                        matches!(
                            policy,
                            radix_types::GenericPolicyArg::Param(_)
                                | radix_types::GenericPolicyArg::Infer(_)
                        )
                    }
                })
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => members
            .iter()
            .any(|ty| contains_unresolved_type(*ty, types, seen, require_concrete_sizes)),
    }
}

/// Split the ordered vector into symbol-keyed type, size, and simultaneous policy substitutions.
/// Duplicate names overwrite earlier entries, so well-formed parameter binding names are required.
type BindingMaps = (
    FxHashMap<Symbol, TypeId>,
    FxHashMap<Symbol, IndexId>,
    Vec<(Symbol, radix_types::GenericPolicyArg)>,
);

fn binding_maps(
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
    require_concrete_sizes: bool,
) -> BindingMaps {
    let mut type_map = FxHashMap::default();
    let mut index_map = FxHashMap::default();
    let mut policy_bindings = Vec::new();
    for binding in bindings {
        match binding.witness {
            GenericWitness::Type(ty) => {
                type_map.insert(binding.name, ty);
            }
            GenericWitness::Size(index) => {
                if require_concrete_sizes || concrete_index(index, types, &mut FxHashSet::default())
                {
                    index_map.insert(binding.name, index);
                }
            }
            GenericWitness::Policy(policy) => {
                policy_bindings.push((binding.name, policy));
            }
        }
    }
    (type_map, index_map, policy_bindings)
}

/// Substitute the callable signature, then rewrite supported body type slots and HIR identities.
/// Generic parameters have already been cleared. Parameter/local `DefId`s and spans are retained;
/// this is not definition rebinding or a rerun of typechecking and its semantic side tables.
/// Compile-time integer value of a concrete `magnitudo` binding, when the witness
/// is a single evaluable dimension (not a whole-shape tuple). `None` leaves the
/// reference untouched, so symbolic or shape witnesses keep today's behavior.
fn concrete_size_value(index: IndexId, types: &TypeTable) -> Option<u64> {
    match radix_types::evaluate_index_dimension(index, types) {
        Ok(Some(value)) => Some(value),
        _ => None,
    }
}

/// Compile-time integer value of every `magnitudo` parameter of the template,
/// keyed by the parameter's own `DefId` — the identity a body's `Path` uses to
/// read the size as a value.
///
/// Only single evaluable dimensions are listed. A whole-shape witness
/// (`magnitudo Figura`) is not one integer, and an unevaluable witness never
/// reaches instance substitution.
fn concrete_size_values(
    params: &[HirTypeParam],
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
) -> FxHashMap<DefId, u64> {
    let mut values = FxHashMap::default();
    for param in params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
    {
        let Some(binding) = bindings.iter().find(|binding| binding.name == param.name) else {
            continue;
        };
        if let GenericWitness::Size(index) = binding.witness
            && let Some(value) = concrete_size_value(index, types)
        {
            values.insert(param.def_id, value);
        }
    }
    values
}

/// Concrete numeric witnesses keyed by the template parameter's identity.
fn concrete_width_values(
    params: &[HirTypeParam],
    type_map: &FxHashMap<Symbol, TypeId>,
    types: &TypeTable,
) -> FxHashMap<DefId, radix_types::NumericWidth> {
    params
        .iter()
        .filter(|param| {
            matches!(
                param.constraint,
                radix_hir::HirTypeParamConstraint::Signed
                    | radix_hir::HirTypeParamConstraint::Unsigned
                    | radix_hir::HirTypeParamConstraint::Float
            )
        })
        .filter_map(|param| {
            let ty = *type_map.get(&param.name)?;
            Some((param.def_id, radix_types::effective_width(types, ty)?))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn substitute_function(
    function: &mut HirFunction,
    type_map: &FxHashMap<Symbol, TypeId>,
    index_map: &FxHashMap<Symbol, IndexId>,
    policy_bindings: &[(Symbol, radix_types::GenericPolicyArg)],
    size_values: &FxHashMap<DefId, u64>,
    width_values: &FxHashMap<DefId, radix_types::NumericWidth>,
    integer_envelopes: &FxHashMap<Symbol, TypeId>,
    allow_inf_envelope: bool,
    types: &mut TypeTable,
    interner: &mut Interner,
    ids: &mut IdAllocator,
    conversion_policy_exprs: &mut Vec<HirId>,
    operator_policy_exprs: &mut Vec<(HirId, radix_types::GenericPolicyArg)>,
    unmatched_policy_dispatches: &mut Vec<Span>,
    source_expr_ids: &mut FxHashMap<HirId, HirId>,
) {
    function.params.iter_mut().for_each(|param| {
        param.ty = substitute_type(
            param.ty,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        );
    });
    if let Some(param) = &mut function.cli_args {
        param.ty = substitute_type(
            param.ty,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        );
    }
    function.ret_ty = function
        .ret_ty
        .map(|ty| substitute_type(ty, type_map, index_map, policy_bindings, types, interner));
    function.err_ty = function
        .err_ty
        .map(|ty| substitute_type(ty, type_map, index_map, policy_bindings, types, interner));
    let mut rewriter = InstanceRewriter {
        type_map,
        index_map,
        policy_bindings,
        size_values,
        width_values,
        integer_envelopes,
        allow_inf_envelope,
        expr_ranges: FxHashMap::default(),
        types,
        interner,
        next_hir: &mut ids.next_hir_id,
        conversion_policy_exprs,
        operator_policy_exprs,
        unmatched_policy_dispatches,
        source_expr_ids,
    };
    rewriter.visit_function_mut(function);
}

/// Mutable clone walker for expression/local/parameter types and explicit call type arguments.
/// Only expressions/statements get fresh node IDs here; other embedded type payloads use the
/// generic HIR walk rather than a universal type-slot visitor.
#[doc(hidden)]
pub struct InstanceRewriter<'a> {
    /// Immutable substitutions indexed by the source template's parameter symbols.
    pub type_map: &'a FxHashMap<Symbol, TypeId>,
    /// Size and shape witnesses in the same index arena as the rewritten types.
    pub index_map: &'a FxHashMap<Symbol, IndexId>,
    /// Simultaneous policy substitutions for forwarded `via` parameters.
    pub policy_bindings: &'a [(Symbol, radix_types::GenericPolicyArg)],
    /// Concrete integer value of every single-dimension `magnitudo` parameter,
    /// keyed by the parameter's `DefId`. A body reading a size as a value
    /// (`N ↦ f32`, `0 ‥ N`) lowers to the instance's literal, the same value the
    /// substituted tensor shapes carry; an instance that kept the template's
    /// symbolic `Path` would have no AIR carrier for it.
    pub size_values: &'a FxHashMap<DefId, u64>,
    /// Concrete widths of numeric type parameters, keyed by their definition.
    pub width_values: &'a FxHashMap<DefId, radix_types::NumericWidth>,
    /// Exact-arithmetic envelope for each `signed I` / `unsigned U` parameter, keyed by the
    /// template's parameter symbol. A computed value typed by the parameter takes this type
    /// in the instance, so only its store narrows to the concrete width (Ruling 51).
    pub integer_envelopes: &'a FxHashMap<Symbol, TypeId>,
    /// Whether computed intermediates that leave `i64` may upgrade to unbounded `inf`.
    /// False for device kernels, which cap exact intermediates at device-supported `i64`.
    pub allow_inf_envelope: bool,
    /// Post-order exact intervals for computed integer expressions rewritten in this clone,
    /// used to upgrade narrower-witness expressions to `inf` when an intermediate leaves `i64`.
    pub expr_ranges: FxHashMap<HirId, radix_types::numeric_range::ExactRange>,
    /// Extended with rewritten structural types and substituted index expressions.
    pub types: &'a mut TypeTable,
    /// Extended only when a size witness needs a concrete generic-argument spelling.
    pub interner: &'a mut Interner,
    /// Shared with the item/statement allocator to avoid node-ID reuse between clones.
    pub next_hir: &'a mut u32,
    /// Clone-local conversions that had a marked policy before substitution.
    pub conversion_policy_exprs: &'a mut Vec<HirId>,
    /// Clone-local operator slots that require policy compatibility validation.
    pub operator_policy_exprs: &'a mut Vec<(HirId, radix_types::GenericPolicyArg)>,
    /// Spans of concrete policy dispatches whose witness matched no arm.
    pub unmatched_policy_dispatches: &'a mut Vec<Span>,
    /// Map cloned expression IDs back to the checked template; calls use this for witnesses.
    pub source_expr_ids: &'a mut FxHashMap<HirId, HirId>,
}

impl InstanceRewriter<'_> {
    /// Rewrite marked conversion policy operands without changing concrete hints.
    fn substitute_conversio_params(&mut self, params: &mut [Symbol]) {
        for param in params {
            let raw = self.interner.resolve(*param);
            let Some(name) = radix_types::parse_explicit_policy(raw) else {
                continue;
            };
            let Some(symbol) = self.interner.lookup(name) else {
                continue;
            };
            let binding = radix_types::GenericPolicyArg::Param(symbol)
                .substitute_bindings(self.policy_bindings);
            match binding {
                radix_types::GenericPolicyArg::Policy(word) => *param = word,
                radix_types::GenericPolicyArg::Param(name) => {
                    let marked = radix_types::spell_explicit_policy(self.interner.resolve(name));
                    *param = self.interner.intern(&marked);
                }
                // An unsolved hole has no concrete spelling to substitute; the
                // marked parameter stays and unresolved-type guards refuse it.
                radix_types::GenericPolicyArg::Infer(_) => {}
            }
        }
    }

    /// The envelope a computed `signed I` / `unsigned U` value takes in this instance.
    ///
    /// Arithmetic, bitwise, shift and unary results and integer constants typed by the
    /// parameter are exact values, not cells; reads, calls and store nodes keep `I`.
    fn integer_envelope(&self, expr: &HirExpression) -> Option<TypeId> {
        let Type::Param(symbol) = self.types.get(expr.ty?) else {
            return None;
        };
        let envelope = self.integer_envelopes.get(symbol).copied()?;
        let computed = match &expr.kind {
            HirExpressionKind::Binary(op, ..) => matches!(
                op,
                radix_hir::HirBinOp::Add
                    | radix_hir::HirBinOp::Sub
                    | radix_hir::HirBinOp::Mul
                    | radix_hir::HirBinOp::Div
                    | radix_hir::HirBinOp::Mod
                    | radix_hir::HirBinOp::BitAnd
                    | radix_hir::HirBinOp::BitOr
                    | radix_hir::HirBinOp::BitXor
                    | radix_hir::HirBinOp::Shl
                    | radix_hir::HirBinOp::Shr
            ),
            HirExpressionKind::Unary(op, _) => {
                matches!(op, radix_hir::HirUnOp::Neg | radix_hir::HirUnOp::BitNot)
            }
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => true,
            _ => false,
        };
        computed.then_some(envelope)
    }

    fn is_inf_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.types.peel_access_marker(ty).1),
            Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::Inf)
        )
    }

    fn inf_type(&mut self) -> TypeId {
        self.types
            .sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::Inf)
    }

    fn fits_i64_range(range: &radix_types::numeric_range::ExactRange) -> bool {
        range
            .to_int_range()
            .is_some_and(|(lo, hi)| lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX))
    }

    fn expr_exact_range(
        &self,
        expr: &HirExpression,
    ) -> Option<radix_types::numeric_range::ExactRange> {
        if let Some(range) = self.expr_ranges.get(&expr.id) {
            return Some(range.clone());
        }
        if let Some(value) = crate::passes::typecheck::integer_range::const_int_exact(expr) {
            return Some(radix_types::numeric_range::ExactRange::singleton(value));
        }
        let ty = expr.ty?;
        let (_, peeled) = self.types.peel_access_marker(ty);
        let width = radix_types::numeric_width::numerus_integer_width(self.types, peeled)?;
        radix_types::numeric_range::ExactRange::from_width(width)
    }

    fn binary_exact_range(
        op: radix_hir::HirBinOp,
        a: &radix_types::numeric_range::ExactRange,
        b: &radix_types::numeric_range::ExactRange,
    ) -> Option<radix_types::numeric_range::ExactRange> {
        match op {
            radix_hir::HirBinOp::Add => Some(a.add(b)),
            radix_hir::HirBinOp::Sub => Some(a.sub(b)),
            radix_hir::HirBinOp::Mul => a.mul(b),
            radix_hir::HirBinOp::Div => Some(a.floor_div(b)),
            radix_hir::HirBinOp::Mod => Some(a.floor_rem(b)),
            radix_hir::HirBinOp::BitAnd => Some(a.bit_and(b)),
            radix_hir::HirBinOp::BitOr | radix_hir::HirBinOp::BitXor => {
                let joined = a.hull(b);
                let width = joined.smallest_width();
                Some(radix_types::numeric_range::ExactRange::from_width(width).unwrap_or(joined))
            }
            radix_hir::HirBinOp::Shl => a.shl(b),
            radix_hir::HirBinOp::Shr => Some(a.shr()),
            _ => None,
        }
    }

    fn unary_exact_range(
        op: radix_hir::HirUnOp,
        a: &radix_types::numeric_range::ExactRange,
    ) -> Option<radix_types::numeric_range::ExactRange> {
        match op {
            radix_hir::HirUnOp::Neg => Some(a.neg()),
            radix_hir::HirUnOp::BitNot => Some(a.bit_not()),
            _ => None,
        }
    }

    /// Refine a computed `signed I` / `unsigned U` expression after its children have
    /// been rewritten. Witnesses of 64 bits or more already use `inf`; narrower
    /// witnesses stay in `int` (`i64`) while exact intervals fit `i64` and upgrade to
    /// `inf` as soon as an operand is `inf` or an intermediate leaves `i64`.
    fn refine_integer_envelope(&mut self, expr: &mut HirExpression, base_envelope: TypeId) {
        if !self.allow_inf_envelope || self.is_inf_type(base_envelope) {
            expr.ty = Some(base_envelope);
            return;
        }
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
                if let Some(value) = crate::passes::typecheck::integer_range::const_int_exact(expr)
                {
                    let range = radix_types::numeric_range::ExactRange::singleton(value);
                    if Self::fits_i64_range(&range) {
                        expr.ty = Some(base_envelope);
                        self.expr_ranges.insert(expr.id, range);
                        return;
                    }
                }
                expr.ty = Some(self.inf_type());
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let inf_operand = lhs.ty.is_some_and(|ty| self.is_inf_type(ty))
                    || rhs.ty.is_some_and(|ty| self.is_inf_type(ty));
                if !inf_operand
                    && let (Some(a), Some(b)) =
                        (self.expr_exact_range(lhs), self.expr_exact_range(rhs))
                    && Self::fits_i64_range(&a)
                    && Self::fits_i64_range(&b)
                    && let Some(result) = Self::binary_exact_range(*op, &a, &b)
                    && Self::fits_i64_range(&result)
                {
                    expr.ty = Some(base_envelope);
                    self.expr_ranges.insert(expr.id, result);
                    return;
                }
                expr.ty = Some(self.inf_type());
            }
            HirExpressionKind::Unary(op, inner) => {
                let inf_operand = inner.ty.is_some_and(|ty| self.is_inf_type(ty));
                if !inf_operand
                    && let Some(a) = self.expr_exact_range(inner)
                    && Self::fits_i64_range(&a)
                    && let Some(result) = Self::unary_exact_range(*op, &a)
                    && Self::fits_i64_range(&result)
                {
                    expr.ty = Some(base_envelope);
                    self.expr_ranges.insert(expr.id, result);
                    return;
                }
                expr.ty = Some(self.inf_type());
            }
            _ => {
                expr.ty = Some(base_envelope);
            }
        }
    }
}

/// Exact-arithmetic base envelope per integer-family parameter:
/// - Witnesses narrower than 64 bits widen to `int` (`i64`) on both host and device
///   kernels, preserving exact narrow-witness intermediates (such as `i8` `(127 + 127) / 2`).
/// - On host (`allow_inf = true`), 64-bit and wider witnesses (`i64`, `u64`, `i128`, `u128`,
///   `signed[>=64]`, `unsigned[>=64]`) widen to `inf` so intermediates beyond `i64` stay exact
///   until the checked store narrows back to the witness width (Ruling 51).
/// - On device kernels (`allow_inf = false`), `>= 64`-bit witnesses stay at their concrete
///   width so host-only `inf` is never introduced inside kernel code.
fn integer_param_envelopes(
    params: &[radix_hir::HirTypeParam],
    type_map: &FxHashMap<Symbol, TypeId>,
    types: &mut TypeTable,
    allow_inf: bool,
) -> FxHashMap<Symbol, TypeId> {
    params
        .iter()
        .filter(|param| {
            matches!(
                param.constraint,
                radix_hir::HirTypeParamConstraint::Signed
                    | radix_hir::HirTypeParamConstraint::Unsigned
            )
        })
        .filter_map(|param| {
            let witness = *type_map.get(&param.name)?;
            let bits = radix_types::effective_width(types, witness)
                .and_then(radix_types::NumericWidth::int_bit_width);
            let envelope = if bits.is_some_and(|width| width < 64) {
                types.primitive(radix_types::Primitive::Int)
            } else if allow_inf {
                types.sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::Inf)
            } else {
                return None;
            };
            Some((param.name, envelope))
        })
        .collect()
}

/// Forward symbolic via slots simultaneously. Concrete policies remain unresolved until
/// compatibility checking can select an operator for the specialized expression.
#[doc(hidden)]
pub fn forwarded_policy_param(
    name: Symbol,
    bindings: &[(Symbol, radix_types::GenericPolicyArg)],
) -> Symbol {
    match radix_types::GenericPolicyArg::Param(name).substitute_bindings(bindings) {
        radix_types::GenericPolicyArg::Param(forwarded) => forwarded,
        radix_types::GenericPolicyArg::Policy(_) | radix_types::GenericPolicyArg::Infer(_) => name,
    }
}

/// Evaluate a compile-time policy predicate (`P ≡ a`, `P ≢ a`, or boolean combinations
/// thereof) when the active `policy_bindings` resolve the referenced `via` parameters
/// to concrete policy members. Returns `None` for runtime expressions or symbolic params.
fn eval_policy_predicate(
    expr: &HirExpression,
    bindings: &[(Symbol, radix_types::GenericPolicyArg)],
) -> Option<bool> {
    match &expr.kind {
        HirExpressionKind::PolicyTest {
            param,
            member,
            negated,
            ..
        } => match radix_types::GenericPolicyArg::Param(*param).substitute_bindings(bindings) {
            radix_types::GenericPolicyArg::Policy(bound) => Some((bound == *member) ^ *negated),
            radix_types::GenericPolicyArg::Param(_) | radix_types::GenericPolicyArg::Infer(_) => {
                None
            }
        },
        HirExpressionKind::Unary(radix_hir::HirUnOp::Not, inner) => {
            eval_policy_predicate(inner, bindings).map(|value| !value)
        }
        HirExpressionKind::Binary(radix_hir::HirBinOp::And, lhs, rhs) => {
            match eval_policy_predicate(lhs, bindings) {
                Some(false) => Some(false),
                Some(true) => eval_policy_predicate(rhs, bindings),
                None => None,
            }
        }
        HirExpressionKind::Binary(radix_hir::HirBinOp::Or, lhs, rhs) => {
            match eval_policy_predicate(lhs, bindings) {
                Some(true) => Some(true),
                Some(false) => eval_policy_predicate(rhs, bindings),
                None => None,
            }
        }
        _ => None,
    }
}

/// Replace `expr` with `block`, unwrapping a bare expression-only block (such as a `✓ ✗`
/// ternary arm) directly when no statements or breakable scope surround the tail.
fn replace_with_folded_block(expr: &mut HirExpression, block: radix_hir::HirBlock) {
    let outer_ty = expr.ty;
    if block.statements.is_empty()
        && block.breakable.is_none()
        && let Some(mut tail) = block.expr
    {
        if tail.ty.is_none() {
            tail.ty = outer_ty;
        }
        *expr = *tail;
    } else {
        expr.kind = HirExpressionKind::Block(block);
    }
}

impl HirVisitorMut for InstanceRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Fold compile-time `discerne P` before assigning IDs or walking dead arms so
        // dropped arms never leak into specialized clones or trigger nested specialization.
        if let HirExpressionKind::PolicyDispatch { param, arms, .. } = &expr.kind {
            match radix_types::GenericPolicyArg::Param(*param)
                .substitute_bindings(self.policy_bindings)
            {
                radix_types::GenericPolicyArg::Policy(concrete) => {
                    if arms.iter().any(|arm| arm.pattern.matches_member(concrete)) {
                        let outer_ty = expr.ty;
                        if let HirExpressionKind::PolicyDispatch { arms, .. } =
                            std::mem::replace(&mut expr.kind, HirExpressionKind::Error)
                            && let Some(arm) = arms
                                .into_iter()
                                .find(|arm| arm.pattern.matches_member(concrete))
                        {
                            let mut chosen = arm.body;
                            if chosen.ty.is_none() {
                                chosen.ty = outer_ty;
                            }
                            *expr = chosen;
                            self.visit_expr_mut(expr);
                            return;
                        }
                    } else {
                        // Fail closed: record a structured refusal and leave the dispatch
                        // node intact rather than synthesizing an empty placeholder block.
                        self.unmatched_policy_dispatches.push(expr.span);
                    }
                }
                radix_types::GenericPolicyArg::Param(forwarded) => {
                    if let HirExpressionKind::PolicyDispatch { param, .. } = &mut expr.kind {
                        *param = forwarded;
                    }
                }
                radix_types::GenericPolicyArg::Infer(_) => {}
            }
        }

        // Fold `si P ≡ a` and `P ≡ a ✓ x ✗ y` (both lower to `HirExpressionKind::If`)
        // to the taken branch before walking dead branches.
        if let HirExpressionKind::If { cond, .. } = &expr.kind
            && let Some(taken) = eval_policy_predicate(cond, self.policy_bindings)
        {
            let span = expr.span;
            if let HirExpressionKind::If {
                then_block,
                then_catch,
                else_block,
                ..
            } = std::mem::replace(&mut expr.kind, HirExpressionKind::Error)
            {
                if taken {
                    if let Some(catch) = then_catch {
                        expr.kind = HirExpressionKind::Handled {
                            body: then_block,
                            catch,
                        };
                    } else {
                        replace_with_folded_block(expr, then_block);
                    }
                } else {
                    let fallback = else_block
                        .unwrap_or_else(|| radix_hir::HirBlock::simple(Vec::new(), None, span));
                    replace_with_folded_block(expr, fallback);
                }
                self.visit_expr_mut(expr);
                return;
            }
        }

        // Fold standalone `P ≡ a` / `P ≢ a` predicates to boolean literals.
        if let HirExpressionKind::PolicyTest {
            param,
            member,
            negated,
            ..
        } = &mut expr.kind
        {
            match radix_types::GenericPolicyArg::Param(*param)
                .substitute_bindings(self.policy_bindings)
            {
                radix_types::GenericPolicyArg::Policy(bound) => {
                    let value = (bound == *member) ^ *negated;
                    expr.kind = HirExpressionKind::Literal(HirLiteral::Bool(value));
                }
                radix_types::GenericPolicyArg::Param(forwarded) => {
                    *param = forwarded;
                }
                radix_types::GenericPolicyArg::Infer(_) => {}
            }
        }

        let template_expr_id = expr.id;
        expr.id = HirId(next_id(self.next_hir));
        // The checked permutation map is copied unchanged: re-resolving it from the
        // substituted shapes would turn a symbolic swap of equal extents into identity.
        if let Some(map) = self
            .types
            .tensor_permutations
            .get(&template_expr_id.0)
            .cloned()
        {
            self.types.tensor_permutations.insert(expr.id.0, map);
        }
        // Carry checked absence-aware query predicate operand decisions across clones (#5230).
        if let Some(sides) = self
            .types
            .absence_aware_predicates
            .get(&template_expr_id.0)
            .copied()
        {
            self.types.absence_aware_predicates.insert(expr.id.0, sides);
        }
        self.source_expr_ids.insert(expr.id, template_expr_id);
        let base_envelope = self.integer_envelope(expr);
        expr.ty = expr.ty.map(|ty| {
            substitute_type(
                ty,
                self.type_map,
                self.index_map,
                self.policy_bindings,
                self.types,
                self.interner,
            )
        });
        // Numeric parameter members remain symbolic until the witness is known.
        if let HirExpressionKind::Field(base, member) = &expr.kind
            && let HirExpressionKind::Path(def_id) = base.kind
            && let Some(&width) = self.width_values.get(&def_id)
            && let Some(ty) = expr.ty
        {
            let member = self.interner.resolve(*member).to_owned();
            let inner_id = HirId(next_id(self.next_hir));
            let _rewritten = expr.rewrite_width_constant(width, &member, ty, inner_id);
        }
        // A size parameter read as a value becomes the instance's integer
        // literal. The clone is concrete: every listed size has one evaluable
        // value, and the substituted type slots above already carry it. The
        // expression keeps its checked type (a size read is an integer), so
        // the surrounding typechecked tree stays coherent.
        if let HirExpressionKind::Path(def_id) = expr.kind
            && let Some(&value) = self.size_values.get(&def_id)
        {
            expr.kind = HirExpressionKind::Literal(HirLiteral::Int(value));
        }
        if let HirExpressionKind::Path(def_id) = expr.kind
            && let Some((_, index)) = self.types.assoc_size_value_indices.get(&def_id).copied()
        {
            let substituted = substitute_index(index, self.index_map, self.types);
            if let Some(value) = concrete_size_value(substituted, self.types) {
                expr.kind = HirExpressionKind::Literal(HirLiteral::Int(value));
            }
        }
        match &mut expr.kind {
            HirExpressionKind::Reduction { op, .. } | HirExpressionKind::Scan { op, .. } => {
                if let radix_hir::HirReductionOp::Param(name) = op {
                    self.operator_policy_exprs.push((
                        expr.id,
                        radix_types::GenericPolicyArg::Param(*name)
                            .substitute_bindings(self.policy_bindings),
                    ));
                    *name = forwarded_policy_param(*name, self.policy_bindings);
                }
            }
            HirExpressionKind::Sort { direction, .. } => {
                if let radix_hir::HirSortDirection::Param(name) = direction {
                    self.operator_policy_exprs.push((
                        expr.id,
                        radix_types::GenericPolicyArg::Param(*name)
                            .substitute_bindings(self.policy_bindings),
                    ));
                    *name = forwarded_policy_param(*name, self.policy_bindings);
                }
            }
            HirExpressionKind::Call(_, type_args, _, _)
            | HirExpressionKind::MethodCall(_, _, type_args, _, _) => {
                for type_arg in type_args {
                    *type_arg = substitute_type(
                        *type_arg,
                        self.type_map,
                        self.index_map,
                        self.policy_bindings,
                        self.types,
                        self.interner,
                    );
                }
            }
            // EDGE: a `↦` target (including an implicit store node's slot) names the
            // template's parameters too; the instance converts to the concrete witness.
            HirExpressionKind::Conversion {
                target: radix_hir::HirConversionTarget::Type(target),
                params,
                ..
            } => {
                *target = substitute_type(
                    *target,
                    self.type_map,
                    self.index_map,
                    self.policy_bindings,
                    self.types,
                    self.interner,
                );
                if params.iter().any(|param| {
                    radix_types::parse_explicit_policy(self.interner.resolve(*param)).is_some()
                }) {
                    if let Some(&mask) = self
                        .types
                        .conversion_policy_verdicts
                        .get(&template_expr_id.0)
                    {
                        self.types
                            .conversion_policy_verdicts
                            .insert(expr.id.0, mask);
                    }
                    self.conversion_policy_exprs.push(expr.id);
                }
                self.substitute_conversio_params(params);
            }
            HirExpressionKind::ConversionAssign { params, .. } => {
                if params.iter().any(|param| {
                    radix_types::parse_explicit_policy(self.interner.resolve(*param)).is_some()
                }) {
                    if let Some(&mask) = self
                        .types
                        .conversion_policy_verdicts
                        .get(&template_expr_id.0)
                    {
                        self.types
                            .conversion_policy_verdicts
                            .insert(expr.id.0, mask);
                    }
                    self.conversion_policy_exprs.push(expr.id);
                }
                self.substitute_conversio_params(params);
            }
            _ => {}
        }
        walk_expr_mut(self, expr);
        if let Some(envelope) = base_envelope {
            self.refine_integer_envelope(expr, envelope);
        }
    }

    fn visit_stmt_mut(&mut self, statement: &mut HirStatement) {
        statement.id = HirId(next_id(self.next_hir));
        radix_hir::visit::walk_stmt_mut(self, statement);
    }

    fn visit_param_mut(&mut self, param: &mut HirParam) {
        // The parameter's DefId is deliberately shared with the template. Only its type
        // and default-expression nodes belong to this rewriter's substitution contract.
        param.ty = substitute_type(
            param.ty,
            self.type_map,
            self.index_map,
            self.policy_bindings,
            self.types,
            self.interner,
        );
        if let Some(default) = &mut param.default {
            self.visit_expr_mut(default);
        }
    }

    fn visit_local_mut(&mut self, local: &mut HirLocal) {
        local.ty = local.ty.map(|ty| {
            substitute_type(
                ty,
                self.type_map,
                self.index_map,
                self.policy_bindings,
                self.types,
                self.interner,
            )
        });
        if let Some(init) = &mut local.init {
            self.visit_expr_mut(init);
        }
    }
}

/// Remap `ControlTargetId` owners inside targeted `break`/`continue` statements of a cloned body.
fn remap_control_target_ids(function: &mut HirFunction, expr_id_pairs: &[(HirId, HirId)]) {
    use radix_hir::ControlTargetId;
    struct Remapper<'a>(&'a FxHashMap<HirId, HirId>);
    impl HirVisitorMut for Remapper<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
            if let radix_hir::HirStatementKind::Break(Some(target))
            | radix_hir::HirStatementKind::Continue(Some(target)) = &mut stmt.kind
                && let Some(target_id) = &mut target.target_id
            {
                let remap = |id: HirId| self.0.get(&id).copied().unwrap_or(id);
                *target_id = match *target_id {
                    ControlTargetId::Sequential(id, level) => {
                        ControlTargetId::Sequential(remap(id), level)
                    }
                    ControlTargetId::Lane(id) => ControlTargetId::Lane(remap(id)),
                    ControlTargetId::Breakable(id) => ControlTargetId::Breakable(remap(id)),
                };
            }
            radix_hir::visit::walk_stmt_mut(self, stmt);
        }
    }
    if expr_id_pairs.is_empty() {
        return;
    }
    let Some(body) = &mut function.body else {
        return;
    };
    let map: FxHashMap<HirId, HirId> = expr_id_pairs.iter().copied().collect();
    let mut remapper = Remapper(&map);
    remapper.visit_block_mut(body);
}

/// Rebuild supported structural types with type/size/policy substitutions, interning the result.
/// Unmapped parameters and opaque leaf types remain unchanged. Size and policy arguments encoded
/// as type parameters preserve their marked spelling when substituted.
/// Nominal definition bodies are not expanded and cyclic structural types are not guarded here.
#[doc(hidden)]
pub fn substitute_type(
    type_id: TypeId,
    type_map: &FxHashMap<Symbol, TypeId>,
    index_map: &FxHashMap<Symbol, IndexId>,
    policy_bindings: &[(Symbol, radix_types::GenericPolicyArg)],
    types: &mut TypeTable,
    interner: &mut Interner,
) -> TypeId {
    let current = types.get(type_id).clone();
    let replacement = match current {
        Type::Field {
            domain,
            element,
            layout,
        } => Type::Field {
            domain: substitute_field_domain(
                domain,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            layout,
        },
        Type::Param(symbol) => {
            if let Some(ty) = type_map.get(&symbol) {
                return *ty;
            }
            if let Some(index) = index_map.get(&symbol)
                && let IndexExpr::Literal(value) = types.get_index(*index)
            {
                let numeric = interner.intern(&value.to_string());
                return types.intern(Type::Param(numeric));
            }
            // A marked size argument that forwards a size param of the
            // template (`size D`) becomes the marked natural the instance
            // binds that param to.
            let forwarded = match radix_types::parse_explicit_size(interner.resolve(symbol)) {
                Some(radix_types::ExplicitSize::Name(operand)) => {
                    index_map.iter().find_map(|(name, index)| {
                        if interner.resolve(*name) != operand {
                            return None;
                        }
                        match types.get_index(*index) {
                            IndexExpr::Literal(value) => Some(*value),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            if let Some(value) = forwarded {
                let marked = interner.intern(&radix_types::spell_explicit_size(&value.to_string()));
                return types.intern(Type::Param(marked));
            }
            // A marked policy argument (`via V`) that forwards an enclosing policy
            // parameter substitutes simultaneously via `GenericPolicyArg::substitute_bindings`.
            if let Some(operand) = radix_types::parse_explicit_policy(interner.resolve(symbol))
                && let Some(operand_sym) = interner.lookup(operand)
            {
                let substituted = radix_types::GenericPolicyArg::Param(operand_sym)
                    .substitute_bindings(policy_bindings);
                match substituted {
                    radix_types::GenericPolicyArg::Policy(sym)
                    | radix_types::GenericPolicyArg::Param(sym) => {
                        if sym != operand_sym {
                            let target_name = interner.resolve(sym).to_owned();
                            let marked =
                                interner.intern(&radix_types::spell_explicit_policy(&target_name));
                            return types.intern(Type::Param(marked));
                        }
                    }
                    // An unsolved hole has no concrete spelling to substitute.
                    radix_types::GenericPolicyArg::Infer(_) => {}
                }
            }
            Type::Param(symbol)
        }
        Type::SymbolicBits { width } => {
            let width = substitute_index(width, index_map, types);
            if let Ok(Some(value)) = radix_types::evaluate_index_dimension(width, types)
                && let Some(bits) = u16::try_from(value)
                    .ok()
                    .and_then(radix_types::BitsWidth::from_bits)
            {
                Type::Bits(bits)
            } else {
                Type::SymbolicBits { width }
            }
        }
        Type::Array(inner) => Type::Array(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Queue(inner) => Type::Queue(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Stack(inner) => Type::Stack(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Set(inner) => Type::Set(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Promise(inner) => Type::Promise(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Cursor(inner) => Type::Cursor(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Atomic(inner) => Type::Atomic(substitute_type(
            inner,
            type_map,
            index_map,
            policy_bindings,
            types,
            interner,
        )),
        Type::Complex(inner) => {
            let component =
                substitute_type(inner, type_map, index_map, policy_bindings, types, interner);
            return types.complex(component);
        }
        Type::Range(inner, step) => Type::Range(
            substitute_type(inner, type_map, index_map, policy_bindings, types, interner),
            substitute_index(step, index_map, types),
        ),
        Type::Option(inner) => {
            let inner =
                substitute_type(inner, type_map, index_map, policy_bindings, types, interner);
            if types.equals(inner, types.primitive(crate::Primitive::Never)) {
                return types.primitive(crate::Primitive::None);
            }
            Type::Option(inner)
        }
        Type::RangedArray { element, min, max } => Type::RangedArray {
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            min,
            max,
        },
        Type::Heap {
            element,
            capacity,
            direction,
        } => Type::Heap {
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            capacity: capacity.map(|capacity| substitute_index(capacity, index_map, types)),
            direction,
        },
        Type::BoundedArray { element, capacity } => Type::BoundedArray {
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::BoundedQueue { element, capacity } => Type::BoundedQueue {
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::BoundedStack { element, capacity } => Type::BoundedStack {
            element: substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::BoundedString { capacity } => Type::BoundedString {
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::BoundedAscii { capacity } => Type::BoundedAscii {
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::BoundedBytes { capacity } => Type::BoundedBytes {
            capacity: substitute_index(capacity, index_map, types),
        },
        Type::SymbolicDecimal { width, scale } => {
            let width = substitute_index(width, index_map, types);
            let scale = substitute_index(scale, index_map, types);
            return types.symbolic_decimal(width, scale);
        }
        Type::Map(key, value) => Type::Map(
            substitute_type(key, type_map, index_map, policy_bindings, types, interner),
            substitute_type(value, type_map, index_map, policy_bindings, types, interner),
        ),
        Type::Ledger(key, value) => Type::Ledger(
            substitute_type(key, type_map, index_map, policy_bindings, types, interner),
            substitute_type(value, type_map, index_map, policy_bindings, types, interner),
        ),
        Type::PromiseFailable(success, alternate) => {
            let success = substitute_type(
                success,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            );
            let alternate = substitute_type(
                alternate,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            );
            return types.promissum_failable(success, alternate);
        }
        Type::AsyncCursor(item, alternate) => Type::AsyncCursor(
            substitute_type(item, type_map, index_map, policy_bindings, types, interner),
            substitute_type(
                alternate,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
        ),
        Type::Tensor(element, shape) => Type::Tensor(
            substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            substitute_index(shape, index_map, types),
        ),
        Type::Vector(element, shape) => Type::Vector(
            substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            substitute_index(shape, index_map, types),
        ),
        Type::Matrix(element, shape) => Type::Matrix(
            substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            substitute_index(shape, index_map, types),
        ),
        Type::Sparse(element, shape) => Type::Sparse(
            substitute_type(
                element,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            ),
            substitute_index(shape, index_map, types),
        ),
        Type::Record(fields) => Type::Record(
            fields
                .into_iter()
                .map(|(name, ty)| {
                    (
                        name,
                        substitute_type(ty, type_map, index_map, policy_bindings, types, interner),
                    )
                })
                .collect(),
        ),
        Type::Ref(mode, inner) => Type::Ref(
            mode,
            substitute_type(inner, type_map, index_map, policy_bindings, types, interner),
        ),
        Type::Alias(def_id, inner) => Type::Alias(
            def_id,
            substitute_type(inner, type_map, index_map, policy_bindings, types, interner),
        ),
        Type::Func(mut sig) => {
            sig.params = sig
                .params
                .into_iter()
                .map(|mut param| {
                    param.ty = substitute_type(
                        param.ty,
                        type_map,
                        index_map,
                        policy_bindings,
                        types,
                        interner,
                    );
                    param
                })
                .collect();
            sig.ret = substitute_type(
                sig.ret,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            );
            sig.err = sig.err.map(|err| {
                substitute_type(err, type_map, index_map, policy_bindings, types, interner)
            });
            Type::Func(sig)
        }
        Type::Applied(base, args) => Type::Applied(
            substitute_type(base, type_map, index_map, policy_bindings, types, interner),
            args.into_iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(ty) => radix_types::AppliedArg::Type(
                        substitute_type(ty, type_map, index_map, policy_bindings, types, interner),
                    ),
                    radix_types::AppliedArg::Size(index) => {
                        radix_types::AppliedArg::Size(substitute_index(index, index_map, types))
                    }
                    radix_types::AppliedArg::Policy(policy) => {
                        radix_types::AppliedArg::Policy(policy.substitute_bindings(policy_bindings))
                    }
                })
                .collect(),
        ),
        Type::Union(members) => {
            let members = members
                .into_iter()
                .map(|ty| {
                    substitute_type(ty, type_map, index_map, policy_bindings, types, interner)
                })
                .collect();
            return types.union_absorb_never(members);
        }
        Type::Intersection(members) => Type::Intersection(
            members
                .into_iter()
                .map(|ty| {
                    substitute_type(ty, type_map, index_map, policy_bindings, types, interner)
                })
                .collect(),
        ),
        Type::Tuple(members) => Type::Tuple(
            members
                .into_iter()
                .map(|ty| {
                    substitute_type(ty, type_map, index_map, policy_bindings, types, interner)
                })
                .collect(),
        ),
        other => other,
    };
    types.intern(replacement)
}

fn substitute_field_domain(
    domain: radix_types::SpaceRef,
    type_map: &FxHashMap<Symbol, TypeId>,
    index_map: &FxHashMap<Symbol, IndexId>,
    policy_bindings: &[(Symbol, radix_types::GenericPolicyArg)],
    types: &mut TypeTable,
    interner: &mut Interner,
) -> radix_types::SpaceRef {
    use radix_types::{AppliedArg, SpaceRef};
    match domain {
        apply @ (SpaceRef::Apply { .. } | SpaceRef::Binder { .. }) => apply,
        SpaceRef::Named(id) => SpaceRef::Named(id),
        SpaceRef::Specialize { base, args } => SpaceRef::Specialize {
            base: Box::new(substitute_field_domain(
                *base,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
            args: args
                .into_iter()
                .map(|arg| match arg {
                    AppliedArg::Type(ty) => AppliedArg::Type(substitute_type(
                        ty,
                        type_map,
                        index_map,
                        policy_bindings,
                        types,
                        interner,
                    )),
                    AppliedArg::Size(index) => {
                        AppliedArg::Size(substitute_index(index, index_map, types))
                    }
                    AppliedArg::Policy(policy) => {
                        AppliedArg::Policy(policy.substitute_bindings(policy_bindings))
                    }
                })
                .collect(),
        },
        SpaceRef::Refine { base, span } => SpaceRef::Refine {
            base: Box::new(substitute_field_domain(
                *base,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
            span,
        },
        SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
            domain: Box::new(substitute_field_domain(
                *domain,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
            codomain: Box::new(substitute_field_domain(
                *codomain,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
        },
        SpaceRef::Relation { left, right } => SpaceRef::Relation {
            left: Box::new(substitute_field_domain(
                *left,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
            right: Box::new(substitute_field_domain(
                *right,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
        },
        SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
            left: Box::new(substitute_field_domain(
                *left,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
            op,
            right: Box::new(substitute_field_domain(
                *right,
                type_map,
                index_map,
                policy_bindings,
                types,
                interner,
            )),
        },
    }
}

/// Substitute symbolic size names and fold supported affine/division expressions when possible.
/// Failed composition/evaluation preserves an expression term rather than producing a diagnostic;
/// callers must not equate substitution alone with proof that a dimension is concrete. Unmapped
/// parameters reuse their original handle; tuple and literal branches may allocate fresh IDs,
/// so numerically equal results need not deduplicate as `AirInstanceKey` witnesses.
fn substitute_index(
    index: IndexId,
    index_map: &FxHashMap<Symbol, IndexId>,
    types: &mut TypeTable,
) -> IndexId {
    match types.get_index(index).clone() {
        IndexExpr::Param(symbol) => index_map.get(&symbol).copied().unwrap_or(index),
        IndexExpr::Tuple(dims) => {
            let dims = dims
                .into_iter()
                .map(|dim| substitute_index(dim, index_map, types))
                .collect();
            types.intern_index(IndexExpr::Tuple(dims))
        }
        IndexExpr::Affine { base, offset } => {
            let base = substitute_index(base, index_map, types);
            match radix_types::compose_index_affine_constant(types, base, offset) {
                Ok(term) => match radix_types::evaluate_index_dimension(term, types) {
                    Ok(Some(value)) => types.intern_index(IndexExpr::Literal(value)),
                    Ok(None) | Err(_) => term,
                },
                Err(_) => types.intern_index(IndexExpr::Affine { base, offset }),
            }
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numerator = substitute_index(numerator, index_map, types);
            match radix_types::divide_index_exact(types, numerator, divisor) {
                Ok(term) => term,
                Err(_) => types.intern_index(IndexExpr::Divide { numerator, divisor }),
            }
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = substitute_index(lhs, index_map, types);
            let rhs = substitute_index(rhs, index_map, types);
            radix_types::add_index_terms(types, lhs, rhs)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Add { lhs, rhs }))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = substitute_index(lhs, index_map, types);
            let rhs = substitute_index(rhs, index_map, types);
            radix_types::subtract_index_terms(types, lhs, rhs)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Subtract { lhs, rhs }))
        }
        IndexExpr::Scale { base, factor } => {
            let base = substitute_index(base, index_map, types);
            radix_types::scale_index(types, base, factor)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Scale { base, factor }))
        }
        _ => index,
    }
}

/// Retarget a direct call by its expression identity and old definition.
/// `Some(owner)` restricts the walk to that clone; a missing/non-function owner yields no rewrite.
/// `None` walks the whole live module, including templates and already appended clones.
#[doc(hidden)]
pub fn retarget_call(
    hir: &mut HirModule,
    old: DefId,
    new: DefId,
    call_id: HirId,
    owner: Option<DefId>,
) {
    /// Rewrite only the callee path, leaving type arguments, spans, and resolved-call rows intact.
    struct Retarget {
        old: DefId,
        new: DefId,
        call_id: HirId,
    }
    impl HirVisitorMut for Retarget {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Call(callee, type_args, _, _) = &mut expr.kind
                && let HirExpressionKind::Path(def_id) = &mut callee.kind
                && *def_id == self.old
                && expr.id == self.call_id
            {
                *def_id = self.new;
                type_args.clear();
            }
            walk_expr_mut(self, expr);
        }
    }
    let mut retarget = Retarget { old, new, call_id };
    if let Some(owner) = owner {
        if let Some(item) = hir.items.iter_mut().find(|item| item.def_id == owner)
            && let HirItemKind::Function(function) = &mut item.kind
        {
            retarget.visit_function_mut(function);
        }
    } else {
        retarget.visit_program_mut(hir);
    }
}

/// Allocate above scanned HIR definitions and node IDs, assuming u32 identity space remains.
/// Saturating increments do not detect exhaustion or reserve IDs used only by external tables.
struct IdAllocator {
    /// Next ordinary definition identity, independent of the lane table's companion allocator.
    next_def_id: u32,
    /// Next node identity, also borrowed by `InstanceRewriter` while cloning one function.
    next_hir_id: u32,
}

impl IdAllocator {
    /// Seed cursors after introduced definitions, item IDs, and expression/statement IDs in HIR.
    fn from_module(hir: &HirModule) -> Self {
        let mut scan = IdScan::default();
        scan.visit_program(hir);
        for item in &hir.items {
            scan.max_hir = scan.max_hir.max(item.id.0);
            scan.max_def = scan.max_def.max(item.def_id.0);
        }
        Self {
            next_def_id: scan.max_def.saturating_add(1),
            next_hir_id: scan.max_hir.saturating_add(1),
        }
    }

    /// Consume a definition cursor value; allocation is module-local, not package-global.
    fn next_def(&mut self) -> DefId {
        let id = DefId(self.next_def_id);
        self.next_def_id = self.next_def_id.saturating_add(1);
        id
    }

    /// Consume a node cursor value shared with the clone's expression/statement rewriter.
    fn next_hir(&mut self) -> HirId {
        HirId(next_id(&mut self.next_hir_id))
    }
}

/// Advance without wraparound; at `u32::MAX` the cursor remains saturated and would repeat IDs.
fn next_id(next: &mut u32) -> u32 {
    let id = *next;
    *next = (*next).saturating_add(1);
    id
}

/// Observe definitions and executable-node identities, not IDs that occur only in side tables.
#[derive(Default)]
struct IdScan {
    max_def: u32,
    max_hir: u32,
}

impl HirVisitor for IdScan {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.max_def = self.max_def.max(def_id.0);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.max_hir = self.max_hir.max(expr.id.0);
        walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.max_hir = self.max_hir.max(stmt.id.0);
        radix_hir::visit::walk_stmt(self, stmt);
    }
}
