//! Discover and identify concrete AIR instances across package namespace calls.
//!
//! AIR is the tensor-oriented representation used for differentiable function bodies.
//! The module driver specializes calls visible within one analyzed module. Imported namespace
//! calls still need the package linker's provider identity, so `mir/driver.rs` runs this planner
//! after namespace-link planning and before ordinary namespace rewriting or per-unit MIR lowering.
//! Sibling templates live in package analyses; linked-library templates live in the interface
//! cache. Template cloning, witness substitution, and nested-instance discovery remain in the
//! semantic `air_specialize` pass, not in this package adapter.
//!
//! Inputs are coherent analyzed HIR/arenas, resolved-generic call rows, and `PackageMirLinks`.
//! Discovery matches namespace calls to provider-local definitions through `links.sources`.
//! Witnesses are imported into that provider's type table before specialization. Successful
//! planning adds concrete HIR/lane facts, reruns unroll/purity gates, registers `(provider path,
//! concrete def)` source identities, and records call-specific targets in `links.air_calls`.
//! The later rewrite uses `(caller path, caller def, call HirId, old synthetic target)` after ordinary
//! namespace rewriting has made a path callee. Definitions, types, indices, and symbols remain
//! analysis-local until explicitly imported or assigned a package identity.
//!
//! Recognized calls with missing bindings or missing materialized instances yield `GAS001`;
//! concrete-gate and cache-mutation errors use ordinary diagnostics. Discovery is narrower than
//! arbitrary HIR calls and skips library cache-read failures. Full discovery/admission of such
//! skipped cases is not verified here. A failing plan stops the driver before lowering, but is
//! not transactional: provider arenas, cached HIR, and link rows can already have changed.
//! Synthetic IDs advance the link cursor with saturating arithmetic, so uniqueness assumes
//! that cursor space is not exhausted. Library allocation sorts map results by definition ID
//! to avoid hash-seed-dependent numbering. There is no direct output I/O or process launch;
//! library-cache access may read/analyze source through the resolver and locale configuration.
//!
//! For discovered namespace and selective-import calls, policy-generic targets (including
//! kernels) are planned here before package MIR lowering: concrete instances replace the
//! original calls, and missing bindings or instances stop preparation. Nested requests are
//! discovered from materialized callers in subsequent rounds. A deferred helper site names
//! an enclosing `via` parameter; a concrete instance has already substituted that policy.
//! Thus these calls do not supply a policy-bearing template call to package MIR
//! instantiation; source-less helper-site
//! instantiation remains relevant to callers supplied directly to the MIR lowering API.
//! A forwarded call can leave a provider's unused helper site in the merged metadata,
//! but the retargeted calls still use HIR instances rather than that template. The MIR
//! instantiator scans direct definition calls, not indirect function-value calls.
//! This invariant is limited to discovered calls with available provider analyses, not
//! arbitrary reconstructed HIR or the cache-read failures described above.

use super::{
    AnalyzedProgram, BTreeMap, Config, DefId, Diagnostic, DiagnosticPhase, HashMap, HashSet,
    LibraryImportBinding, LibraryInterfaceCache, LibraryResolver, PackageMirLinks, Path, PathBuf,
    TypeId, library_cached_analysis,
};
use crate::library::with_library_cached_analysis_and_locale_mut;
use crate::specialize_support::{
    bindings_are_concrete, cross_module_unspecialized_diagnostic,
    filter_call_type_args_for_instance, find_hir_function, generic_numeric_params,
    infer_concrete_call, is_uninstantiated_numeric_template, rehome_bindings_for_target,
    run_numeric_concrete_gates,
};
use radix_module::DiagnosticConvert;
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_expr, walk_expr_mut, walk_item, walk_item_mut,
};
use radix_module::hir::{HirExpression, HirExpressionKind, HirItem, HirItemKind, HirTypeParam};
use radix_module::semantic::RadixLane;
use radix_module::semantic::passes::air_specialize::{
    AirInstanceKey, AirSpecializationRequest, SpecializationSelector, has_only_size_params,
    instance_key,
};

use radix_module::semantic::passes::numeric_specialize::materialize_checked;

/// Which template family a discovered cross-module generic call targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TemplateKind {
    /// Generic AIR-lane function template (or its declared backward companion).
    Air,
    /// Non-AIR, non-kernel numeric-generic host function (`float F`, `signed I`, `unsigned U`,
    /// `bits B`, `word W`, `page P`).
    NumericHost,
    /// Portable MIR materializes size-only templates in the defining module.
    SizeOnly,
}

impl TemplateKind {
    fn selector(self) -> SpecializationSelector {
        match self {
            Self::Air => SpecializationSelector::AirLane,
            Self::NumericHost => SpecializationSelector::NumericHost,
            Self::SizeOnly => SpecializationSelector::SizeOnly,
        }
    }

    fn require_concrete_sizes(self) -> bool {
        matches!(self, Self::Air | Self::SizeOnly)
    }
}

/// Planned retarget for one cross-module generic call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlannedInstanceCall {
    /// Package synthetic source identity for the materialized concrete instance.
    pub(super) target: DefId,
    /// Whether the materialized instance still carries unspecialized `size` parameters.
    pub(super) has_residual_size_params: bool,
}

/// One namespace call into a generic AIR or numeric-host target, with everything needed to
/// plan its concrete instance.
#[derive(Clone)]
struct NamespaceGenericCall {
    /// Template family of the target declaration.
    kind: TemplateKind,
    /// Display spelling for `SEM011 numeric_param_cross_module_unspecialized` diagnostics.
    callee_name: String,
    /// Unit owning the call site; the instance retarget is recorded against
    /// this path plus the enclosing function and call identity.
    caller_path: PathBuf,
    /// Enclosing top-level item `DefId`, or `None` for the unit's `entry` block.
    caller_def: Option<DefId>,
    /// Identity of the whole call expression; the later rewrite keys on it.
    call_id: radix_module::hir::HirId,
    /// Span of the whole call expression, for diagnostics and instance planning.
    call_span: radix_module::lexer::Span,
    /// The linker's namespace synthetic id the call resolves to before any
    /// instance planning.
    old_target: DefId,
    /// Module path owning the template: a sibling unit or a linked-library
    /// body.
    target_path: PathBuf,
    /// The template's `DefId` in its owning module's HIR.
    target_def: DefId,
    /// The template's declared generic parameters, in declaration order.
    target_params: Vec<HirTypeParam>,
    /// The caller's typecheck record matched by call identity, or an inferred
    /// record; `None` means the call must bind through explicit arguments alone.
    resolved: Option<radix_types::ResolvedGenericCall>,
    /// Explicit generic argument `TypeId`s in the caller's table; empty when
    /// the call relied on inference.
    explicit_args: Vec<TypeId>,
    /// Snapshot of the caller's type table: the witness source rehoming
    /// reads from.
    caller_types: std::sync::Arc<radix_types::TypeTableSnapshot>,
    /// Clone of the caller's interner, needed to resolve size-parameter
    /// symbols while rebuilding witnesses in the provider's table.
    caller_interner: std::sync::Arc<radix_module::lexer::Interner>,
    /// Owning linked-library import when the target is a linked-library body
    /// (`None` for in-package sibling targets).
    library: Option<LibraryImportBinding>,
    /// The generic AIR primal template when this call targets a declared
    /// `@ radix backward` companion (`None` for direct template calls).
    companion_primal: Option<DefId>,
}

/// Discover package namespace calls that target generic AIR or numeric-host functions
/// in sibling units and linked libraries, materialize their concrete provider-owned
/// instances, and assign each instance a package synthetic source identity.
///
/// Call after namespace targets and source rows exist, before namespace-call rewriting.
/// Call-site spans and resolved-generic rows must still describe the original caller HIR.
/// An empty discovered set succeeds without specialization. Recognized requests must
/// materialize and pass concrete gates before the driver continues to lowering.
///
/// Presence of a resolved row or explicit arguments is preflighted before provider mutation;
/// count/sort/import checks happen later and may extend provider arenas even on failure.
/// There is no rollback of analyses, library cache entries, link rows, or the synthetic cursor.
/// The caller must abandon the failed preparation rather than use these as a complete plan.
///
/// # Errors
/// Returns `GAS001` findings for missing bindings, failed witness rehoming, missing
/// requested instances, or missing requested library companions, together with collected
/// cache-mutation and concrete-gate diagnostics. Discovery cache-read failures are skipped,
/// not added to this batch. Some findings are per call, others per requested key.
///
/// # Panics
/// Source type/index IDs must be valid in their captured tables and symbols must belong
/// to the captured interner. Witness import delegates to arena accessors that can panic
/// for invalid IDs; this planner does not validate an arbitrary reconstructed type graph.
pub(super) fn plan_package_instances(
    package: &mut AnalyzedProgram,
    links: &mut PackageMirLinks,
    config: &Config,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    plan_instances(
        package,
        links,
        config,
        library_resolver,
        library_cache,
        false,
    )
}

pub(super) fn plan_portable_package_instances(
    package: &mut AnalyzedProgram,
    links: &mut PackageMirLinks,
    config: &Config,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    plan_instances(
        package,
        links,
        config,
        library_resolver,
        library_cache,
        true,
    )
}

fn plan_instances(
    package: &mut AnalyzedProgram,
    links: &mut PackageMirLinks,
    config: &Config,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    portable: bool,
) -> Result<(), Vec<Diagnostic>> {
    let max_rounds = package
        .nodes
        .len()
        .saturating_add(links.libraries.len())
        .saturating_mul(8)
        .max(64);
    plan_package_instances_with_limit(
        package,
        links,
        config,
        library_resolver,
        library_cache,
        max_rounds,
        portable,
    )
}

fn plan_package_instances_with_limit(
    package: &mut AnalyzedProgram,
    links: &mut PackageMirLinks,
    config: &Config,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    max_rounds: usize,
    portable: bool,
) -> Result<(), Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let mut converged = false;
    for _ in 0..max_rounds {
        let calls = discover_calls(package, links, library_resolver, library_cache, portable);
        if calls.is_empty() {
            converged = true;
            break;
        }

        // Reject obviously unbound calls before specializing any provider. This is only a
        // presence check: a recorded row can still fail the later count/sort/import checks.
        let mut grouped = BTreeMap::<(PathBuf, TemplateKind), Vec<NamespaceGenericCall>>::new();
        for call in calls {
            if !request_for_call(&call) {
                match call.kind {
                    TemplateKind::Air => errors.push(missing_instance_diagnostic(
                        &call.target_path,
                        if call.library.is_some() {
                            "generic_air_library_instance_missing_concrete_binding"
                        } else {
                            "generic_air_instance_missing_concrete_binding"
                        },
                    )),
                    TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                        errors.push(cross_module_unspecialized_diagnostic(
                            &call.caller_path,
                            call.call_span,
                            call.callee_name.clone(),
                        ));
                    }
                }
                continue;
            }
            grouped
                .entry((call.target_path.clone(), call.kind))
                .or_default()
                .push(call);
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        let before = links.air_calls.len();
        for ((target_path, kind), calls) in grouped {
            // All calls grouped under one target share its kind — sibling unit
            // or linked library — so the first row picks the lane.
            if calls.first().is_some_and(|call| call.library.is_some()) {
                plan_linked_library_instances(
                    &target_path,
                    kind,
                    &calls,
                    config,
                    links,
                    library_resolver,
                    library_cache,
                    &mut errors,
                );
                continue;
            }
            plan_sibling_target_instances(
                &target_path,
                kind,
                &calls,
                config,
                package,
                links,
                &mut errors,
            );
        }

        if !errors.is_empty() {
            return Err(errors);
        }
        if links.air_calls.len() == before {
            break;
        }
    }

    if !converged {
        let remaining = discover_calls(package, links, library_resolver, library_cache, portable);
        for call in remaining {
            match call.kind {
                TemplateKind::Air => errors.push(missing_instance_diagnostic(
                    &call.target_path,
                    "generic_air_instance_specialization_limit_exceeded",
                )),
                TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                    errors.push(cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name,
                    ))
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Materialize concrete provider-owned instances for one in-package sibling
/// target and register every instance under a package synthetic source identity.
///
/// The target's own module stays the owner of substitution and of the
/// concrete-only gates: instances are cloned into its analysis by the
/// semantic specialization pass, the gates are re-run there, and only then
/// are identities recorded for the package link. A target that disappeared
/// after discovery yields `GAS001` rather than silently skipping the calls.
/// The provider arena and HIR may already be extended when a diagnostic is appended. Gate failures do
/// not prevent row registration here; the driver discards the failed preparation.
fn plan_sibling_target_instances(
    target_path: &Path,
    kind: TemplateKind,
    calls: &[NamespaceGenericCall],
    config: &Config,
    package: &mut AnalyzedProgram,
    links: &mut PackageMirLinks,
    errors: &mut Vec<Diagnostic>,
) {
    let Some((_, target)) = package.node_by_path_mut(target_path) else {
        errors.push(missing_instance_diagnostic(
            target_path,
            "generic_air_instance_provider_missing",
        ));
        return;
    };
    let selector = kind.selector();
    let require_concrete_sizes = kind.require_concrete_sizes();
    let mut requests = Vec::with_capacity(calls.len());
    let mut keys = Vec::with_capacity(calls.len());
    for call in calls {
        let Some(bindings) = rehome_bindings_for_target(
            &call.target_params,
            call.resolved.as_ref(),
            &call.explicit_args,
            &call.caller_types,
            &call.caller_interner,
            &mut target.analysis.types,
            &mut target.analysis.interner,
            require_concrete_sizes,
        ) else {
            match kind {
                TemplateKind::Air => errors.push(missing_instance_diagnostic(
                    &call.target_path,
                    "generic_air_instance_type_rehome_failed",
                )),
                TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                    errors.push(cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name.clone(),
                    ))
                }
            }
            continue;
        };
        keys.push(instance_key(
            call.target_def,
            &bindings,
            &target.analysis.types,
            selector,
        ));
        requests.push(AirSpecializationRequest {
            template: call.target_def,
            bindings,
        });
    }
    if !errors.is_empty() || requests.is_empty() {
        return;
    }

    // Gate the owning unit's instances before exposing any package link.
    let locale_pack = target.locale_pack.as_ref().or(config.locale_pack.as_ref());
    let report = match materialize_checked(
        &mut target.analysis.hir,
        &mut target.analysis.radix_lanes,
        &mut target.analysis.types,
        &mut target.analysis.interner,
        &target.analysis.resolver,
        locale_pack,
        &target.analysis.local_constant_facts,
        &requests,
        selector,
        false,
    ) {
        Ok(report) => report,
        Err(found) => {
            let file = target_path.display().to_string();
            errors.extend(
                found
                    .iter()
                    .map(|error| Diagnostic::from_semantic_error(&file, "", error)),
            );
            return;
        }
    };
    report.transfer_tensor_edge_policies(
        &mut target.analysis.tensor_edge_policies,
        &target.analysis.hir,
        &mut target.analysis.types,
        &target.analysis.interner,
        &target.analysis.resolver,
        locale_pack,
    );
    report.transfer_control_destinations(&mut target.analysis.presentation.loops);
    let instance_by_key = report
        .instance_defs
        .iter()
        .cloned()
        .collect::<HashMap<_, _>>();
    for (call, key) in calls.iter().zip(&keys) {
        if !instance_by_key.contains_key(key) {
            // The specialization pass reported no concrete def for this
            // requested key; the caller must not lower a call into an
            // unspecialized template.
            match kind {
                TemplateKind::Air => errors.push(missing_instance_diagnostic(
                    target_path,
                    "generic_air_instance_materialization_failed",
                )),
                TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                    errors.push(cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name.clone(),
                    ))
                }
            }
        }
    }
    if !errors.is_empty() {
        return;
    }

    match kind {
        TemplateKind::Air => run_air_concrete_gates(target_path, &mut target.analysis, errors),
        TemplateKind::NumericHost | TemplateKind::SizeOnly => run_numeric_concrete_gates(
            target_path,
            &mut target.analysis,
            &report,
            config.device_mode,
            config.keep_authored_constants,
            errors,
        ),
    }

    if !errors.is_empty() {
        return;
    }

    let residual_sizes: HashMap<DefId, bool> = report
        .instance_defs
        .iter()
        .map(|(_, instance)| {
            let has_residual = find_hir_function(&target.analysis.hir, *instance)
                .is_some_and(|func| !func.type_params.is_empty());
            (*instance, has_residual)
        })
        .collect();

    // Every materialized instance gets one package synthetic id, allocated
    // from the same cursor that later library lowering uses. Reuse an existing
    // synthetic id when an earlier pass or round already registered this clone.
    for (_, instance) in report.instance_defs {
        links
            .sources
            .entry((target_path.to_path_buf(), instance))
            .or_insert_with(|| {
                let synthetic = DefId(links.next_synthetic);
                links.next_synthetic = links.next_synthetic.saturating_add(1);
                synthetic
            });
    }
    // Then point each call site at its instance's synthetic id, keyed by
    // (caller, call id, old target): two calls to the same namespace member
    // can bind different instances.
    for (call, key) in calls.iter().zip(keys) {
        let Some(instance) = instance_by_key.get(&key).copied() else {
            continue;
        };
        let Some(synthetic) = links
            .sources
            .get(&(target_path.to_path_buf(), instance))
            .copied()
        else {
            continue;
        };
        let has_residual_size_params = residual_sizes.get(&instance).copied().unwrap_or(false);
        links.air_calls.insert(
            (
                call.caller_path.clone(),
                call.caller_def,
                call.call_id,
                call.old_target,
            ),
            PlannedInstanceCall {
                target: synthetic,
                has_residual_size_params,
            },
        );
    }
}

/// Run the concrete-only unroll and AIR-purity gates over an analysis whose
/// ordinary semantic pipeline has already completed.
///
/// Freshly materialized instances never passed these gates (the pipeline ran
/// before they existed), so they are re-run over the whole analysis here; a
/// failing clone surfaces as an ordinary semantic diagnostic. Unroll runs before purity
/// so purity sees the expanded concrete body; purity is still attempted if unroll reports
/// errors. Both passes can mutate HIR/metadata, and findings append without rollback.
/// Diagnostic conversion uses the target path but no source-text payload.
fn run_air_concrete_gates(
    target_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    errors: &mut Vec<Diagnostic>,
) {
    let file = target_path.display().to_string();
    match radix_module::semantic::passes::air_unroll::unroll_with_resolver(
        &mut analysis.hir,
        &mut analysis.presentation,
        &analysis.radix_lanes,
        &mut analysis.interner,
        &analysis.types,
        Some(&analysis.resolver),
    ) {
        Ok(origins) => {
            analysis.air_forward_origins.extend(origins);
        }
        Err(instance_errors) => {
            errors.extend(
                instance_errors
                    .into_iter()
                    .map(|error| Diagnostic::from_semantic_error(&file, "", &error)),
            );
        }
    }
    if let Err(instance_errors) = radix_module::semantic::passes::air_purity::check_with_resolver(
        &mut analysis.hir,
        &mut analysis.radix_lanes,
        &mut analysis.interner,
        &analysis.types,
        Some(&analysis.resolver),
    ) {
        errors.extend(
            instance_errors
                .into_iter()
                .map(|error| Diagnostic::from_semantic_error(&file, "", &error)),
        );
    }
}

/// Apply the call-site-specific synthetic identities after the normal
/// namespace rewrite has converted `module.fn(...)` to `Path(old_synthetic)`.
///
/// The rewrite is keyed by the call's `HirId` and pre-rewrite target, so only
/// the exact planned sites move — a second call to the same namespace member
/// that planned a different instance keeps its own binding. An empty target map does
/// not walk the package. Missing rows and non-path callees are left unchanged, not
/// diagnosed. Explicit generic arguments consumed by specialization are cleared so
/// downstream MIR lowering sees concrete calls.
pub(super) fn rewrite_package_instance_calls(
    package: &mut AnalyzedProgram,
    targets: &HashMap<
        (PathBuf, Option<DefId>, radix_module::hir::HirId, DefId),
        PlannedInstanceCall,
    >,
) {
    if targets.is_empty() {
        return;
    }
    for unit in package.nodes.values_mut() {
        rewrite_analysis_instance_calls(&unit.path, &mut unit.analysis, targets);
    }
}

/// Rewrite generic AIR and numeric-host call targets within one analyzed module
/// (entry, sibling, or library).
pub(super) fn rewrite_analysis_instance_calls(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    targets: &HashMap<
        (PathBuf, Option<DefId>, radix_module::hir::HirId, DefId),
        PlannedInstanceCall,
    >,
) {
    if targets.is_empty() {
        return;
    }
    let mut rewriter = InstanceCallRewriter {
        unit_path,
        current_function: None,
        targets,
        types: &analysis.types,
        interner: &analysis.interner,
        rewritten_rows: Vec::new(),
    };
    rewriter.visit_program_mut(&mut analysis.hir);
    let rewritten_rows = std::mem::take(&mut rewriter.rewritten_rows);
    analysis.types.resolved_generic_calls.extend(rewritten_rows);
}

struct PathCollector(HashSet<DefId>);

impl HirVisitor for PathCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = expr.kind {
            self.0.insert(def_id);
        }
        walk_expr(self, expr);
    }
}

/// Collect every `DefId` referenced by a `Path` expression in `hir`.
pub(super) fn collect_referenced_paths(
    hir: &radix_module::hir::HirModule,
    out: &mut HashSet<DefId>,
) {
    let mut collector = PathCollector(HashSet::new());
    collector.visit_program(hir);
    out.extend(collector.0);
}

/// Collect every `DefId` referenced by a `Path` expression inside `expr`.
pub(super) fn collect_referenced_expr_paths(expr: &HirExpression, out: &mut HashSet<DefId>) {
    let mut collector = PathCollector(HashSet::new());
    collector.visit_expr(expr);
    out.extend(collector.0);
}

/// Remove unreferenced non-kernel numeric/policy host templates from `analysis`,
/// returning the removed items paired with their original indices so library
/// cache callers can restore them after MIR lowering.
pub(super) fn take_unused_numeric_host_templates_in_analysis(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    links: &PackageMirLinks,
    referenced_synthetics: &HashSet<DefId>,
) -> Vec<(usize, radix_module::hir::HirItem)> {
    let templates: HashSet<DefId> = analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            generic_numeric_params(
                &analysis.hir,
                &analysis.radix_lanes,
                &analysis.types,
                &analysis.tensor_edge_policies,
                item.def_id,
                false,
            )
            .map(|_| item.def_id)
        })
        .collect();
    if templates.is_empty() {
        return Vec::new();
    }
    let mut kept = HashSet::new();
    let mut worklist = Vec::new();
    for &template_def in &templates {
        if let Some(synthetic) = links.sources.get(&(unit_path.to_path_buf(), template_def))
            && referenced_synthetics.contains(synthetic)
            && kept.insert(template_def)
        {
            worklist.push(template_def);
        }
    }
    if let Some(entry) = &analysis.hir.entry {
        let mut collector = PathCollector(HashSet::new());
        collector.visit_block(entry);
        for def_id in collector.0 {
            if templates.contains(&def_id) && kept.insert(def_id) {
                worklist.push(def_id);
            }
        }
    }
    let mut template_edges: HashMap<DefId, HashSet<DefId>> = HashMap::new();
    for item in &analysis.hir.items {
        let mut collector = PathCollector(HashSet::new());
        collector.visit_item(item);
        if templates.contains(&item.def_id) {
            template_edges.insert(item.def_id, collector.0);
        } else {
            for def_id in collector.0 {
                if templates.contains(&def_id) && kept.insert(def_id) {
                    worklist.push(def_id);
                }
            }
        }
    }
    while let Some(template_def) = worklist.pop() {
        if let Some(callees) = template_edges.get(&template_def) {
            for &callee in callees {
                if templates.contains(&callee) && kept.insert(callee) {
                    worklist.push(callee);
                }
            }
        }
    }
    let mut retained = Vec::with_capacity(analysis.hir.items.len());
    let mut removed = Vec::new();
    for (idx, item) in analysis.hir.items.drain(..).enumerate() {
        if !templates.contains(&item.def_id) || kept.contains(&item.def_id) {
            retained.push(item);
        } else {
            removed.push((idx, item));
        }
    }
    analysis.hir.items = retained;
    removed
}

/// Restore templates previously removed by [`take_unused_numeric_host_templates_in_analysis`]
/// back into `items` at their original indices.
pub(super) fn restore_numeric_host_templates(
    items: &mut Vec<radix_module::hir::HirItem>,
    removed: Vec<(usize, radix_module::hir::HirItem)>,
) {
    for (idx, item) in removed {
        let pos = idx.min(items.len());
        items.insert(pos, item);
    }
}

/// Remove unreferenced non-kernel numeric-generic host templates from package units after
/// cross-module call rewriting, preserving any template still referenced locally (for example
/// by a generic kernel) or cross-module through its package synthetic definition id.
pub(super) fn prune_unused_numeric_host_templates(
    package: &mut AnalyzedProgram,
    links: &PackageMirLinks,
) {
    let mut referenced_synthetics = HashSet::new();
    for unit in package.nodes.values() {
        collect_referenced_paths(&unit.analysis.hir, &mut referenced_synthetics);
    }

    for unit in package.nodes.values_mut() {
        drop(take_unused_numeric_host_templates_in_analysis(
            &unit.path,
            &mut unit.analysis,
            links,
            &referenced_synthetics,
        ));
    }
}

/// The outcome of planning one linked library's instances: materialized instance defs
/// by key, backward companion identities copied from lane metadata, residual size-param
/// flags, and covered calls.
struct LibraryInstancePlan {
    /// Instance key → concrete HIR instance def in the library analysis.
    instance_by_key: HashMap<AirInstanceKey, DefId>,
    /// Instance def → companion def from its backward lane metadata, when present.
    /// This copies the metadata verbatim, without rejecting `DefId::INVALID` or
    /// establishing that a companion HIR/MIR body has already been generated.
    companions: HashMap<DefId, DefId>,
    /// Instance def → whether the materialized clone still carries unspecialized size parameters.
    residual_sizes: HashMap<DefId, bool>,
    /// The call rows the plan was requested for, paired with their resolved
    /// instance keys. Owned clones: the plan is handed back out of the
    /// cache-mutation closure, so it cannot borrow the caller's call vector.
    planned_calls: Vec<(AirInstanceKey, NamespaceGenericCall)>,
}

/// Materialize concrete instances for package calls into one linked library's
/// generic AIR or numeric-host templates, inside that library's cached analysis.
#[allow(clippy::too_many_arguments)]
fn plan_linked_library_instances(
    target_path: &Path,
    kind: TemplateKind,
    calls: &[NamespaceGenericCall],
    config: &Config,
    links: &mut PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    errors: &mut Vec<Diagnostic>,
) {
    let Some(import) = calls.first().and_then(|call| call.library.clone()) else {
        errors.push(missing_instance_diagnostic(
            target_path,
            "generic_air_library_import_missing",
        ));
        return;
    };

    let mut semantic_errors = Vec::new();
    let result = with_library_cached_analysis_and_locale_mut(
        &import,
        library_resolver,
        library_cache,
        |analysis, library_locale_pack, _| {
            Ok(plan_instances_in_library_analysis(
                target_path,
                kind,
                calls,
                config,
                analysis,
                library_locale_pack,
                &mut semantic_errors,
            ))
        },
    );

    let plan = match result {
        Ok(plan) => plan,
        Err(diagnostic) => {
            errors.push(diagnostic);
            return;
        }
    };
    if !semantic_errors.is_empty() {
        errors.extend(semantic_errors);
        return;
    }

    let mut materialization_missing = false;
    for (key, call) in &plan.planned_calls {
        if !plan.instance_by_key.contains_key(key) {
            match kind {
                TemplateKind::Air => errors.push(missing_instance_diagnostic(
                    target_path,
                    "generic_air_library_instance_materialization_failed",
                )),
                TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                    errors.push(cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name.clone(),
                    ))
                }
            }
            materialization_missing = true;
        }
    }
    if materialization_missing {
        return;
    }

    // Register every materialized instance (including nested-call instances
    // the specialization pass discovered inside the library) and each
    // instance's backward companion under package synthetic source identities.
    // Synthetic ids are handed out in walk order, so walk the std `HashMap`s
    // in `DefId` order, never in their per-process seeded order.
    let mut instances: Vec<DefId> = plan.instance_by_key.values().copied().collect();
    instances.sort_by_key(|instance| instance.0);
    let mut synthetic_of = HashMap::new();
    for instance in &instances {
        let synthetic = *links
            .sources
            .entry((target_path.to_path_buf(), *instance))
            .or_insert_with(|| {
                let synthetic = DefId(links.next_synthetic);
                links.next_synthetic = links.next_synthetic.saturating_add(1);
                synthetic
            });
        synthetic_of.insert(*instance, synthetic);
    }
    let mut companion_synthetic_of = HashMap::new();
    let mut companions: Vec<(DefId, DefId)> =
        plan.companions.iter().map(|(i, c)| (*i, *c)).collect();
    companions.sort_by_key(|(instance, _)| instance.0);
    for (instance, companion) in &companions {
        let synthetic = *links
            .sources
            .entry((target_path.to_path_buf(), *companion))
            .or_insert_with(|| {
                let synthetic = DefId(links.next_synthetic);
                links.next_synthetic = links.next_synthetic.saturating_add(1);
                synthetic
            });
        companion_synthetic_of.insert(*instance, synthetic);
    }

    for (key, call) in plan.planned_calls {
        let Some(instance) = plan.instance_by_key.get(&key).copied() else {
            continue;
        };
        // A call to a declared companion binds the companion's own synthetic
        // id, so a template that carried no backward row fails closed here
        // instead of binding the companion call to the primal instance.
        let target = if call.companion_primal.is_some() {
            if !plan.companions.contains_key(&instance) {
                errors.push(missing_instance_diagnostic(
                    target_path,
                    "generic_air_library_instance_companion_missing",
                ));
                continue;
            }
            companion_synthetic_of[&instance]
        } else {
            synthetic_of[&instance]
        };
        let has_residual_size_params = plan.residual_sizes.get(&instance).copied().unwrap_or(false);
        links.air_calls.insert(
            (
                call.caller_path.clone(),
                call.caller_def,
                call.call_id,
                call.old_target,
            ),
            PlannedInstanceCall {
                target,
                has_residual_size_params,
            },
        );
    }
}

/// Materialize the requested concrete instances inside a linked library's
/// cached analysis and collect any concrete-only gate errors.
fn plan_instances_in_library_analysis(
    target_path: &Path,
    kind: TemplateKind,
    calls: &[NamespaceGenericCall],
    config: &Config,
    analysis: &mut radix_module::driver::AnalyzedModule,
    library_locale_pack: Option<&radix_module::locale::LocalePack>,
    semantic_errors: &mut Vec<Diagnostic>,
) -> LibraryInstancePlan {
    let selector = kind.selector();
    let require_concrete_sizes = kind.require_concrete_sizes();
    let mut requests = Vec::with_capacity(calls.len());
    let mut planned_calls = Vec::with_capacity(calls.len());
    for call in calls {
        let Some(bindings) = rehome_bindings_for_target(
            &call.target_params,
            call.resolved.as_ref(),
            &call.explicit_args,
            &call.caller_types,
            &call.caller_interner,
            &mut analysis.types,
            &mut analysis.interner,
            require_concrete_sizes,
        ) else {
            match kind {
                TemplateKind::Air => semantic_errors.push(missing_instance_diagnostic(
                    target_path,
                    "generic_air_library_instance_type_rehome_failed",
                )),
                TemplateKind::NumericHost | TemplateKind::SizeOnly => {
                    semantic_errors.push(cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name.clone(),
                    ));
                }
            }
            continue;
        };
        // A companion call plans through the primal's template: the key and
        // the request name the primal, and the retarget later picks the
        // instance's generated companion def.
        let template = call.companion_primal.unwrap_or(call.target_def);
        planned_calls.push((
            instance_key(template, &bindings, &analysis.types, selector),
            call.clone(),
        ));
        requests.push(AirSpecializationRequest { template, bindings });
    }
    if !semantic_errors.is_empty() || requests.is_empty() {
        return LibraryInstancePlan {
            instance_by_key: HashMap::new(),
            companions: HashMap::new(),
            residual_sizes: HashMap::new(),
            planned_calls,
        };
    }

    let locale_pack = library_locale_pack.or(config.locale_pack.as_ref());
    let report = match materialize_checked(
        &mut analysis.hir,
        &mut analysis.radix_lanes,
        &mut analysis.types,
        &mut analysis.interner,
        &analysis.resolver,
        locale_pack,
        &analysis.local_constant_facts,
        &requests,
        selector,
        false,
    ) {
        Ok(report) => report,
        Err(found) => {
            let file = target_path.display().to_string();
            semantic_errors.extend(
                found
                    .iter()
                    .map(|error| Diagnostic::from_semantic_error(&file, "", error)),
            );
            return LibraryInstancePlan {
                instance_by_key: HashMap::new(),
                companions: HashMap::new(),
                residual_sizes: HashMap::new(),
                planned_calls,
            };
        }
    };
    report.transfer_tensor_edge_policies(
        &mut analysis.tensor_edge_policies,
        &analysis.hir,
        &mut analysis.types,
        &analysis.interner,
        &analysis.resolver,
        locale_pack,
    );
    report.transfer_control_destinations(&mut analysis.presentation.loops);
    match kind {
        TemplateKind::Air => run_air_concrete_gates(target_path, analysis, semantic_errors),
        TemplateKind::NumericHost | TemplateKind::SizeOnly => run_numeric_concrete_gates(
            target_path,
            analysis,
            &report,
            config.device_mode,
            config.keep_authored_constants,
            semantic_errors,
        ),
    }

    let mut companions = HashMap::new();
    let mut residual_sizes = HashMap::new();
    for (_, instance) in &report.instance_defs {
        if let Some(backward) = analysis.radix_lanes.backward_for(*instance) {
            companions.insert(*instance, backward.companion_def_id);
        }
        let has_residual = find_hir_function(&analysis.hir, *instance)
            .is_some_and(|func| !func.type_params.is_empty());
        residual_sizes.insert(*instance, has_residual);
    }
    LibraryInstancePlan {
        instance_by_key: report.instance_defs.iter().cloned().collect(),
        companions,
        residual_sizes,
        planned_calls,
    }
}

/// Walk every unit's HIR and collect namespace or selective-import calls whose linker
/// target is a generic AIR or numeric-host template in a sibling unit or linked library,
/// keeping each call's resolved-generic row and explicit arguments.
///
/// Calls whose target is neither (plain functions or other generics) are
/// skipped: the ordinary namespace rewrite already handles them. Calls without a source
/// row or matching provider are also skipped, as are library cache-read errors. Linked
/// library companions are recognized through their primal's lane metadata; the sibling
/// branch only recognizes generic AIR function definitions directly.
///
/// Typecheck rows match by call HirId, taking the first match. Parameter-count
/// agreement is not checked during discovery. Each call
/// owns a type-table snapshot and interner clone so provider mutation cannot invalidate
/// its witness source. Library lookup can load/analyze source through the cache.
fn discover_calls(
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    portable: bool,
) -> Vec<NamespaceGenericCall> {
    let mut calls = Vec::new();
    // Synthetic IDs are allocated uniquely by the linker. Build the inverse once per
    // discovery round rather than scanning every source for every call.
    let sources: HashMap<_, _> = links
        .sources
        .iter()
        .map(|((path, def), synthetic)| (*synthetic, (path, *def)))
        .collect();
    for unit in package.nodes.values() {
        discover_unit_calls(
            &unit.path,
            &unit.analysis,
            package,
            links,
            &sources,
            library_resolver,
            library_cache,
            portable,
            &mut calls,
        );
    }
    let libraries: Vec<_> = links
        .libraries
        .iter()
        .map(|lib| (lib.path.clone(), lib.import.clone()))
        .collect();
    for (lib_path, lib_import) in libraries {
        let Ok(analysis) = library_cached_analysis(&lib_import, library_resolver, library_cache)
        else {
            continue;
        };
        let lib_analysis = analysis.clone();
        discover_unit_calls(
            &lib_path,
            &lib_analysis,
            package,
            links,
            &sources,
            library_resolver,
            library_cache,
            portable,
            &mut calls,
        );
    }
    calls
}

/// Collect generic AIR or numeric-host calls from concrete callers in one unit.
fn discover_unit_calls(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    sources: &HashMap<DefId, (&PathBuf, DefId)>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    portable: bool,
    calls: &mut Vec<NamespaceGenericCall>,
) {
    let selective_targets = collect_selective_call_targets(unit_path, analysis, links);
    let mut raw_calls: Vec<(Option<DefId>, RawNamespaceCall)> = Vec::new();

    if let Some(entry) = &analysis.hir.entry {
        let mut collector = NamespaceCallCollector {
            unit_path,
            interner: &analysis.interner,
            links,
            calls: Vec::new(),
        };
        walk_block(&mut collector, entry);
        for raw in collector.calls {
            raw_calls.push((None, raw));
        }
        if !selective_targets.is_empty() {
            let mut selective = SelectiveCallCollector {
                targets: &selective_targets,
                calls: Vec::new(),
            };
            walk_block(&mut selective, entry);
            for raw in selective.calls {
                raw_calls.push((None, raw));
            }
        }
    }

    for item in &analysis.hir.items {
        if let HirItemKind::Function(function) = &item.kind
            && ((analysis.radix_lanes.lane_for(item.def_id) == Some(RadixLane::Air)
                && !function.type_params.is_empty())
                || is_uninstantiated_numeric_template(
                    item,
                    &analysis.radix_lanes,
                    &analysis.types,
                    &analysis.tensor_edge_policies,
                )
                || (portable && has_only_size_params(function)))
        {
            // Uninstantiated generic AIR and numeric-generic templates are not concrete
            // callers; only materialized concrete clones contribute cross-module requests.
            continue;
        }
        let caller_def = Some(item.def_id);
        let mut collector = NamespaceCallCollector {
            unit_path,
            interner: &analysis.interner,
            links,
            calls: Vec::new(),
        };
        walk_item(&mut collector, item);
        for raw in collector.calls {
            raw_calls.push((caller_def, raw));
        }
        if !selective_targets.is_empty() {
            let mut selective = SelectiveCallCollector {
                targets: &selective_targets,
                calls: Vec::new(),
            };
            walk_item(&mut selective, item);
            for raw in selective.calls {
                raw_calls.push((caller_def, raw));
            }
        }
    }

    // Most resolved calls need no inference. Share their immutable caller arenas instead of
    // copying the whole unit for each call. Inference still gets a private working copy.
    let mut shared_caller = None;
    for (caller_def, raw) in raw_calls {
        if links.air_calls.contains_key(&(
            unit_path.to_path_buf(),
            caller_def,
            raw.call_id,
            raw.old_target,
        )) {
            continue;
        }
        // Reverse lookup, synthetic id → owning (path, def).
        let Some(&(target_path, target_def)) = sources.get(&raw.old_target) else {
            continue;
        };
        let mut library = None;
        let mut companion_primal = None;
        let (kind, target_params, target_fn_opt, target_types, target_interner) =
            if let Some(target_node) = package.node_by_path(target_path).map(|(_, node)| node) {
                let (kind, target_params) = if let Some(params) = generic_air_params(
                    &target_node.analysis.hir,
                    &target_node.analysis.radix_lanes,
                    target_def,
                ) {
                    (TemplateKind::Air, params)
                } else if let Some(params) = generic_numeric_params(
                    &target_node.analysis.hir,
                    &target_node.analysis.radix_lanes,
                    &target_node.analysis.types,
                    &target_node.analysis.tensor_edge_policies,
                    target_def,
                    false,
                ) {
                    (TemplateKind::NumericHost, params)
                } else if let Some(params) =
                    size_only_params(&target_node.analysis.hir, target_def, portable)
                {
                    (TemplateKind::SizeOnly, params)
                } else {
                    continue;
                };
                let target_fn = find_hir_function(&target_node.analysis.hir, target_def);
                (
                    kind,
                    target_params,
                    target_fn,
                    &target_node.analysis.types,
                    &target_node.analysis.interner,
                )
            } else {
                let Some(target) = links
                    .libraries
                    .iter()
                    .find(|library| library.path == *target_path)
                    .map(|library| library.import.clone())
                else {
                    continue;
                };
                let Ok(target_analysis) =
                    library_cached_analysis(&target, library_resolver, library_cache)
                else {
                    continue;
                };
                let (kind, params) = if let Some(params) = generic_air_params(
                    &target_analysis.hir,
                    &target_analysis.radix_lanes,
                    target_def,
                ) {
                    (TemplateKind::Air, params)
                } else if let Some(params) = generic_numeric_params(
                    &target_analysis.hir,
                    &target_analysis.radix_lanes,
                    &target_analysis.types,
                    &target_analysis.tensor_edge_policies,
                    target_def,
                    false,
                ) {
                    (TemplateKind::NumericHost, params)
                } else if let Some(params) =
                    size_only_params(&target_analysis.hir, target_def, portable)
                {
                    (TemplateKind::SizeOnly, params)
                } else {
                    let Some(primal) =
                        declared_companion_primal(&target_analysis.radix_lanes, target_def)
                    else {
                        continue;
                    };
                    let Some(params) = generic_air_params(
                        &target_analysis.hir,
                        &target_analysis.radix_lanes,
                        primal,
                    ) else {
                        continue;
                    };
                    companion_primal = Some(primal);
                    (TemplateKind::Air, params)
                };
                library = Some(target);
                let primal_def = companion_primal.unwrap_or(target_def);
                let target_fn = find_hir_function(&target_analysis.hir, primal_def);
                (
                    kind,
                    params,
                    target_fn,
                    &target_analysis.types,
                    &target_analysis.interner,
                )
            };

        let require_concrete_sizes = kind.require_concrete_sizes();
        let mut resolved = analysis
            .types
            .resolved_generic_calls
            .iter()
            .find(|row| row.call_id == Some(raw.call_id))
            .cloned();
        let is_concrete = resolved.as_ref().is_some_and(|row| {
            bindings_are_concrete(&row.bindings, &analysis.types, require_concrete_sizes)
        });
        let (caller_types, caller_interner) =
            if let (false, Some(target_fn)) = (is_concrete, target_fn_opt) {
                let mut types = analysis.types.clone();
                let mut interner = analysis.interner.clone();
                if let Some(inferred) = infer_concrete_call(
                    companion_primal.unwrap_or(target_def),
                    &target_params,
                    target_fn,
                    target_types,
                    target_interner,
                    &raw.explicit_args,
                    &raw.arg_types,
                    if companion_primal.is_some() {
                        None
                    } else {
                        raw.ret_type
                    },
                    &mut types,
                    &mut interner,
                    raw.call_span,
                    raw.call_id,
                    require_concrete_sizes,
                ) {
                    resolved = Some(inferred);
                }
                (
                    std::sync::Arc::new(types.snapshot()),
                    std::sync::Arc::new(interner),
                )
            } else {
                shared_caller
                    .get_or_insert_with(|| {
                        (
                            std::sync::Arc::new(analysis.types.snapshot()),
                            std::sync::Arc::new(analysis.interner.clone()),
                        )
                    })
                    .clone()
            };

        let callee_name = target_fn_opt.map_or_else(
            || raw.callee_name.clone(),
            |func| {
                if raw.callee_name.is_empty() {
                    target_interner.resolve(func.name).to_owned()
                } else {
                    raw.callee_name.clone()
                }
            },
        );
        calls.push(NamespaceGenericCall {
            kind,
            callee_name,
            caller_path: unit_path.to_path_buf(),
            caller_def,
            call_id: raw.call_id,
            call_span: raw.call_span,
            old_target: raw.old_target,
            target_path: target_path.clone(),
            target_def,
            target_params,
            resolved,
            explicit_args: raw.explicit_args,
            caller_types,
            caller_interner,
            library,
            companion_primal,
        });
    }
}

fn size_only_params(
    hir: &radix_module::hir::HirModule,
    def: DefId,
    portable: bool,
) -> Option<Vec<HirTypeParam>> {
    if !portable {
        return None;
    }
    let function = find_hir_function(hir, def)?;
    has_only_size_params(function).then(|| function.type_params.clone())
}

fn collect_selective_call_targets(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    links: &PackageMirLinks,
) -> HashMap<DefId, (DefId, String)> {
    let mut map = HashMap::new();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        for imported in &import.items {
            let member = analysis.interner.resolve(imported.name).to_owned();
            if let Some(synthetic) = links
                .calls
                .get(&(unit_path.to_path_buf(), imported.def_id, member.clone()))
                .copied()
            {
                map.insert(imported.def_id, (synthetic, member));
            }
        }
    }
    map
}

struct SelectiveCallCollector<'a> {
    targets: &'a HashMap<DefId, (DefId, String)>,
    calls: Vec<RawNamespaceCall>,
}

impl HirVisitor for SelectiveCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, explicit_args, args, _) = &expr.kind
            && let HirExpressionKind::Path(def_id) = callee.kind
            && let Some((old_target, callee_name)) = self.targets.get(&def_id)
        {
            self.calls.push(RawNamespaceCall {
                call_id: expr.id,
                call_span: expr.span,
                old_target: *old_target,
                callee_name: callee_name.clone(),
                explicit_args: explicit_args.clone(),
                arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                ret_type: expr.ty,
            });
        }
        walk_expr(self, expr);
    }
}

/// The generic AIR primal owning a declared backward companion def, when the
/// companion's own `DefId` names a `@ radix backward` row.
fn declared_companion_primal(
    lanes: &radix_module::semantic::RadixLaneMetadata,
    companion_def: DefId,
) -> Option<DefId> {
    lanes.iter_backward().find_map(|(primal, backward)| {
        (backward.companion_def_id == companion_def).then_some(primal)
    })
}

/// One namespace call before any instance planning, as collected from HIR.
#[derive(Clone)]
pub(super) struct RawNamespaceCall {
    /// Identity of the whole call expression.
    pub(super) call_id: radix_module::hir::HirId,
    /// Span of the whole call expression.
    pub(super) call_span: radix_module::lexer::Span,
    /// Synthetic id the linker assigned to the namespace member.
    pub(super) old_target: DefId,
    /// Human-readable callee spelling for diagnostics (e.g. `math.scale` or `scale`).
    pub(super) callee_name: String,
    /// Explicit generic argument `TypeId`s in the caller's table; empty means no
    /// explicit arguments, not necessarily a nongeneric callee.
    pub(super) explicit_args: Vec<TypeId>,
    /// Substituted caller argument types at this call site (`None` when untyped).
    pub(super) arg_types: Vec<Option<TypeId>>,
    /// Substituted caller result type at this call site (`None` when untyped).
    pub(super) ret_type: Option<TypeId>,
}

/// HIR visitor collecting every namespace call in one unit: a call whose
/// callee is a member of an imported path (`module.fn(...)`, in either the
/// field form or the method-call form) and whose member the linker gave a
/// synthetic target. Shared with the kernel-import check in
/// `kernel_import_calls.rs`, which reuses the same collection shape. Bare selective
/// imports and indirect function values have no namespace receiver and are not collected.
/// Nested expressions are still visited after either recognized form is recorded.
pub(super) struct NamespaceCallCollector<'a> {
    /// Caller path using the same normalization as the link-table keys.
    pub(super) unit_path: &'a Path,
    /// Interner paired with the visited HIR, used to recover namespace member names.
    pub(super) interner: &'a radix_module::lexer::Interner,
    /// Completed namespace planning; `calls` maps import definitions/names to targets.
    pub(super) links: &'a PackageMirLinks,
    /// Append-only results in HIR traversal order; initialize empty for one fresh walk.
    /// No deduplication or generic/AIR classification is performed by this visitor.
    pub(super) calls: Vec<RawNamespaceCall>,
}

impl HirVisitor for NamespaceCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        // Only trust names already present in the link plan. A syntactically similar
        // object field call must not become a package function by spelling alone.
        if let HirExpressionKind::Call(callee, explicit_args, args, _) = &expr.kind
            && let HirExpressionKind::Field(receiver, method) = &callee.kind
            && let HirExpressionKind::Path(import_def) = receiver.kind
        {
            let method = self.interner.resolve(*method);
            if let Some(old_target) = self
                .links
                .calls
                .get(&(self.unit_path.to_path_buf(), import_def, method.to_owned()))
                .copied()
            {
                self.calls.push(RawNamespaceCall {
                    call_id: expr.id,
                    call_span: expr.span,
                    old_target,
                    callee_name: method.to_owned(),
                    explicit_args: explicit_args.clone(),
                    arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                    ret_type: expr.ty,
                });
            }
        }
        // Method form: a method call whose receiver is the imported path
        // itself, i.e. the same member reached with method syntax.
        if let HirExpressionKind::MethodCall(receiver, method, explicit_args, args, _) = &expr.kind
            && let HirExpressionKind::Path(import_def) = receiver.kind
        {
            let method = self.interner.resolve(*method);
            if let Some(old_target) = self
                .links
                .calls
                .get(&(self.unit_path.to_path_buf(), import_def, method.to_owned()))
                .copied()
            {
                self.calls.push(RawNamespaceCall {
                    call_id: expr.id,
                    call_span: expr.span,
                    old_target,
                    callee_name: method.to_owned(),
                    explicit_args: explicit_args.clone(),
                    arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                    ret_type: expr.ty,
                });
            }
        }
        // Recording the outer call must not hide namespace calls in its arguments.
        walk_expr(self, expr);
    }
}

/// The declared generic parameters of `def_id` when it names a function on
/// the AIR lane that still carries type parameters — a generic AIR template.
/// `None` for anything else (plain function, non-AIR generic, non-function).
fn generic_air_params(
    hir: &radix_module::hir::HirModule,
    lanes: &radix_module::semantic::RadixLaneMetadata,
    def_id: DefId,
) -> Option<Vec<HirTypeParam>> {
    if lanes.lane_for(def_id) != Some(RadixLane::Air) {
        return None;
    }
    hir.items.iter().find_map(|item| {
        if item.def_id != def_id {
            return None;
        }
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        (!function.type_params.is_empty()).then(|| function.type_params.clone())
    })
}

/// Whether the call carries anything a specialization request can be built
/// from: a resolved generic row or explicit generic arguments. A call with
/// neither cannot name its concrete instance and fails closed in the
/// planner.
fn request_for_call(call: &NamespaceGenericCall) -> bool {
    call.resolved.is_some() || !call.explicit_args.is_empty()
}

/// The shared `GAS001` diagnostic: one message, the per-failure `issue` arg,
/// and the target module's file.
fn missing_instance_diagnostic(path: &Path, issue: &'static str) -> Diagnostic {
    let id = match issue {
        "generic_air_library_import_missing" => {
            radix_module::diagnostics::DiagnosticId::GenericAirLibraryImportMissing
        }
        _ => radix_module::diagnostics::DiagnosticId::GenericAirInstanceProviderMissing,
    };
    Diagnostic::from_id_bridged_with_message(
        id,
        "generic AIR call has no concrete analyzed template instance",
    )
    .with_phase(DiagnosticPhase::Analysis)
    .with_file(path.display().to_string())
}

/// Rewrites namespace-call callees to their instance synthetic ids, after
/// the plain namespace rewrite has already reduced `module.fn(...)` to a
/// path call.
struct InstanceCallRewriter<'a> {
    /// Caller path exactly as recorded during discovery.
    unit_path: &'a Path,
    /// Enclosing item definition id (`None` when inside `entry`).
    current_function: Option<DefId>,
    /// `(caller path, caller def, call HirId, old callee)` to planned target.
    /// Absence preserves the original target, including calls outside discovery's subset.
    targets:
        &'a HashMap<(PathBuf, Option<DefId>, radix_module::hir::HirId, DefId), PlannedInstanceCall>,
    /// Caller type table for filtering consumed explicit generic arguments.
    types: &'a radix_types::TypeTable,
    /// Caller interner for filtering consumed explicit generic arguments.
    interner: &'a radix_module::lexer::Interner,
    rewritten_rows: Vec<radix_types::ResolvedGenericCall>,
}

impl HirVisitorMut for InstanceCallRewriter<'_> {
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        let saved = self.current_function;
        self.current_function = Some(item.def_id);
        walk_item_mut(self, item);
        self.current_function = saved;
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Only `Call(Path(target))` shapes are rewritten. The call's `HirId`
        // plus the pre-rewrite target identify which planned instance this
        // site binds; any other callee is left alone.
        if let HirExpressionKind::Call(callee, type_args, _, _) = &mut expr.kind
            && let HirExpressionKind::Path(old_target) = &mut callee.kind
            && let Some(planned) = self
                .targets
                .get(&(
                    self.unit_path.to_path_buf(),
                    self.current_function,
                    expr.id,
                    *old_target,
                ))
                .copied()
        {
            // The checked row belongs to the generic template. Publish a row for the
            // concrete target without consumed type or policy witnesses, so MIR lowering
            // cannot reintroduce them after the HIR arguments have been cleared.
            // Keep size witnesses only when the instance retains size parameters.
            if let Some(row) = self
                .types
                .resolved_generic_calls
                .iter()
                .rev()
                .find(|row| row.call_id == Some(expr.id))
            {
                let mut row = row.clone();
                row.callee = Some(planned.target);
                row.bindings.retain(|binding| {
                    planned.has_residual_size_params
                        && matches!(binding.witness, radix_types::GenericWitness::Size(_))
                });
                self.rewritten_rows.push(row);
            }
            *old_target = planned.target;
            filter_call_type_args_for_instance(
                type_args,
                planned.has_residual_size_params,
                self.types,
                self.interner,
            );
        }
        walk_expr_mut(self, expr);
    }
}

#[cfg(test)]
#[path = "air_specialize_test.rs"]
mod tests;
