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
//! The later rewrite uses `(caller path, call byte span, old synthetic target)` after ordinary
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

use super::{
    AnalyzedProgram, BTreeMap, DefId, Diagnostic, DiagnosticPhase, HashMap, LibraryImportBinding,
    LibraryInterfaceCache, LibraryResolver, PackageMirLinks, Path, PathBuf, TypeId,
    library_cached_analysis, with_library_cached_analysis_mut,
};
use radix_module::DiagnosticConvert;
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_expr, walk_expr_mut, walk_item, walk_item_mut,
};
use radix_module::hir::{
    HirExpression, HirExpressionKind, HirFunction, HirItem, HirItemKind, HirTypeParam,
};
use radix_module::semantic::{IndexExpr, IndexId, RadixLane, ResolvedGenericBinding, Type};
use radix_module::syntax::GenericParamKind;
use radix_types::{GenericWitness, TypeTable};

/// One namespace call into a generic AIR target, with everything needed to
/// plan its concrete instance.
#[derive(Clone)]
struct NamespaceGenericCall {
    /// Unit owning the call site; the instance retarget is recorded against
    /// this path plus the enclosing function and call span.
    caller_path: PathBuf,
    /// Enclosing top-level item `DefId`, or `None` for the unit's `entry` block.
    caller_def: Option<DefId>,
    /// Span of the whole call expression; the later rewrite keys on it.
    call_span: radix_module::lexer::Span,
    /// Span of the callee (`module.fn` or the receiver); some typecheck rows
    /// record the callee's span instead of the call's, so both are tried.
    callee_span: radix_module::lexer::Span,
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
    /// The caller's typecheck record for this call, when one matched by
    /// span; `None` means the call must bind through its explicit generic
    /// arguments alone (or fails closed if it has none).
    resolved: Option<radix_types::ResolvedGenericCall>,
    /// Explicit generic argument `TypeId`s in the caller's table; empty when
    /// the call relied on inference.
    explicit_args: Vec<TypeId>,
    /// Snapshot of the caller's type table: the witness source rehoming
    /// reads from.
    caller_types: radix_types::TypeTableSnapshot,
    /// Clone of the caller's interner, needed to resolve size-parameter
    /// symbols while rebuilding witnesses in the provider's table.
    caller_interner: radix_module::lexer::Interner,
    /// Owning linked-library import when the target is a linked-library body
    /// (`None` for in-package sibling targets).
    library: Option<LibraryImportBinding>,
    /// The generic AIR primal template when this call targets a declared
    /// `@ radix backward` companion (`None` for direct template calls).
    companion_primal: Option<DefId>,
}

/// Discover package namespace calls that target generic AIR functions (sibling
/// units and linked libraries), materialize their concrete provider-owned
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
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    const MAX_ROUNDS: usize = 16;
    let mut errors = Vec::new();
    for _ in 0..MAX_ROUNDS {
        let calls = discover_calls(package, links, library_resolver, library_cache);
        if calls.is_empty() {
            break;
        }

        // Reject obviously unbound calls before specializing any provider. This is only a
        // presence check: a recorded row can still fail the later count/sort/import checks.
        let mut grouped = BTreeMap::<PathBuf, Vec<NamespaceGenericCall>>::new();
        for call in calls {
            if !request_for_call(&call) {
                errors.push(missing_instance_diagnostic(
                    &call.target_path,
                    if call.library.is_some() {
                        "generic_air_library_instance_missing_concrete_binding"
                    } else {
                        "generic_air_instance_missing_concrete_binding"
                    },
                ));
                continue;
            }
            grouped
                .entry(call.target_path.clone())
                .or_default()
                .push(call);
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        let before = links.air_calls.len();
        for (target_path, calls) in grouped {
            // All calls grouped under one target share its kind — sibling unit
            // or linked library — so the first row picks the lane.
            if calls.first().is_some_and(|call| call.library.is_some()) {
                plan_linked_library_instances(
                    &target_path,
                    &calls,
                    links,
                    library_resolver,
                    library_cache,
                    &mut errors,
                );
                continue;
            }
            plan_sibling_target_instances(&target_path, &calls, package, links, &mut errors);
        }

        if !errors.is_empty() {
            return Err(errors);
        }
        if links.air_calls.len() == before {
            break;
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
    calls: &[NamespaceGenericCall],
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
    let mut requests = Vec::with_capacity(calls.len());
    let mut keys = Vec::with_capacity(calls.len());
    for call in calls {
        let Some(bindings) = request_for_target(call, &mut target.analysis.types) else {
            errors.push(missing_instance_diagnostic(
                &call.target_path,
                "generic_air_instance_type_rehome_failed",
            ));
            continue;
        };
        keys.push(
            radix_module::semantic::passes::air_specialize::AirInstanceKey {
                template: call.target_def,
                witnesses: bindings.iter().map(|binding| binding.witness).collect(),
            },
        );
        requests.push(
            radix_module::semantic::passes::air_specialize::AirSpecializationRequest {
                template: call.target_def,
                bindings,
            },
        );
    }
    if !errors.is_empty() {
        return;
    }
    if requests.is_empty() {
        return;
    }

    // One specialization run for the whole target: the semantic pass clones
    // each requested template once per distinct witness vector and reports
    // the concrete def for each key.
    let report = radix_module::semantic::passes::air_specialize::specialize_requested(
        &mut target.analysis.hir,
        &mut target.analysis.radix_lanes,
        &mut target.analysis.types,
        &mut target.analysis.interner,
        &requests,
    );
    let instance_by_key = report
        .instance_defs
        .iter()
        .cloned()
        .collect::<HashMap<_, _>>();
    for key in &keys {
        if !instance_by_key.contains_key(key) {
            // The specialization pass reported no concrete def for this
            // requested key; the caller must not lower a call into an
            // unspecialized template.
            errors.push(missing_instance_diagnostic(
                target_path,
                "generic_air_instance_materialization_failed",
            ));
        }
    }
    if !errors.is_empty() {
        return;
    }

    run_concrete_gates(target_path, &mut target.analysis, errors);

    // Every materialized instance gets one package synthetic id, allocated
    // from the same cursor that later library lowering uses. Both phases must share
    // that cursor; starting a separate allocator would reuse package identities.
    for (_, instance) in report.instance_defs {
        let synthetic = DefId(links.next_synthetic);
        links.next_synthetic = links.next_synthetic.saturating_add(1);
        links
            .sources
            .insert((target_path.to_path_buf(), instance), synthetic);
    }
    // Then point each call site at its instance's synthetic id, keyed by
    // (caller, span, old target): two calls to the same namespace member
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
        links.air_calls.insert(
            (
                call.caller_path.clone(),
                call.caller_def,
                call.call_span.start,
                call.call_span.end,
                call.old_target,
            ),
            synthetic,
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
fn run_concrete_gates(
    target_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    errors: &mut Vec<Diagnostic>,
) {
    if let Err(instance_errors) = radix_module::semantic::passes::air_unroll::unroll_with_resolver(
        &mut analysis.hir,
        &mut analysis.presentation,
        &analysis.radix_lanes,
        &mut analysis.interner,
        &analysis.types,
        Some(&analysis.resolver),
    ) {
        errors.extend(instance_errors.into_iter().map(|error| {
            Diagnostic::from_semantic_error(&target_path.display().to_string(), "", &error)
        }));
    }
    if let Err(instance_errors) = radix_module::semantic::passes::air_purity::check_with_resolver(
        &mut analysis.hir,
        &mut analysis.radix_lanes,
        &mut analysis.interner,
        &analysis.types,
        Some(&analysis.resolver),
    ) {
        errors.extend(instance_errors.into_iter().map(|error| {
            Diagnostic::from_semantic_error(&target_path.display().to_string(), "", &error)
        }));
    }
}

/// Apply the call-site-specific synthetic identities after the normal
/// namespace rewrite has converted `module.fn(...)` to `Path(old_synthetic)`.
///
/// The rewrite is keyed by the call's span and pre-rewrite target, so only
/// the exact planned sites move — a second call to the same namespace member
/// that planned a different instance keeps its own binding. An empty target map does
/// not walk the package. Missing rows and non-path callees are left unchanged, not
/// diagnosed. This only changes callee definitions; types, spans, and link tables are
/// retained. It does not specialize or validate HIR and performs no I/O.
pub(super) fn rewrite_package_instance_calls(
    package: &mut AnalyzedProgram,
    targets: &HashMap<(PathBuf, Option<DefId>, u32, u32, DefId), DefId>,
) {
    if targets.is_empty() {
        return;
    }
    for unit in package.nodes.values_mut() {
        rewrite_analysis_instance_calls(&unit.path, &mut unit.analysis, targets);
    }
}

/// Rewrite generic AIR call targets within one analyzed module (entry, sibling, or library).
pub(super) fn rewrite_analysis_instance_calls(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    targets: &HashMap<(PathBuf, Option<DefId>, u32, u32, DefId), DefId>,
) {
    if targets.is_empty() {
        return;
    }
    let mut rewriter = InstanceCallRewriter {
        unit_path,
        current_function: None,
        targets,
    };
    rewriter.visit_program_mut(&mut analysis.hir);
}

/// The outcome of planning one linked library's instances: materialized instance defs
/// by key, backward companion identities copied from lane metadata, and covered calls.
/// Companion metadata does not prove that executable derivative bodies exist yet.
struct LibraryInstancePlan {
    /// Instance key → concrete HIR instance def in the library analysis.
    instance_by_key: HashMap<radix_module::semantic::passes::air_specialize::AirInstanceKey, DefId>,
    /// Instance def → companion def from its backward lane metadata, when present.
    /// This copies the metadata verbatim, without rejecting `DefId::INVALID` or
    /// establishing that a companion HIR/MIR body has already been generated.
    companions: HashMap<DefId, DefId>,
    /// The call rows the plan was requested for, paired with their resolved
    /// instance keys. Owned clones: the plan is handed back out of the
    /// cache-mutation closure, so it cannot borrow the caller's call vector.
    planned_calls: Vec<(
        radix_module::semantic::passes::air_specialize::AirInstanceKey,
        NamespaceGenericCall,
    )>,
}

/// Materialize concrete instances for package calls into one linked library's
/// generic AIR templates, inside that library's cached analysis.
///
/// The library body is analyzed HIR in the interface cache, so the same
/// provider-owned specialization contract as the sibling path applies: the
/// callee's module stays the owner of substitution, named unroll, and AIR
/// purity, and each materialized instance (plus its backward companion, when
/// the template declares one) receives a package synthetic source identity
/// the caller's calls are retargeted to. All calls must refer to the same library body;
/// the first import selects the cached analysis. A missing import after discovery is an
/// error. Semantic or cache errors stop registration for this provider, but prior cache/arena
/// mutations remain. A missing companion can fail after instance rows were registered.
fn plan_linked_library_instances(
    target_path: &Path,
    calls: &[NamespaceGenericCall],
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
    let result = with_library_cached_analysis_mut(
        &import,
        library_resolver,
        library_cache,
        |analysis, _| {
            Ok(plan_instances_in_library_analysis(
                target_path,
                calls,
                analysis,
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
    for (key, _) in &plan.planned_calls {
        if !plan.instance_by_key.contains_key(key) {
            errors.push(missing_instance_diagnostic(
                target_path,
                "generic_air_library_instance_materialization_failed",
            ));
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
        let synthetic = DefId(links.next_synthetic);
        links.next_synthetic = links.next_synthetic.saturating_add(1);
        links
            .sources
            .insert((target_path.to_path_buf(), *instance), synthetic);
        synthetic_of.insert(*instance, synthetic);
    }
    let mut companion_synthetic_of = HashMap::new();
    let mut companions: Vec<(DefId, DefId)> =
        plan.companions.iter().map(|(i, c)| (*i, *c)).collect();
    companions.sort_by_key(|(instance, _)| instance.0);
    for (instance, companion) in &companions {
        let synthetic = DefId(links.next_synthetic);
        links.next_synthetic = links.next_synthetic.saturating_add(1);
        links
            .sources
            .insert((target_path.to_path_buf(), *companion), synthetic);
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
        links.air_calls.insert(
            (
                call.caller_path.clone(),
                call.caller_def,
                call.call_span.start,
                call.call_span.end,
                call.old_target,
            ),
            target,
        );
    }
}

/// Materialize the requested concrete instances inside a linked library's
/// cached analysis and collect any concrete-only gate errors. `planned_calls` retains
/// keys even when specialization fails to report an instance; the outer planner checks
/// for those missing keys before allocating identities. It includes nested instances
/// returned by the semantic pass, and discovers companions through updated lane facts.
/// Binding import and gate failures leave earlier arena/HIR mutations in place.
fn plan_instances_in_library_analysis(
    target_path: &Path,
    calls: &[NamespaceGenericCall],
    analysis: &mut radix_module::driver::AnalyzedModule,
    semantic_errors: &mut Vec<Diagnostic>,
) -> LibraryInstancePlan {
    let mut requests = Vec::with_capacity(calls.len());
    let mut planned_calls = Vec::with_capacity(calls.len());
    for call in calls {
        let Some(bindings) = request_for_target(call, &mut analysis.types) else {
            semantic_errors.push(missing_instance_diagnostic(
                target_path,
                "generic_air_library_instance_type_rehome_failed",
            ));
            continue;
        };
        // A companion call plans through the primal's template: the key and
        // the request name the primal, and the retarget later picks the
        // instance's generated companion def.
        let template = call.companion_primal.unwrap_or(call.target_def);
        planned_calls.push((
            radix_module::semantic::passes::air_specialize::AirInstanceKey {
                template,
                witnesses: bindings.iter().map(|binding| binding.witness).collect(),
            },
            call.clone(),
        ));
        requests.push(
            radix_module::semantic::passes::air_specialize::AirSpecializationRequest {
                template,
                bindings,
            },
        );
    }
    if !semantic_errors.is_empty() || requests.is_empty() {
        return LibraryInstancePlan {
            instance_by_key: HashMap::new(),
            companions: HashMap::new(),
            planned_calls,
        };
    }

    let report = radix_module::semantic::passes::air_specialize::specialize_requested(
        &mut analysis.hir,
        &mut analysis.radix_lanes,
        &mut analysis.types,
        &mut analysis.interner,
        &requests,
    );

    // The library's ordinary semantic pipeline has already run; the newly
    // materialized clones must pass the same concrete-only gates before the
    // package lowers the library unit to AIR/MIR.
    run_concrete_gates(target_path, analysis, semantic_errors);

    let mut companions = HashMap::new();
    for (_, instance) in &report.instance_defs {
        if let Some(backward) = analysis.radix_lanes.backward_for(*instance) {
            companions.insert(*instance, backward.companion_def_id);
        }
    }
    LibraryInstancePlan {
        instance_by_key: report.instance_defs.iter().cloned().collect(),
        companions,
        planned_calls,
    }
}

/// Walk every unit's HIR and collect the namespace calls whose linker target
/// is a generic AIR template — a sibling unit's function or a linked-library
/// body — keeping each call's resolved-generic row and explicit arguments.
///
/// Calls whose target is neither (plain functions, non-AIR generics) are
/// skipped: the ordinary namespace rewrite already handles them. Calls without a source
/// row or matching provider are also skipped, as are library cache-read errors. Linked
/// library companions are recognized through their primal's lane metadata; the sibling
/// branch only recognizes generic AIR function definitions directly.
///
/// Typecheck rows match by call or callee byte span alone, taking the first match. Their
/// identity and parameter-count agreement are not checked during discovery. Each call
/// owns a type-table snapshot and interner clone so provider mutation cannot invalidate
/// its witness source. Library lookup can load/analyze source through the cache.
fn discover_calls(
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Vec<NamespaceGenericCall> {
    let mut calls = Vec::new();
    for unit in package.nodes.values() {
        discover_unit_calls(
            &unit.path,
            &unit.analysis,
            package,
            links,
            library_resolver,
            library_cache,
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
            library_resolver,
            library_cache,
            &mut calls,
        );
    }
    calls
}

/// Collect generic AIR calls in one unit (skipping uninstantiated generic AIR templates).
fn discover_unit_calls(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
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
            && analysis.radix_lanes.lane_for(item.def_id) == Some(RadixLane::Air)
            && !function.type_params.is_empty()
        {
            // Uninstantiated generic AIR templates are never lowered directly; only concrete
            // specialized clones are executed and lowered.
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

    for (caller_def, raw) in raw_calls {
        if links.air_calls.contains_key(&(
            unit_path.to_path_buf(),
            caller_def,
            raw.call_span.start,
            raw.call_span.end,
            raw.old_target,
        )) {
            continue;
        }
        // Reverse lookup, synthetic id → owning (path, def).
        let Some((target_path, target_def)) =
            links.sources.iter().find_map(|((path, def), synthetic)| {
                (*synthetic == raw.old_target).then(|| (path.clone(), *def))
            })
        else {
            continue;
        };
        let mut library = None;
        let mut companion_primal = None;
        let (target_params, target_fn_opt, target_types, target_interner) =
            if let Some(target_node) = package.node_by_path(&target_path).map(|(_, node)| node) {
                let Some(target_params) = generic_air_params(
                    &target_node.analysis.hir,
                    &target_node.analysis.radix_lanes,
                    target_def,
                ) else {
                    continue;
                };
                let target_fn = find_hir_function(&target_node.analysis.hir, target_def).cloned();
                (
                    target_params,
                    target_fn,
                    target_node.analysis.types.clone(),
                    target_node.analysis.interner.clone(),
                )
            } else {
                let Some(target) = links
                    .libraries
                    .iter()
                    .find(|library| library.path == target_path)
                    .map(|library| library.import.clone())
                else {
                    continue;
                };
                let Ok(target_analysis) =
                    library_cached_analysis(&target, library_resolver, library_cache)
                else {
                    continue;
                };
                let params = if let Some(params) = generic_air_params(
                    &target_analysis.hir,
                    &target_analysis.radix_lanes,
                    target_def,
                ) {
                    params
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
                    params
                };
                library = Some(target);
                let primal_def = companion_primal.unwrap_or(target_def);
                let target_fn = find_hir_function(&target_analysis.hir, primal_def).cloned();
                (
                    params,
                    target_fn,
                    target_analysis.types.clone(),
                    target_analysis.interner.clone(),
                )
            };

        let mut caller_types_work = analysis.types.clone();
        let mut resolved = analysis
            .types
            .resolved_generic_calls
            .iter()
            .find(|row| row.call_span == raw.call_span || row.call_span == raw.callee_span)
            .cloned();
        let is_concrete = resolved.as_ref().is_some_and(|row| {
            super::air_specialize_infer::bindings_are_concrete(&row.bindings, &caller_types_work)
        });
        if !is_concrete
            && let Some(target_fn) = target_fn_opt.as_ref()
            && let Some(inferred) = super::air_specialize_infer::infer_concrete_call(
                companion_primal.unwrap_or(target_def),
                &target_params,
                target_fn,
                &target_types,
                &target_interner,
                &raw.explicit_args,
                &raw.arg_types,
                if companion_primal.is_some() {
                    None
                } else {
                    raw.ret_type
                },
                &mut caller_types_work,
                &analysis.interner,
                raw.call_span,
            )
        {
            resolved = Some(inferred);
        }

        calls.push(NamespaceGenericCall {
            caller_path: unit_path.to_path_buf(),
            caller_def,
            call_span: raw.call_span,
            callee_span: raw.callee_span,
            old_target: raw.old_target,
            target_path,
            target_def,
            target_params,
            resolved,
            explicit_args: raw.explicit_args,
            caller_types: caller_types_work.snapshot(),
            caller_interner: analysis.interner.clone(),
            library,
            companion_primal,
        });
    }
}

fn find_hir_function(hir: &radix_module::hir::HirModule, def_id: DefId) -> Option<&HirFunction> {
    hir.items.iter().find_map(|item| {
        if item.def_id != def_id {
            return None;
        }
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        Some(&**function)
    })
}

fn collect_selective_call_targets(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    links: &PackageMirLinks,
) -> HashMap<DefId, DefId> {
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
                .get(&(unit_path.to_path_buf(), imported.def_id, member))
                .copied()
            {
                map.insert(imported.def_id, synthetic);
            }
        }
    }
    map
}

struct SelectiveCallCollector<'a> {
    targets: &'a HashMap<DefId, DefId>,
    calls: Vec<RawNamespaceCall>,
}

impl HirVisitor for SelectiveCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, explicit_args, args, _) = &expr.kind
            && let HirExpressionKind::Path(def_id) = callee.kind
            && let Some(&old_target) = self.targets.get(&def_id)
        {
            self.calls.push(RawNamespaceCall {
                call_span: expr.span,
                callee_span: callee.span,
                old_target,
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
    /// Span of the whole call expression.
    pub(super) call_span: radix_module::lexer::Span,
    /// Span of the callee expression (the `module.fn` field or the receiver).
    pub(super) callee_span: radix_module::lexer::Span,
    /// Synthetic id the linker assigned to the namespace member.
    pub(super) old_target: DefId,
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
                    call_span: expr.span,
                    callee_span: callee.span,
                    old_target,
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
                    call_span: expr.span,
                    callee_span: receiver.span,
                    old_target,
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

/// Build one call's specialization bindings against the provider's type
/// table, or `None` when the bindings cannot be expressed there.
///
/// A present resolved-generic row takes precedence, including inferred/defaulted
/// bindings. A malformed present row returns `None`; it does not fall back to explicit
/// arguments. Only an absent row uses explicit arguments, requiring the full parameter
/// count and matching each marker to the next parameter of its sort. Explicit size
/// fallback accepts natural literals only, not named or tuple/shape size markers.
///
/// `None` covers snapshot reconstruction, count, sort, or explicit-marker failures.
/// Importing can extend `target_types` before a later binding fails; no rollback occurs.
/// The importer does not rehome nominal definitions or symbols into a provider interner.
/// General nominal/symbolic witness correctness is not verified here; callers must not
/// infer that `Some` proves every witness is semantically valid in the provider.
///
/// # Panics
/// Invalid source type/index IDs can panic in delegated arena reads; recursive import
/// assumes an acyclic visited type graph. Snapshot reconstruction alone is not a check
/// of all cross-analysis identities.
fn request_for_target(
    call: &NamespaceGenericCall,
    target_types: &mut TypeTable,
) -> Option<Vec<ResolvedGenericBinding>> {
    let source_types = TypeTable::from_snapshot(call.caller_types.clone()).ok()?;
    let params = &call.target_params;
    let mut imported = HashMap::new();
    if let Some(row) = &call.resolved {
        // The recorded row binds positionally against the template's
        // parameters. Whatever caused a count mismatch, guessing a correspondence
        // would attach witnesses to the wrong declaration, so refuse the row.
        if row.bindings.len() != params.len() {
            return None;
        }
        return row
            .bindings
            .iter()
            .zip(params)
            .map(|(binding, param)| {
                let witness =
                    rehome_witness(binding.witness, &source_types, target_types, &mut imported);
                (param.kind == witness_sort(witness)).then_some(ResolvedGenericBinding {
                    name: param.name,
                    source: binding.source,
                    witness,
                })
            })
            .collect();
    }

    if call.explicit_args.len() != params.len() {
        return None;
    }
    // The explicit list binds by marker: a `size` argument fills the next
    // size parameter, an unmarked argument the next type parameter.
    let (size_args, type_args): (Vec<TypeId>, Vec<TypeId>) =
        call.explicit_args.iter().copied().partition(|ty| {
            matches!(source_types.get(*ty), Type::Param(symbol)
                if radix_types::parse_explicit_size(call.caller_interner.resolve(*symbol)).is_some())
        });
    let mut size_args = size_args.into_iter();
    let mut type_args = type_args.into_iter();
    params
        .iter()
        .map(|param| {
            let witness = match param.kind {
                GenericParamKind::Magnitudo => {
                    let ty = size_args.next()?;
                    let Type::Param(symbol) = source_types.get(ty) else {
                        return None;
                    };
                    // Old-artifact fallback: only a natural size has a
                    // literal witness; a shape or a name stays fail-closed.
                    let radix_types::ExplicitSize::Natural(value) =
                        radix_types::parse_explicit_size(call.caller_interner.resolve(*symbol))?
                    else {
                        return None;
                    };
                    GenericWitness::Magnitudo(intern_index_canonical(
                        target_types,
                        IndexExpr::Literal(value),
                    ))
                }
                GenericParamKind::Typus => {
                    let ty = type_args.next()?;
                    GenericWitness::Typus(crate::mir::cli_plan::import_semantic_type(
                        &source_types,
                        target_types,
                        ty,
                        &mut imported,
                    ))
                }
            };
            Some(ResolvedGenericBinding {
                name: param.name,
                source: radix_types::GenericBindingSource::Explicit,
                witness,
            })
        })
        .collect()
}

/// Rebuild a witness's arena entries in the provider's type table.
/// `imported` memoizes caller-type → provider-type translations across the
/// bindings of one request. Type import preserves source nominal IDs and symbols;
/// index import recursively canonicalizes tuples but is not a general arithmetic-ID
/// or parameter-symbol remapper. Valid source arena IDs are required, and neither
/// semantic validity nor provider identity compatibility is checked here.
fn rehome_witness(
    witness: GenericWitness,
    source: &TypeTable,
    target: &mut TypeTable,
    imported: &mut HashMap<TypeId, TypeId>,
) -> GenericWitness {
    match witness {
        GenericWitness::Typus(ty) => GenericWitness::Typus(
            crate::mir::cli_plan::import_semantic_type(source, target, ty, imported),
        ),
        GenericWitness::Magnitudo(index) => {
            GenericWitness::Magnitudo(import_index_canonical(source, target, index))
        }
    }
}

/// Give imported literal/tuple shape indices a content-stable provider representative.
/// Separate callers may allocate equal shapes under different local IDs. Import first
/// creates target index entries; canonicalization then returns an existing equal entry
/// when possible, without deleting those temporary duplicates. Only tuple children are
/// recursively rebuilt by the importer.
fn import_index_canonical(source: &TypeTable, target: &mut TypeTable, index: IndexId) -> IndexId {
    let imported = crate::mir::cli_plan::import_index_expr(source, target, index);
    canonicalize_index(target, imported)
}

/// Recurse through tuple index expressions, canonicalizing every item, so
/// structurally equal tuples return the same representative ID. Non-tuple terms are
/// compared as stored, including any IDs embedded in arithmetic terms; this is not
/// symbolic simplification, and it does not compact duplicate arena entries.
fn canonicalize_index(target: &mut TypeTable, index: IndexId) -> IndexId {
    let expr = target.get_index(index).clone();
    match expr {
        IndexExpr::Tuple(items) => {
            let items = items
                .into_iter()
                .map(|item| canonicalize_index(target, item))
                .collect();
            intern_index_canonical(target, IndexExpr::Tuple(items))
        }
        expr => intern_index_canonical(target, expr),
    }
}

/// Reuse an already-interned equal index expression before interning a fresh
/// one. The scan keeps instance keys content-stable — two callers expressing
/// the same shape with different local ids land on the same key — at the
/// cost of one pass over the provider table's index section per lookup. Equality here
/// is `IndexExpr` equality, not algebraic equivalence; tuple children must already use
/// canonical IDs. Entries whose positions cannot fit in `u32` are skipped.
fn intern_index_canonical(target: &mut TypeTable, expr: IndexExpr) -> IndexId {
    (0..target.index_count())
        .filter_map(|raw| u32::try_from(raw).ok().map(IndexId))
        .find(|id| target.get_index(*id) == &expr)
        .unwrap_or_else(|| target.intern_index(expr))
}

/// The parameter sort a witness satisfies, to check each binding's sort
/// against the declaration's.
fn witness_sort(witness: GenericWitness) -> GenericParamKind {
    match witness {
        GenericWitness::Typus(_) => GenericParamKind::Typus,
        GenericWitness::Magnitudo(_) => GenericParamKind::Magnitudo,
    }
}

/// The shared `GAS001` diagnostic: one message, the per-failure `issue` arg,
/// and the target module's file.
fn missing_instance_diagnostic(path: &Path, issue: &'static str) -> Diagnostic {
    Diagnostic::error("generic AIR call has no concrete analyzed template instance")
        .with_phase(DiagnosticPhase::Analysis)
        .with_code(radix_module::diagnostics::generic_air_specialization_spec().code)
        .with_args(vec![radix_module::diagnostics::DiagnosticArg::new(
            "issue", issue,
        )])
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
    /// `(caller path, caller def, call span start/end in bytes, old callee)` to instance target.
    /// Absence preserves the original target, including calls outside discovery's subset.
    targets: &'a HashMap<(PathBuf, Option<DefId>, u32, u32, DefId), DefId>,
}

impl HirVisitorMut for InstanceCallRewriter<'_> {
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        let saved = self.current_function;
        self.current_function = Some(item.def_id);
        walk_item_mut(self, item);
        self.current_function = saved;
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Only `Call(Path(target))` shapes are rewritten. The span plus the
        // pre-rewrite target identify which planned instance this site
        // binds; any other callee is left alone.
        if let HirExpressionKind::Call(callee, _, _, _) = &mut expr.kind
            && let HirExpressionKind::Path(old_target) = &mut callee.kind
            && let Some(new_target) = self
                .targets
                .get(&(
                    self.unit_path.to_path_buf(),
                    self.current_function,
                    expr.span.start,
                    expr.span.end,
                    *old_target,
                ))
                .copied()
        {
            *old_target = new_target;
        }
        walk_expr_mut(self, expr);
    }
}
