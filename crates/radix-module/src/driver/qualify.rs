//! Target-dependent qualification of a coherent, successfully analyzed module.
//!
//! Source analysis and loaded-artifact compilation share this boundary before output generation
//! in `driver`. Every target first checks imported device-body modes and required device-scope
//! legality against the consumer's policy. Eligible mode supplies the analyzed helper set;
//! explicit mode supplies none. FHIR then returns without binding imports or changing constants.
//! Other targets check native import bindings; Faber re-emission then preserves authored bodies.
//! Remaining routes fold literal-only float expressions and widen narrow-float host arithmetic
//! to compute in `f64` and round once at the store, unless preservation is requested, then
//! delegate build-time initializer evaluation to `praefixum`.
//!
//! Qualification reads the resolver and semantic side tables from the same analysis as the HIR.
//! It rechecks device legality but does not recompute helper eligibility, establish backend
//! availability, or guarantee successful emission. Device/import refusals return diagnostics
//! before mutation. Float folding and evaluation mutate HIR and evaluation-owned side tables;
//! failed evaluation can leave partial replacements, so an error-bearing module must not reach
//! code generation. Evaluation may execute MIR and temporarily change the process panic hook;
//! this file itself performs no filesystem or external-process work.
//!
//! Package analysis can evaluate neutral providers before analyzing their importers, and can
//! defer import-reaching bodies to linked package evaluation. Loaded units may lack source
//! text; the caller still supplies a name and spans for diagnostics.

#[path = "qualify_lockstep.rs"]
mod qualify_lockstep;

use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert};
use crate::driver::{AnalyzedModule, Config, ProviderUnit, ProviderUnitView, praefixum};
#[cfg(feature = "hir-fhir")]
use crate::semantic::passes::helper_demand;
use crate::semantic::passes::{device_helper_specialize, float_literal_fold, float_widen, import_target};

/// Cross-module host and device demand supplied when qualifying a module inside a package.
#[derive(Debug, Default)]
pub struct PackageFloatDemand {
    /// Unretargetable local functions demanded by an external device root.
    pub external_device_roots: handroll::FxHashSet<radix_hir::DefId>,
    /// Exported local regular functions demanded in device context by an importing module
    /// whose cross-module device calls will be retargeted to any synthesized `<name>__device` clone.
    pub external_device_helpers: handroll::FxHashSet<radix_hir::DefId>,
    /// Local functions reachable from an importer's host context.
    pub external_host_roots: handroll::FxHashSet<radix_hir::DefId>,
    /// Local functions calling an already-cloned imported helper that must be cloned if dual-called.
    pub force_clone_seeds: handroll::FxHashSet<radix_hir::DefId>,
    /// When `true` and the unit has no local entry/tests/external host roots, conservatively
    /// keep all proven eligible helpers at declared device width.
    pub preserve_entryless_helpers: bool,
}

impl PackageFloatDemand {
    /// Default demand context for standalone single-module qualification.
    #[must_use]
    pub fn standalone() -> Self {
        Self {
            external_device_roots: handroll::FxHashSet::default(),
            external_device_helpers: handroll::FxHashSet::default(),
            external_host_roots: handroll::FxHashSet::default(),
            force_clone_seeds: handroll::FxHashSet::default(),
            preserve_entryless_helpers: true,
        }
    }
}

// Numeric specialization assigns fresh expression IDs. Until expression-keyed shape
// obligations are remapped, do not admit runtime-size clones that would lose checks.
fn has_expression_shape_obligations(
    function: &radix_hir::HirFunction,
    obligations: &crate::semantic::ShapeObligationTable,
) -> bool {
    use radix_hir::visit::HirVisitor;
    struct Find<'a> {
        obligations: &'a crate::semantic::ShapeObligationTable,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for Find<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            self.found |= self.obligations.calls.contains_key(&expr.id)
                || self.obligations.call_size_bindings.contains_key(&expr.id)
                || self.obligations.stores.contains_key(&expr.id);
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut find = Find { obligations, found: false };
    find.visit_function(function);
    find.found
}

/// Whether `target` preserves authored constant forms during qualification.
///
/// Faber re-emission and the target-neutral FHIR artifact neither fold floats nor evaluate
/// `praefixum` bodies here. This classification does not bypass device-policy checks; Faber
/// also checks native import bindings. It says nothing about backend availability or whether
/// an earlier caller has already replaced an authored initializer.
#[must_use]
pub fn keeps_authored_form(target: Target) -> bool {
    matches!(target, Target::HirFaber | Target::HirFhir)
}

/// Evaluate the `praefixum` initializers of a unit analyzed for the neutral
/// target, leaving every other qualification step to the consumer.
///
/// Package analysis needs this: an importing module reads the exported
/// constants of its providers while it is analyzed, so a provider's `comptime`
/// constant must have its value before the importer's analysis, even though
/// the importer's own build target is not known yet. Single-unit analysis for
/// the neutral target never calls it.
///
/// The caller must supply a coherently analyzed, semantically admitted unit; this function
/// does not check `config.target`, repeat device/import qualification, or reject preexisting
/// diagnostics. On success those diagnostics remain on `unit`.
///
/// # Errors
///
/// On evaluation/refolding failure, takes the unit's existing diagnostics and returns them
/// followed by new failures. Then `unit.diagnostics` is empty, but successful replacements may
/// remain. With no `runner` feature this succeeds without evaluating bodies; import deferral
/// follows `config.defer_imported_praefixum`. `name` and peeled `body` label new diagnostics.
pub fn evaluate_praefixum_for_importers(
    unit: &mut AnalyzedModule,
    config: &Config,
    name: &str,
    body: &str,
) -> Result<(), Vec<Diagnostic>> {
    let result = praefixum::evaluate(unit, name, body, config.defer_imported_praefixum).map_err(|errors| {
        let mut diagnostics = std::mem::take(&mut unit.diagnostics);
        diagnostics.extend(errors);
        diagnostics
    });
    unit.invalidate_dependency_facts();
    result
}

/// Qualify `unit` for the build target in `config`.
///
/// `name` and `body` give the diagnostics their file and source context; a
/// loaded unit has no source text, so it passes an empty `body` and its
/// diagnostics carry spans only. The caller must keep the unit's HIR, type arena, interner,
/// and semantic facts from the same analysis. In particular, helper eligibility must already
/// reflect semantic analysis; this call checks legality with that set, not a newly inferred one.
/// Existing diagnostics stay on `unit` and are not inspected; only new qualification failures
/// are returned. A successful call can leave deferred bodies unevaluated, and builds without
/// `runner` do not evaluate at all.
///
/// With `config.defer_imported_praefixum` a unit whose `praefixum` sites reach
/// an import is left unevaluated for the package layer, which links the
/// imports (`evaluate_deferred`); without it each such site is refused by name
/// (`praefixum_import_unavailable`).
///
/// # Errors
///
/// Returns diagnostics for incompatible imported device-body modes, illegal required device
/// scopes, refused native import bindings, or failed initializer evaluation/refolding. The
/// first failing phase stops qualification; later phases do not run. Mode and legality checks
/// apply even to FHIR and Faber. Evaluation failures can follow float folding and successful
/// replacements, so an error does not restore the input and must prevent code generation.
/// Borrowed arenas and side tables for the shared target-qualification pipeline.
struct QualifyUnit<'a> {
    hir: &'a mut radix_hir::HirModule,
    presentation: Option<&'a mut radix_hir::HirPresentation>,
    resolver: &'a crate::semantic::Resolver,
    types: &'a mut crate::semantic::TypeTable,
    interner: &'a mut crate::lexer::Interner,
    radix_lanes: &'a mut crate::semantic::RadixLaneMetadata,
    shape_obligations: &'a mut crate::semantic::ShapeObligationTable,
    kernel_eligibility: &'a mut crate::semantic::passes::kernel_eligibility::KernelEligibilityReport,
    tensor_edge_policies: &'a mut radix_hir::TensorEdgePolicyTable,
    provenance: Option<&'a mut crate::semantic::FunctionProvenanceTable>,
    function_facts: Option<&'a mut crate::semantic::FunctionFactTable>,
    graphics_stage_roots: &'a mut handroll::FxHashSet<radix_hir::DefId>,
    /// Marked-local admission facts of this unit; a carried provider brings the
    /// facts computed from its own analysis before the wire dropped presentation.
    local_constant_facts: &'a [crate::semantic::passes::local_constants::LocalConstantFact],
}

/// Shared target-qualification pipeline used by both top-level analyzed units
/// and carried provider units so both enforce the exact same device-mode,
/// numeric-specialization, kernel-legality, native-import, lockstep, and float
/// qualification gates.
fn qualify_unit_pipeline(
    unit: &mut QualifyUnit<'_>,
    config: &Config,
    name: &str,
    body: &str,
    demand: &PackageFloatDemand,
) -> Result<device_helper_specialize::DeviceHelperSpecialization, Vec<Diagnostic>> {
    // Neutral artifacts must not carry compiled device bodies incompatible with the consumer.
    // This check deliberately precedes the FHIR and source-preserving early returns.
    let target = config.target;
    let incompatible = unit
        .resolver
        .incompatible_device_body_modes(config.device_mode);
    if !incompatible.is_empty() {
        return Err(incompatible
            .into_iter()
            .map(|(namespace, member, found)| {
                let callee = format!("{}.{}", unit.interner.resolve(namespace), unit.interner.resolve(member));
                Diagnostic::from_id_bridged_with_message(
                    crate::diagnostics::DiagnosticId::KernelFragmentEffectLowering,
                    format!(
                        "compiled device body {callee} uses {} mode; this build uses {}",
                        found.as_str(),
                        config.device_mode.as_str(),
                    ),
                )
                .with_file(name.to_owned())
                .with_arg("reason", "incompatible_body_mode")
                .with_arg("callee", callee)
                .with_arg("expected_mode", config.device_mode.as_str())
                .with_arg("found_mode", found.as_str())
            })
            .collect());
    }
    if !keeps_authored_form(target) {
        let view_errors =
            crate::semantic::view_qualification::ViewRequirements::collect(unit.hir, unit.types, unit.interner)
                .refusal_errors(target);
        if !view_errors.is_empty() {
            return Err(view_errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, body, error))
                .collect());
        }
    }
    let original_params: handroll::FxHashMap<_, _> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| {
            if !unit
                .shape_obligations
                .function_size_bindings
                .contains_key(&item.def_id)
            {
                return None;
            }
            if let radix_hir::HirItemKind::Function(function) = &item.kind {
                Some((
                    item.def_id,
                    (
                        function.type_params.clone(),
                        has_expression_shape_obligations(function, unit.shape_obligations),
                    ),
                ))
            } else {
                None
            }
        })
        .collect();
    let float_instances = if !keeps_authored_form(target) {
        let (refuse_cross_module, remove_unused_templates) = match config.cross_module_numeric_specialize {
            crate::driver::CrossModuleNumericSpecializePolicy::RefuseAndPrune => (true, true),
            crate::driver::CrossModuleNumericSpecializePolicy::RefuseAndKeepTemplates => (true, false),
            crate::driver::CrossModuleNumericSpecializePolicy::DeferToPackage => (false, false),
        };
        crate::semantic::passes::numeric_specialize::specialize_with_options_and_locale(
            unit.hir,
            unit.resolver,
            unit.radix_lanes,
            unit.types,
            unit.interner,
            target.is_source_language(),
            refuse_cross_module,
            remove_unused_templates,
            config.locale_pack.as_ref(),
            unit.local_constant_facts,
        )
        .map_err(|errors| {
            errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, body, error))
                .collect::<Vec<_>>()
        })?
    } else {
        crate::semantic::passes::air_specialize::AirSpecializationReport::default()
    };
    float_instances.transfer_tensor_edge_policies(
        unit.tensor_edge_policies,
        unit.hir,
        unit.types,
        unit.interner,
        unit.resolver,
        config.locale_pack.as_ref(),
    );
    if let Some(presentation) = &mut unit.presentation {
        float_instances.transfer_control_destinations(&mut presentation.loops);
    }
    for (key, instance) in &float_instances.instance_defs {
        let Some((original, has_expression_obligations)) = original_params.get(&key.template) else {
            continue;
        };
        let Some(function) = unit.hir.items.iter().find_map(|item| {
            if item.def_id != *instance {
                return None;
            }
            if let radix_hir::HirItemKind::Function(function) = &item.kind {
                Some(function)
            } else {
                None
            }
        }) else {
            continue;
        };
        // Keep the missing-witness refusal when refreshed expression IDs would lose checks.
        if *has_expression_obligations
            || unit
                .shape_obligations
                .functions
                .get(&key.template)
                .is_some_and(|relations| {
                    relations
                        .iter()
                        .any(|relation| relation.boundary == crate::semantic::ShapeRelationBoundary::FunctionReturn)
                })
        {
            continue;
        }
        if let Some(bindings) = unit
            .shape_obligations
            .function_size_bindings
            .get(&key.template)
            .cloned()
        {
            let bindings = bindings
                .into_iter()
                .filter_map(|mut binding| {
                    let parameter = original.get(usize::try_from(binding.parameter).ok()?)?;
                    let ordinal = function
                        .type_params
                        .iter()
                        .position(|candidate| candidate.name == parameter.name && candidate.kind == parameter.kind)?;
                    binding.parameter = u32::try_from(ordinal).ok()?;
                    Some(binding)
                })
                .collect();
            unit.shape_obligations
                .function_size_bindings
                .insert(*instance, bindings);
        }
        if let Some(relations) = unit.shape_obligations.functions.get(&key.template).cloned() {
            unit.shape_obligations
                .functions
                .insert(*instance, relations);
        }
    }
    // Loaded typed HIR is proof input, not permission to reuse a producer's
    // compilation policy. Requalify required device scopes under this build.
    let mut helpers = if config.device_mode.infers_local_kernel_helpers() {
        unit.kernel_eligibility
            .device_helpers(unit.hir, unit.types, unit.resolver)
    } else {
        handroll::FxHashSet::default()
    };
    for (key, instance) in &float_instances.instance_defs {
        if helpers.contains(&key.template) {
            helpers.insert(*instance);
        }
    }
    let legality = crate::semantic::passes::kernel_legality::check_with_eligible_helpers(
        unit.hir,
        unit.resolver,
        unit.types,
        unit.interner,
        unit.tensor_edge_policies,
        &helpers,
    );
    if !legality.errors.is_empty() {
        return Err(legality
            .errors
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, body, error))
            .collect());
    }
    // Retain resolved roots for package gates which re-run widening after specialization.
    unit.graphics_stage_roots.clear();
    // Authored-form emission keeps a target-native import's binding: the target word is
    // part of the authored source re-emitted verbatim. Compiling targets still refuse a
    // mismatching import below and keep the lockstep refusal after it.
    if keeps_authored_form(target) {
        return Ok(device_helper_specialize::DeviceHelperSpecialization::default());
    }
    let refusals = import_target::check(unit.hir, unit.interner, target);
    if !refusals.is_empty() {
        return Err(refusals
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, body, error))
            .collect());
    }
    crate::semantic::passes::reduction_lockstep_desugar::desugar(unit.hir, unit.types, unit.interner);
    if let Some(error) = qualify_lockstep::find(unit.hir, target, unit.types) {
        return Err(vec![Diagnostic::from_semantic_error(name, body, &error)]);
    }
    // Float folding precedes execution so the scratch evaluation view sees the same folded
    // expressions as the eventual backend, unless the caller explicitly preserves them.
    if !config.keep_authored_constants {
        float_literal_fold::fold(unit.hir, unit.types, unit.interner);
        // Host float expressions compute in `f64` and round once at the store; device
        // callables keep per-operation rounding, and the evaluation view sees the same form.
        // AIR-lane functions are device callables for this purpose: they lower through
        // the AIR subset, which carries no runtime conversion, so a widened tree's
        // `↦ f64` lifts and `↦ f32` store could never lower. Keeping their authored
        // per-operation rounding is the only form the lane can execute.
        let mut device_roots: handroll::FxHashSet<_> = unit
            .radix_lanes
            .iter()
            .filter(|(_, lane)| *lane == crate::driver::RadixLane::Air)
            .map(|(def_id, _)| def_id)
            .collect();
        device_roots.extend(unit.graphics_stage_roots.iter().copied());
        device_roots.extend(demand.external_device_roots.iter().copied());
        let spec = device_helper_specialize::specialize_for_host_widen(
            &mut device_helper_specialize::SpecializeTables {
                hir: unit.hir,
                types: unit.types,
                interner: unit.interner,
                kernel_eligibility: unit.kernel_eligibility,
                shape_obligations: Some(unit.shape_obligations),
                tensor_edge_policies: Some(unit.tensor_edge_policies),
                provenance: unit.provenance.as_deref_mut(),
            },
            &device_helper_specialize::SpecializeContext {
                device_roots: &device_roots,
                external_device_helpers: &demand.external_device_helpers,
                eligible_helpers: &helpers,
                external_host_roots: &demand.external_host_roots,
                force_clone_seeds: &demand.force_clone_seeds,
                preserve_entryless_helpers: demand.preserve_entryless_helpers,
            },
        );
        float_widen::widen(unit.hir, unit.types, unit.interner, &spec.device_callables);
        if !spec.clones.is_empty()
            && let Some(function_facts) = unit.function_facts.as_deref_mut()
        {
            *function_facts = crate::semantic::analyze_function_facts(unit.hir, unit.types);
        }
        return Ok(spec);
    }
    Ok(device_helper_specialize::DeviceHelperSpecialization::default())
}

#[cfg(feature = "hir-fhir")]
/// Apply only the host-float adaptation to portable HIR and its carried providers.
/// Device callables retain their original arithmetic policy.
#[doc(hidden)]
pub fn widen_portable_host_floats(unit: &mut AnalyzedModule, config: &Config) {
    use crate::hir::{DefId, HirItemKind};
    use handroll::{FxHashMap, FxHashSet};
    type Shared = std::sync::Arc<std::sync::Mutex<ProviderUnit>>;

    fn collect(view: &ProviderUnitView, units: &mut FxHashMap<usize, Shared>) {
        for carried in view.units.values() {
            let super::CarriedProviderUnit::Unit(shared) = carried else {
                continue;
            };
            let key = std::sync::Arc::as_ptr(shared) as usize;
            if units.insert(key, shared.clone()).is_none() {
                let nested = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .nested
                    .clone();
                collect(&nested, units);
            }
        }
    }
    fn roots(lanes: &super::RadixLaneMetadata, graphics: &FxHashSet<DefId>) -> FxHashSet<DefId> {
        let mut roots: FxHashSet<_> = lanes
            .iter()
            .filter(|(_, lane)| *lane == super::RadixLane::Air)
            .map(|(id, _)| id)
            .collect();
        roots.extend(graphics.iter().copied());
        roots
    }
    fn edges(
        hir: &crate::hir::HirModule,
        interner: &crate::lexer::Interner,
        view: &ProviderUnitView,
        roots: &FxHashSet<DefId>,
    ) -> Vec<(Shared, String)> {
        let (_, calls) = helper_demand::demanded_with_imports(hir, roots);
        let mut edges = Vec::new();
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            let Some(super::CarriedProviderUnit::Unit(shared)) = view.get(interner.resolve(import.path)) else {
                continue;
            };
            for binding in &import.items {
                for (id, member) in &calls {
                    if *id != binding.def_id {
                        continue;
                    }
                    let name = if import.selective && member.is_none() {
                        Some(interner.resolve(binding.name))
                    } else if !import.selective {
                        member.map(|name| interner.resolve(name))
                    } else {
                        None
                    };
                    if let Some(name) = name {
                        edges.push((shared.clone(), name.to_owned()));
                    }
                }
            }
        }
        edges
    }
    fn propagate(edges: Vec<(Shared, String)>, demands: &mut FxHashMap<usize, FxHashSet<DefId>>) -> bool {
        let mut changed = false;
        for (shared, name) in edges {
            let key = std::sync::Arc::as_ptr(&shared) as usize;
            let provider = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for item in &provider.hir.items {
                if let HirItemKind::Function(function) = &item.kind
                    && provider.interner.resolve(function.name) == name
                {
                    changed |= demands.entry(key).or_default().insert(item.def_id);
                }
            }
        }
        changed
    }
    fn exported_host_candidates(
        hir: &crate::hir::HirModule,
        interner: &crate::lexer::Interner,
        device_roots: &FxHashSet<DefId>,
    ) -> FxHashSet<DefId> {
        hir.items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Function(function) = &item.kind else {
                    return None;
                };
                if function.is_kernel || device_roots.contains(&item.def_id) {
                    return None;
                }
                let is_public = item.annotations.iter().any(|ann| {
                    crate::syntax::AnnotationFamily::from_symbol(ann.family, interner)
                        == Some(crate::syntax::AnnotationFamily::Public)
                });
                is_public.then_some(item.def_id)
            })
            .collect()
    }
    #[allow(clippy::too_many_arguments)]
    fn widen_unit(
        hir: &mut crate::hir::HirModule,
        types: &mut crate::semantic::TypeTable,
        interner: &mut crate::lexer::Interner,
        eligibility: &mut crate::semantic::passes::kernel_eligibility::KernelEligibilityReport,
        shape_obligations: &mut crate::semantic::ShapeObligationTable,
        tensor_edge_policies: &mut radix_hir::TensorEdgePolicyTable,
        provenance: Option<&mut crate::semantic::FunctionProvenanceTable>,
        function_facts: Option<&mut crate::semantic::FunctionFactTable>,
        resolver: &crate::semantic::Resolver,
        roots: &FxHashSet<DefId>,
        external_host_roots: &FxHashSet<DefId>,
        preserve_entryless_helpers: bool,
        config: &Config,
    ) {
        if !config.keep_authored_constants {
            float_literal_fold::fold(hir, types, interner);
        }
        let helpers = if config.device_mode.infers_local_kernel_helpers() {
            eligibility.device_helpers(hir, types, resolver)
        } else {
            FxHashSet::default()
        };
        let empty = FxHashSet::default();
        let spec = device_helper_specialize::specialize_for_host_widen(
            &mut device_helper_specialize::SpecializeTables {
                hir,
                types,
                interner,
                kernel_eligibility: eligibility,
                shape_obligations: Some(shape_obligations),
                tensor_edge_policies: Some(tensor_edge_policies),
                provenance,
            },
            &device_helper_specialize::SpecializeContext {
                device_roots: roots,
                external_device_helpers: &empty,
                eligible_helpers: &helpers,
                external_host_roots,
                force_clone_seeds: &empty,
                preserve_entryless_helpers,
            },
        );
        float_widen::widen(hir, types, interner, &spec.device_callables);
        if !spec.clones.is_empty()
            && let Some(facts) = function_facts
        {
            *facts = crate::semantic::analyze_function_facts(hir, types);
        }
    }

    let mut units = FxHashMap::default();
    collect(&unit.provider_units, &mut units);
    let mut demands: FxHashMap<usize, FxHashSet<DefId>> = FxHashMap::default();
    let has_root_entry = unit.hir.entry.is_some();
    let mut root_set = roots(&unit.radix_lanes, &unit.graphics_stage_roots);
    // An entry-less top-level artifact can be consumed by an unknown device caller.
    if !has_root_entry && config.device_mode.infers_local_kernel_helpers() {
        root_set.extend(
            unit.kernel_eligibility
                .device_helpers(&unit.hir, &unit.types, &unit.resolver),
        );
    }
    propagate(edges(&unit.hir, &unit.interner, &unit.provider_units, &root_set), &mut demands);
    loop {
        let mut all_edges = Vec::new();
        for (key, shared) in &units {
            let provider = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut device_roots = roots(&provider.radix_lanes, &FxHashSet::default());
            device_roots.extend(demands.get(key).into_iter().flatten().copied());
            all_edges.extend(edges(&provider.hir, &provider.interner, &provider.nested, &device_roots));
        }
        if !propagate(all_edges, &mut demands) {
            break;
        }
    }
    widen_unit(
        &mut unit.hir,
        &mut unit.types,
        &mut unit.interner,
        &mut unit.kernel_eligibility,
        &mut unit.shape_obligations,
        &mut unit.tensor_edge_policies,
        Some(&mut unit.provenance),
        Some(&mut unit.function_facts),
        &unit.resolver,
        &root_set,
        &FxHashSet::default(),
        !has_root_entry,
        config,
    );
    unit.invalidate_dependency_facts();
    for (key, shared) in units {
        let mut provider = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let provider = &mut *provider;
        let mut device_roots = roots(&provider.radix_lanes, &FxHashSet::default());
        device_roots.extend(demands.get(&key).into_iter().flatten().copied());
        let external_host_roots = if has_root_entry {
            exported_host_candidates(&provider.hir, &provider.interner, &device_roots)
        } else {
            FxHashSet::default()
        };
        widen_unit(
            &mut provider.hir,
            &mut provider.types,
            &mut provider.interner,
            &mut provider.kernel_eligibility,
            &mut provider.shape_obligations,
            &mut provider.tensor_edge_policies,
            None,
            None,
            &provider.resolver,
            &device_roots,
            &external_host_roots,
            !has_root_entry,
            config,
        );
    }
}

pub fn qualify_for_target(
    unit: &mut AnalyzedModule,
    config: &Config,
    name: &str,
    body: &str,
) -> Result<(), Vec<Diagnostic>> {
    qualify_for_target_with_demand(unit, config, name, body, &PackageFloatDemand::standalone()).map(|_| ())
}

/// Qualify `unit` for `config`'s target using package-level cross-module host and device demand.
///
/// # Errors
///
/// Returns the same qualification diagnostics as [`qualify_for_target`].
pub fn qualify_for_target_with_demand(
    unit: &mut AnalyzedModule,
    config: &Config,
    name: &str,
    body: &str,
    demand: &PackageFloatDemand,
) -> Result<device_helper_specialize::DeviceHelperSpecialization, Vec<Diagnostic>> {
    let spec = match qualify_unit_pipeline(
        &mut QualifyUnit {
            hir: &mut unit.hir,
            presentation: Some(&mut unit.presentation),
            resolver: &unit.resolver,
            types: &mut unit.types,
            interner: &mut unit.interner,
            radix_lanes: &mut unit.radix_lanes,
            shape_obligations: &mut unit.shape_obligations,
            kernel_eligibility: &mut unit.kernel_eligibility,
            tensor_edge_policies: &mut unit.tensor_edge_policies,
            provenance: Some(&mut unit.provenance),
            function_facts: Some(&mut unit.function_facts),
            graphics_stage_roots: &mut unit.graphics_stage_roots,
            local_constant_facts: &unit.local_constant_facts,
        },
        config,
        name,
        body,
        demand,
    ) {
        Ok(spec) => spec,
        Err(errors) => {
            unit.invalidate_dependency_facts();
            return Err(errors);
        }
    };
    // Numeric specialization can synthesize named callables after the
    // original proof pass. Their missing analysis is not a positive proof.
    unit.kernel_eligibility.cover_synthesized(&unit.hir);
    if keeps_authored_form(config.target) {
        return Ok(spec);
    }
    unit.invalidate_dependency_facts();
    praefixum::evaluate(unit, name, body, config.defer_imported_praefixum)?;
    unit.invalidate_dependency_facts();
    Ok(spec)
}

/// Qualify carried provider units recursively for the consumer's target.
///
/// Loaded portable artifacts carry target-neutral provider arenas that were never
/// qualified for the consumer's target. Each provider is checked and transformed in
/// its own arenas without opening files or mutating shared source memos.
///
/// # Errors
///
/// Returns target-qualification diagnostics for the first failing provider.
pub(super) fn qualify_provider_units_for_target(
    providers: &ProviderUnitView,
    config: &Config,
    qualify_rust_borrow: bool,
) -> Result<(), Vec<Diagnostic>> {
    for (import_path, carried) in &providers.units {
        if let Some(mut provider) = carried.lock_unit_mut() {
            qualify_provider_unit_for_target(&mut provider, config, import_path, qualify_rust_borrow)?;
        }
    }
    Ok(())
}

fn qualify_provider_unit_for_target(
    provider: &mut ProviderUnit,
    config: &Config,
    name: &str,
    qualify_rust_borrow: bool,
) -> Result<(), Vec<Diagnostic>> {
    let mut lane_diagnostics = Vec::new();
    let rust_omit = super::collect_lane_policy_diagnostics(
        &provider.radix_lanes,
        Some(&provider.hir),
        config.target,
        name,
        &mut lane_diagnostics,
        None,
    );
    if lane_diagnostics.iter().any(Diagnostic::is_error) {
        return Err(lane_diagnostics);
    }
    let mut radix_lanes = provider.radix_lanes.clone();
    let mut graphics_stage_roots = handroll::FxHashSet::default();
    qualify_unit_pipeline(
        &mut QualifyUnit {
            hir: &mut provider.hir,
            presentation: None,
            resolver: &provider.resolver,
            types: &mut provider.types,
            interner: &mut provider.interner,
            radix_lanes: &mut radix_lanes,
            shape_obligations: &mut provider.shape_obligations,
            kernel_eligibility: &mut provider.kernel_eligibility,
            tensor_edge_policies: &mut provider.tensor_edge_policies,
            provenance: None,
            function_facts: None,
            graphics_stage_roots: &mut graphics_stage_roots,
            local_constant_facts: &provider.local_constant_facts,
        },
        config,
        name,
        "",
        &PackageFloatDemand::standalone(),
    )
    .map(|_| ())?;
    provider.radix_lanes = radix_lanes;
    provider.kernel_eligibility.cover_synthesized(&provider.hir);
    if !keeps_authored_form(config.target) {
        // Site discovery ignores installed literals, including constants retaining an authored
        // copy, so this also handles providers evaluated earlier for importers.
        let mut unit = AnalyzedModule::from_carried_provider(
            provider,
            crate::runtime_contract::display_tokens::DisplayTokens::latin(),
        );
        unit.hir.entry = provider.hir.entry.clone();
        let result = praefixum::evaluate(&mut unit, name, "", config.defer_imported_praefixum);
        provider.hir = unit.hir;
        provider.types = unit.types;
        provider.interner = unit.interner;
        provider.shape_obligations = unit.shape_obligations;
        result?;
    }
    if !rust_omit.is_empty() {
        provider
            .hir
            .items
            .retain(|item| !rust_omit.contains(&item.def_id));
    }
    if !keeps_authored_form(config.target)
        && qualify_rust_borrow
        && let Err(errors) = crate::semantic::qualify_rust_borrow(&provider.hir, &provider.resolver, &provider.types)
    {
        return Err(errors
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, "", error))
            .collect());
    }
    qualify_provider_units_for_target(&provider.nested, config, qualify_rust_borrow)
}

#[cfg(test)]
#[path = "qualify_test.rs"]
mod tests;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "view_qualification_test.rs"]
mod view_qualification_test;
