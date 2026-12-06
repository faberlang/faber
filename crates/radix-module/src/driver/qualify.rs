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
use crate::driver::{AnalyzedModule, CarriedProviderUnit, Config, ProviderUnit, ProviderUnitView, praefixum};
use crate::semantic::passes::{float_literal_fold, float_widen, helper_demand, import_target};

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
    praefixum::evaluate(unit, name, body, config.defer_imported_praefixum).map_err(|errors| {
        let mut diagnostics = std::mem::take(&mut unit.diagnostics);
        diagnostics.extend(errors);
        diagnostics
    })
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
pub fn qualify_for_target(
    unit: &mut AnalyzedModule,
    config: &Config,
    name: &str,
    body: &str,
) -> Result<(), Vec<Diagnostic>> {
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
                        has_expression_shape_obligations(function, &unit.shape_obligations),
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
            &mut unit.hir,
            &unit.resolver,
            &mut unit.radix_lanes,
            &mut unit.types,
            &mut unit.interner,
            target.is_source_language(),
            refuse_cross_module,
            remove_unused_templates,
            config.locale_pack.as_ref(),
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
        unit.kernel_eligibility.eligible_helpers()
    } else {
        handroll::FxHashSet::default()
    };
    for (key, instance) in &float_instances.instance_defs {
        if helpers.contains(&key.template) {
            helpers.insert(*instance);
        }
    }
    let legality = crate::semantic::passes::kernel_legality::check_with_eligible_helpers(
        &unit.hir,
        &unit.resolver,
        &unit.types,
        &unit.interner,
        &unit.tensor_edge_policies,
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
    #[cfg(feature = "mir-wgsl")]
    if let Ok(stages) = crate::driver::target_bindings::wgsl_stage_bindings(
        &config.target_bindings,
        &unit.hir,
        &unit.resolver,
        &unit.interner,
    ) {
        unit.graphics_stage_roots
            .extend(stages.stages.keys().copied());
    }
    // Authored-form emission keeps a target-native import's binding: the target word is
    // part of the authored source re-emitted verbatim. Compiling targets still refuse a
    // mismatching import below and keep the lockstep refusal after it.
    if keeps_authored_form(target) {
        return Ok(());
    }
    let refusals = import_target::check(&unit.hir, &unit.interner, target);
    if !refusals.is_empty() {
        return Err(refusals
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, body, error))
            .collect());
    }
    crate::semantic::passes::reduction_lockstep_desugar::desugar(&mut unit.hir, &mut unit.types, &mut unit.interner);
    if let Some(error) = qualify_lockstep::find(&unit.hir, target, &unit.types) {
        return Err(vec![Diagnostic::from_semantic_error(name, body, &error)]);
    }
    // Float folding precedes execution so the scratch evaluation view sees the same folded
    // expressions as the eventual backend, unless the caller explicitly preserves them.
    if !config.keep_authored_constants {
        float_literal_fold::fold(&mut unit.hir, &unit.types, &unit.interner);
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
        // Proven helpers are device callables only where a device body demands them. A helper
        // called plainly from host code never gets a device variant, so it belongs to the
        // widened set. A unit with no entry has no host-scope root to tell a plain call from a
        // consumer's device call, so its proved helpers keep per-operation rounding.
        let mut device_callables = if unit.hir.entry.is_some() {
            let demanded = helper_demand::demanded(&unit.hir, &device_roots);
            helpers.intersection(&demanded).copied().collect()
        } else {
            helpers
        };
        device_callables.extend(device_roots);
        float_widen::widen(&mut unit.hir, &mut unit.types, &unit.interner, &device_callables);
    }
    praefixum::evaluate(unit, name, body, config.defer_imported_praefixum)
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
        if let CarriedProviderUnit::Unit(unit) = carried {
            let mut provider = unit
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    let target = config.target;
    let incompatible = provider
        .resolver
        .incompatible_device_body_modes(config.device_mode);
    if !incompatible.is_empty() {
        return Err(incompatible
            .into_iter()
            .map(|(namespace, member, found)| {
                let callee = format!("{}.{}", provider.interner.resolve(namespace), provider.interner.resolve(member));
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
    let original_params: handroll::FxHashMap<_, _> = provider
        .hir
        .items
        .iter()
        .filter_map(|item| {
            if !provider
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
                        has_expression_shape_obligations(function, &provider.shape_obligations),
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
        let mut lanes = crate::semantic::RadixLaneMetadata::default();
        crate::semantic::passes::numeric_specialize::specialize_with_options_and_locale(
            &mut provider.hir,
            &provider.resolver,
            &mut lanes,
            &mut provider.types,
            &mut provider.interner,
            target.is_source_language(),
            refuse_cross_module,
            remove_unused_templates,
            config.locale_pack.as_ref(),
        )
        .map_err(|errors| {
            errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, "", error))
                .collect::<Vec<_>>()
        })?
    } else {
        crate::semantic::passes::air_specialize::AirSpecializationReport::default()
    };
    for (key, instance) in &float_instances.instance_defs {
        let Some((original, has_expression_obligations)) = original_params.get(&key.template) else {
            continue;
        };
        let Some(function) = provider.hir.items.iter().find_map(|item| {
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
        if *has_expression_obligations
            || provider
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
        if let Some(bindings) = provider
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
            provider
                .shape_obligations
                .function_size_bindings
                .insert(*instance, bindings);
        }
        if let Some(relations) = provider
            .shape_obligations
            .functions
            .get(&key.template)
            .cloned()
        {
            provider
                .shape_obligations
                .functions
                .insert(*instance, relations);
        }
    }
    let helpers = handroll::FxHashSet::default();
    let legality = crate::semantic::passes::kernel_legality::check_with_eligible_helpers(
        &provider.hir,
        &provider.resolver,
        &provider.types,
        &provider.interner,
        &provider.tensor_edge_policies,
        &helpers,
    );
    if !legality.errors.is_empty() {
        return Err(legality
            .errors
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, "", error))
            .collect());
    }
    if !keeps_authored_form(target) {
        let refusals = import_target::check(&provider.hir, &provider.interner, target);
        if !refusals.is_empty() {
            return Err(refusals
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, "", error))
                .collect());
        }
        crate::semantic::passes::reduction_lockstep_desugar::desugar(
            &mut provider.hir,
            &mut provider.types,
            &mut provider.interner,
        );
        if let Some(error) = qualify_lockstep::find(&provider.hir, target, &provider.types) {
            return Err(vec![Diagnostic::from_semantic_error(name, "", &error)]);
        }
        if !config.keep_authored_constants {
            float_literal_fold::fold(&mut provider.hir, &provider.types, &provider.interner);
            let device_callables: handroll::FxHashSet<_> = provider
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    radix_hir::HirItemKind::Function(function) if function.is_kernel => Some(item.def_id),
                    _ => None,
                })
                .collect();
            float_widen::widen(&mut provider.hir, &mut provider.types, &provider.interner, &device_callables);
        }
        if qualify_rust_borrow
            && let Err(errors) =
                crate::semantic::qualify_rust_borrow(&provider.hir, &provider.resolver, &provider.types)
        {
            return Err(errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, "", error))
                .collect());
        }
    }
    qualify_provider_units_for_target(&provider.nested, config, qualify_rust_borrow)
}

#[cfg(test)]
#[path = "qualify_test.rs"]
mod tests;
