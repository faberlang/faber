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

use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert};
use crate::driver::{AnalyzedModule, Config, praefixum};
use crate::semantic::passes::{float_literal_fold, float_widen, import_target};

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
                Diagnostic::error(format!(
                    "compiled device body {callee} uses {} mode; this build uses {}",
                    found.as_str(),
                    config.device_mode.as_str(),
                ))
                .with_code("SEM008")
                .with_file(name.to_owned())
                .with_arg("issue", "nucleum_fragment_effect")
                .with_arg("reason", "incompatible_body_mode")
                .with_arg("callee", callee)
                .with_arg("expected_mode", config.device_mode.as_str())
                .with_arg("found_mode", found.as_str())
            })
            .collect());
    }
    let float_instances = if !keeps_authored_form(target) {
        let (refuse_cross_module, remove_unused_templates) = match config.cross_module_numeric_specialize {
            crate::driver::CrossModuleNumericSpecializePolicy::RefuseAndPrune => (true, true),
            crate::driver::CrossModuleNumericSpecializePolicy::RefuseAndKeepTemplates => (true, false),
            crate::driver::CrossModuleNumericSpecializePolicy::DeferToPackage => (false, false),
        };
        crate::semantic::passes::numeric_specialize::specialize_with_options(
            &mut unit.hir,
            &unit.resolver,
            &mut unit.radix_lanes,
            &mut unit.types,
            &mut unit.interner,
            target.is_source_language(),
            refuse_cross_module,
            remove_unused_templates,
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
    // Loaded typed HIR is proof input, not permission to reuse a producer's
    // compilation policy. Requalify required device scopes under this build.
    let mut helpers = if config.device_mode == crate::driver::DeviceMode::Eligible {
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
    if target == Target::HirFhir {
        return Ok(());
    }
    let refusals = import_target::check(&unit.hir, &unit.interner, target);
    if !refusals.is_empty() {
        return Err(refusals
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, body, error))
            .collect());
    }
    if keeps_authored_form(target) {
        return Ok(());
    }
    // Lockstep reduction heads parse and analyze but have no lowering yet: compiling
    // and MIR-lowering targets are refused by name here, after the authored forms
    // (Faber source, FHIR artifact) have already returned above.
    if let Some(error) = super::qualify_lockstep::find(&unit.hir) {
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
        let mut device_callables = helpers;
        device_callables.extend(
            unit.radix_lanes
                .iter()
                .filter(|(_, lane)| *lane == crate::driver::RadixLane::Air)
                .map(|(def_id, _)| def_id),
        );
        float_widen::widen(&mut unit.hir, &mut unit.types, &unit.interner, &device_callables);
    }
    praefixum::evaluate(unit, name, body, config.defer_imported_praefixum)
}

#[cfg(test)]
#[path = "qualify_test.rs"]
mod tests;
