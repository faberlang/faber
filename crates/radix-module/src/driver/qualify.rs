//! Target-dependent qualification of a coherent, successfully analyzed module.
//!
//! Source analysis and loaded-artifact compilation share this boundary before output generation
//! in `driver`. FHIR is target-neutral and bypasses every step. Other targets first check native
//! import bindings; Faber re-emission then returns without changing authored constants.
//! Executable/emitted target routes fold literal-only float expressions unless preservation is
//! requested, then delegate build-time initializer evaluation to `praefixum`.
//!
//! Qualification mutates HIR and evaluation-owned side tables in place. It does not establish
//! backend availability or guarantee successful emission. Refused imports return diagnostics
//! before mutation; evaluation can fail after partial replacements, so an error-bearing module
//! must not reach code generation. Evaluation may execute MIR and temporarily change the process
//! panic hook; this file itself performs no filesystem or external-process work.
//!
//! Package analysis can evaluate neutral providers before analyzing their importers, and can
//! defer import-reaching bodies to linked package evaluation. Loaded units may lack source
//! text; the caller still supplies a name and spans for diagnostics.

use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert};
use crate::driver::{AnalyzedModule, Config, praefixum};
use crate::semantic::passes::{float_literal_fold, import_target};

/// Whether `target` keeps the authored form of constant expressions and
/// `praefixum` bodies (Faber re-emission) or is the neutral artifact itself
/// (FHIR). Neither folds floats nor evaluates anything during target qualification.
/// This is a policy classification, not a backend-availability or evaluation-success check.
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
/// # Errors
///
/// Takes the unit's existing diagnostics and returns them followed by evaluation/refolding
/// failures. On error `unit.diagnostics` is empty, but successful replacements may remain.
/// With no `runner` feature this succeeds without evaluating bodies; import deferral follows
/// `config.defer_imported_praefixum`. `name` and peeled `body` label any new diagnostics.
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
/// and semantic facts from the same analysis. Existing diagnostics stay on `unit`; this
/// function returns only new qualification failures. A successful call can leave deferred
/// bodies unevaluated, and builds without `runner` do not evaluate at all.
///
/// With `config.defer_imported_praefixum` a unit whose `praefixum` sites reach
/// an import is left unevaluated for the package layer, which links the
/// imports (`evaluate_deferred`); without it each such site is refused by name
/// (`praefixum_import_unavailable`).
///
/// # Errors
///
/// Returns the diagnostics of a refused import binding or a `praefixum` site
/// that failed to evaluate; the unit must not reach codegen then.
pub fn qualify_for_target(
    unit: &mut AnalyzedModule,
    config: &Config,
    name: &str,
    body: &str,
) -> Result<(), Vec<Diagnostic>> {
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
    // Loaded typed HIR is proof input, not permission to reuse a producer's
    // compilation policy. Requalify required device scopes under this build.
    let helpers = if config.device_mode == crate::driver::DeviceMode::Eligible {
        unit.kernel_eligibility.eligible_helpers()
    } else {
        handroll::FxHashSet::default()
    };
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
    // Float folding precedes execution so the scratch evaluation view sees the same folded
    // expressions as the eventual backend, unless the caller explicitly preserves them.
    if !config.keep_authored_constants {
        float_literal_fold::fold(&mut unit.hir, &unit.types, &unit.interner);
    }
    praefixum::evaluate(unit, name, body, config.defer_imported_praefixum)
}

#[cfg(test)]
#[path = "qualify_test.rs"]
mod tests;
