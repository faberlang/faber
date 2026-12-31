//! Product feature-availability gate and early target-refusal diagnostics.
//!
//! A known `Target` is not necessarily compiled into this binary. This module maps every
//! variant to product Cargo features before build/emit dispatch; it does not establish that
//! a file, package, build, or run route is supported. Those capabilities belong to command
//! routing and the compiler service tables. This gate uses the product's own feature flags,
//! rather than treating neutral target identity or backend availability as command admission.
//! The exhaustive target match forces review when target identity grows; an unrecognized
//! feature string fails closed.
//!
//! Queries and diagnostic construction are side-effect free. Refusals carry
//! `PKG001:target_not_in_this_build` plus `target` and either `plugin` (for out-of-tree
//! emitter plugins) or `feature` facts; only the exit adapter writes stderr and terminates.
//! Its rendering needs no loaded locale pack, allowing callers
//! to reject unavailable targets before source or locale discovery. `radix-target` owns target
//! names and required-feature metadata; `radix::services` owns reported command capabilities.
//! Keep those contracts separate from this binary's feature test: neither an enum variant nor
//! a capability row substitutes for admission through the product gate.

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use std::fmt::Write as _;

/// Resolve a canonical CLI spelling through the compiler's target registry.
///
/// The returned identity is not proof of compiled-in availability; product admission remains
/// the caller's responsibility. No private backend variants or feature names are repeated here.
pub(crate) fn target_for_cli_spelling(name: &str) -> Option<Target> {
    Target::from_spelling(name)
}

/// Diagnostic issue name for an unavailable product target, carried under code `PKG001`.
///
/// This stable structured argument is independent of the target-specific message and help.
pub const TARGET_NOT_IN_THIS_BUILD: &str = "target_not_in_this_build";

/// Feature-name bucket selecting the experimental/rebuild help text.
///
/// This list controls diagnostic wording only; availability comes from `cfg!` below, not
/// membership here. Feature grouping is also exercised by the target membership tests.
const EXPERIMENTAL_DEFAULT_OFF: [&str; 0] = [];

/// Feature name reported for targets whose package path is gated on `runner`.
const RUNNER_FEATURE: &str = "run";

/// Report this binary's product feature gate for `target`, without probing external tools.
///
/// The stepper needs the `interpreter` feature; Scena uses `run`. Other variants
/// use their required feature, with missing or unknown feature names refused. `true` is not a
/// promise of command-route support or acceptance of a particular program. This query is
/// independent of the feature-name bucket used to select diagnostic help; that bucket is not
/// an authoritative list of defaults or of features enabled in the running binary. In particular,
/// `Target::is_available` is not consulted: compiler identity and this product's feature flags
/// are separate inputs and can report different availability for runner-backed formats.
#[must_use]
pub fn target_compiled_in(target: Target) -> bool {
    match target {
        Target::MirStepper => false,
        Target::MirScena => cfg!(feature = "run"),
        Target::HirRust
        | Target::HirTypeScript
        | Target::HirGo
        | Target::HirSwift
        | Target::HirPython
        | Target::HirC
        | Target::HirFaber
        | Target::HirFhir
        | Target::MirWasm
        | Target::MirAmd
        | Target::MirMetal
        | Target::MirClif => target.required_feature().is_some_and(feature_compiled),
    }
}

/// Translate neutral target feature names into this product crate's compile-time flags.
///
/// Keep the mapping explicit: an unknown string must not accidentally enable a route.
fn feature_compiled(feature: &str) -> bool {
    match feature {
        "hir-faber" => cfg!(feature = "hir-faber"),
        "hir-fhir" => cfg!(feature = "hir-fhir"),
        "mir-clif" => cfg!(feature = "mir-clif"),
        "mir-metal" => cfg!(feature = "mir-metal"),
        _ => false,
    }
}

fn target_refusal_message(target: Target) -> String {
    if let Some(plugin) = target.external_emitter_plugin() {
        return format!(
            "target `{}` is served by the external `{plugin}` emitter plugin",
            target.as_str()
        );
    }
    format!(
        "target `{}` is not compiled into this faber build",
        target.as_str()
    )
}

fn target_refusal_help(target: Target) -> String {
    let name = target.as_str();
    let target_list = match crate::target_catalog::compiled_target_names() {
        Ok(names) if !names.is_empty() => names.join(", "),
        Ok(_) => "no targets".to_owned(),
        Err(_) => "unavailable".to_owned(),
    };
    if let Some(plugin) = target.external_emitter_plugin() {
        return format!(
            "target `{name}` is served by the external `{plugin}` emitter plugin; install it with `faber library install @faberlang/{plugin}`. Targets compiled into this build: {target_list}; run `faber targets` for target details"
        );
    }
    let feature = target.required_feature().unwrap_or(RUNNER_FEATURE);
    let guidance = if EXPERIMENTAL_DEFAULT_OFF.contains(&feature) {
        format!(
            "target `{name}` is experimental and is not part of the official faber release; rebuild faber from source with feature `{feature}`. Targets compiled into this build: {target_list}"
        )
    } else {
        format!(
            "target `{name}` ships in the official faber release; use the official faber release to build or emit it. Targets compiled into this build: {target_list}"
        )
    };
    format!("{guidance}; run `faber targets` for target details")
}

/// Construct an unavailable-target diagnostic with build or plugin guidance and structured identity.
///
/// The caller must first establish unavailability; this constructor does not check it.
/// External emitter plugin targets carry a `plugin` arg naming the out-of-tree binary instead of
/// a Cargo feature. Builtin targets without a required feature are labelled `run` for diagnostic
/// purposes. No output is printed, and help wording is selected by the local feature-name bucket.
/// The feature argument describes rebuild guidance, not a check of the current Cargo flags; even
/// an available target can be passed here and will receive a refusal diagnostic.
#[must_use]
pub fn target_not_in_this_build(target: Target) -> Diagnostic {
    let name = target.as_str();
    let diag = crate::package_diagnostic_error(target_refusal_message(target))
        .with_arg("issue", TARGET_NOT_IN_THIS_BUILD)
        .with_arg("target", name);
    let diag = if let Some(plugin) = target.external_emitter_plugin() {
        diag.with_arg("plugin", plugin)
    } else {
        let feature = target.required_feature().unwrap_or(RUNNER_FEATURE);
        diag.with_arg("feature", feature)
    };
    diag.with_help(target_refusal_help(target))
}

/// Admit a target through this binary's feature gate, without loading or compiling input.
///
/// `Ok(())` establishes only `target_compiled_in(target)`, not backend or toolchain capability.
///
/// # Errors
/// Returns the `PKG001:target_not_in_this_build` diagnostic when this binary
/// does not contain `target`.
pub fn require_target_compiled_in(target: Target) -> Result<(), Diagnostic> {
    if target_compiled_in(target) {
        Ok(())
    } else {
        Err(target_not_in_this_build(target))
    }
}

/// Render the refusal's compact identity, own message, and optional help without a locale pack.
///
/// The shared plain renderer expects an issue-specific reader-pack row for `PKG001` prose.
/// This gate can run before a reader pack is loaded and has no such row, so using that renderer
/// can lose the message and help. Build guidance must remain readable even when source-locale
/// discovery is unavailable. This adapter returns text; only the exit wrapper writes it. The
/// identity still comes from `display_label`, so compact diagnostic consumers retain the same
/// code/issue pair even though prose is rendered locally.
fn render_gate_refusal(diag: &Diagnostic) -> String {
    let label = diag.display_label().unwrap_or_else(|| "PKG001".to_owned());
    let mut out = format!("error[{label}]: {}", diag.message);
    if let Some(help) = &diag.help {
        write!(&mut out, "\n  = help: {help}").ok();
    }
    out
}

/// Print an unavailable-target diagnostic to stderr and terminate with status 69.
///
/// The caller must already know that `target` is unavailable: this adapter does not check
/// the gate. It prints the diagnostic's own message/help without loading a locale pack and
/// exits without unwinding, so stack-owned cleanup guards do not run. Result-returning library
/// routes should use `require_target_compiled_in` and leave termination to their command caller.
pub fn exit_target_not_in_this_build(target: Target) -> ! {
    let diag = target_not_in_this_build(target);
    eprintln!("{}", render_gate_refusal(&diag));
    crate::exit_status::exit_unavailable()
}

#[cfg(test)]
#[path = "target_gate_test.rs"]
mod tests;
