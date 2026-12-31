//! Callback hook for deferred compile-time initializer evaluation across package modules.
//!
//! `radix-program` owns package analysis and qualification without depending on the package MIR
//! linker or Cranelift JIT. When `radix-program-mir` is linked with `mir-clif`, it registers its
//! linked evaluator here so deferred `comptime` sites that reach imported definitions evaluate
//! identically to the single-crate layout.

use crate::analyze::{AnalyzedProgramNode, ModuleGraph, ModuleId};
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{AnalyzedModule, Config};
use radix_program_core::discovery::PackageSpec;
use radix_program_core::library::{LibraryInterfaceCache, LibraryResolver};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// The package facts a deferred evaluation links against: analyzed nodes, local import edges,
/// and the build configuration from the same analysis run.
pub struct DeferredLink<'a> {
    /// Package identity/layout retained when constructing a scratch analyzed program.
    pub spec: &'a PackageSpec,
    /// Local import edges used both for effect lookup and for closure membership.
    pub imports: &'a ModuleGraph,
    /// Module templates and evaluated dependency analyses, keyed in the graph's module namespace.
    pub nodes: &'a BTreeMap<ModuleId, AnalyzedProgramNode>,
    /// Lowering policy for the linked evaluation; must match the supplied analyses.
    pub config: &'a Config,
    /// Explicit library lookup policy shared with package analysis; no resolver is guessed here.
    pub library_resolver: &'a LibraryResolver,
}

/// Package-linked deferred `comptime` module evaluator supplied by `radix-program-mir`.
pub type DeferredModuleEvaluator = fn(
    &DeferredLink<'_>,
    &ModuleId,
    &mut AnalyzedModule,
    &Path,
    &str,
    &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>>;

static DEFERRED_EVALUATOR: OnceLock<DeferredModuleEvaluator> = OnceLock::new();

/// Install the process-wide deferred `comptime` module evaluator (idempotent).
pub fn install_deferred_module_evaluator(evaluator: DeferredModuleEvaluator) {
    DEFERRED_EVALUATOR.get_or_init(|| evaluator);
}

fn evaluate_with_slot(
    slot: &OnceLock<DeferredModuleEvaluator>,
    link: &DeferredLink<'_>,
    module: &ModuleId,
    analysis: &mut AnalyzedModule,
    anchor_path: &Path,
    source: &str,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    match slot.get() {
        Some(evaluator) => evaluator(link, module, analysis, anchor_path, source, library_cache),
        None => Err(vec![
            Diagnostic::from_id_bridged_with_message(
                DiagnosticId::PackageBuildFailed,
                "deferred compile-time evaluation requires a registered MIR evaluator",
            )
            .with_file(anchor_path.display().to_string())
            .with_arg("issue", "deferred_comptime_evaluator_unregistered"),
        ]),
    }
}

/// Invoke the installed deferred `comptime` evaluator, failing closed if none is installed.
///
/// # Errors
/// Returns a fail-closed diagnostic when no evaluator has been registered, or propagates
/// diagnostics from the installed package MIR deferred evaluator.
pub fn evaluate_deferred_module(
    link: &DeferredLink<'_>,
    module: &ModuleId,
    analysis: &mut AnalyzedModule,
    anchor_path: &Path,
    source: &str,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    evaluate_with_slot(
        &DEFERRED_EVALUATOR,
        link,
        module,
        analysis,
        anchor_path,
        source,
        library_cache,
    )
}

#[cfg(test)]
#[path = "deferred_comptime_test.rs"]
mod tests;
