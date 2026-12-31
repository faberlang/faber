//! Analyzed-HIR source dispatch, shared rejection gates, and target adapters.
//!
//! `input::CodegenAnalysis` supplies one coherent HIR snapshot with its interner,
//! type arena, resolver, presentation, effects, import uses, shape/provenance facts,
//! and carried provider analyses. The driver establishes successful analysis and
//! target qualification before calling here; a bare HIR value is not that proof.
//! This boundary checks recovery expressions and shared type/leaf restrictions,
//! checks compiled-in target availability, and returns an owned `crate::Output`.
//! Type gates inspect the supplied arena, not just declarations that survive source
//! filtering. Root analysis diagnostics and arena coherence are caller obligations,
//! not revalidated here; provider diagnostics are checked only on paths that use them.
//!
//! Leaf emitters own syntax and target representations. Declaration-only unavailable
//! functions are removed for source targets, but retained with presentation data
//! for Faber re-emission. Rust provider modules are emitted from carried analyses,
//! never reloaded or reanalyzed here. CLI entry points take coherent explicit parts
//! and an already analyzed CLI program, rather than the full analysis carrier.
//!
//! Unsupported input, unavailable features, and provider failures return structured
//! `CodegenError` values; the driver converts them to diagnostics and suppresses
//! output. This module constructs text and local tables, not files or subprocesses.
//! Returned source has not been checked by a target toolchain. Target identity,
//! feature availability, and product build/run/package capability remain distinct.
//!
//! FHIR serialization and MIR-backed outputs are rejected here: their driver paths
//! assemble analyzed artifacts or lower HIR to validated MIR instead. See
//! `crate::driver` for routing and [`input::CodegenAnalysis`] for the input contract.
//! CLI adapters below intentionally have narrower fact inputs than ordinary dispatch;
//! they must not be used as substitutes for compiling an arbitrary analyzed module.

/// Semantic target-coverage vocabulary, shared rather than redefined by emitters.
pub use radix_semantic::coverage;
/// Conversion from analyzed CLI programs to the neutral emitter-facing CLI model.
pub mod cli_ir;
mod console_policy;
/// Structural conversion-coverage classifier; separate from production target admission.
pub mod conversio_coverage;
#[cfg(feature = "hir-faber")]
/// Faber re-emission facade, including locale and presentation adapters.
pub mod faber;
/// Shared generated-name helpers; target declaration catalogs remain with each emitter.
pub(crate) mod hygiene;
/// Read-only analyzed-fact and carried-provider contracts for HIR source emission.
pub mod input;
mod names;
/// Feature-gated structural import/helper/runtime requirement collectors.
pub mod needs;

#[cfg(test)]
mod coherence_test;

#[cfg(test)]
mod coverage_test;

#[cfg(test)]
#[path = "unix_leaf_gate_test.rs"]
mod unix_leaf_gate_test;

#[cfg(test)]
#[path = "indexed_apud_emit_test.rs"]
mod indexed_apud_emit_test;

#[cfg(test)]
#[path = "copy_into_emit_test.rs"]
mod copy_into_emit_test;

#[cfg(test)]
#[path = "bits_type_gate_test.rs"]
mod bits_type_gate_test;

#[cfg(test)]
#[path = "ledger_type_gate_test.rs"]
mod ledger_type_gate_test;
#[cfg(test)]
#[path = "list_window_gate_test.rs"]
mod list_window_gate_test;
#[cfg(test)]
#[path = "lista_lift_gate_test.rs"]
mod lista_lift_gate_test;
#[cfg(test)]
#[path = "ranged_list_gate_test.rs"]
mod ranged_list_gate_test;
#[cfg(test)]
#[path = "tensor_lift_gate_test.rs"]
mod tensor_lift_gate_test;

#[cfg(test)]
#[path = "vector_lift_gate_test.rs"]
mod vector_lift_gate_test;

#[cfg(test)]
#[path = "scalar_math_emit_test.rs"]
mod scalar_math_emit_test;

#[cfg(test)]
#[path = "reduction_binder_conversion_wiring_test.rs"]
mod reduction_binder_conversion_wiring_test;

/// Shared writer, HIR emitter trait, and structured error API from `radix-codegen-shared`.
/// The trait constructs a target artifact; it does not build or execute it.
pub use radix_codegen_shared::{
    CodeWriter, Codegen, CodegenError, HostEmissionOptions, HostEnvironment, HostWorkerCount,
};

/// A valid feature this target has not implemented yet, named by its stable issue.
///
/// The issue carries the shared `_not_yet` suffix, once, so a caller passes the
/// unsuffixed slug.
#[doc(hidden)]
pub fn not_yet(message: impl Into<String>, issue: &'static str) -> CodegenError {
    CodegenError::not_yet(message, vec![DiagnosticArg::new("issue", issue)])
}

/// Conversion emit-arm instrumentation used by focused coverage measurements.
/// This records dedicated versus fallback emission paths, not semantic correctness.
pub use radix_codegen_shared::conversio_arm;
/// Scoped probe controls and records from the shared conversion instrumentation API.
pub use radix_codegen_shared::conversio_arm::{
    ConversioArm, ConversioArmGuard, ConversioArmRecord, conversio_arm_begin, conversio_arm_clear,
    conversio_arm_mark_fallback, conversio_arm_take,
};

use crate::codegen::input::{CodegenAnalysis, CodegenProvider};
use crate::diagnostics::DiagnosticArg;
use crate::hir::HirModule;
use crate::lexer::Interner;
use crate::locale::KeywordSurface;
use crate::semantic::TypeTable;

/// Neutral target identity, leaf support, output mode, and package MIR route vocabulary.
/// Definitions live in `radix-target`; an identity alone does not imply a compiled-in
/// backend or a supported product route.
pub use radix_target::{Leaf, OutputMode, PackageMirArtifactRoute, Target};

/// Name the missing target feature or external emitter plugin without treating absence as an emission fallback.
/// Targets without a specific feature or external plugin use `full-targets` in the rebuild hint.
pub(crate) fn unavailable_target_error(target: Target) -> CodegenError {
    if let Some(plugin) = target.external_emitter_plugin() {
        return CodegenError {
            message: format!("target `{target}` is served by the external `{plugin}` emitter plugin"),
            args: vec![
                DiagnosticArg::new("issue", "target_unavailable"),
                DiagnosticArg::new("target", target.to_string()),
                DiagnosticArg::new("plugin", plugin),
            ],
        };
    }
    let feature = target.required_feature().unwrap_or("full-targets");
    CodegenError {
        message: format!("target `{target}` is not available in this radix build; rebuild with feature `{feature}`"),
        args: vec![
            DiagnosticArg::new("issue", "target_unavailable"),
            DiagnosticArg::new("target", target.to_string()),
            DiagnosticArg::new("feature", feature),
        ],
    }
}

/// Rejection error for [`Target::HirFhir`]: serialization dispatch, not a
/// codegen backend.
fn hir_fhir_requires_emit_workflow() -> CodegenError {
    CodegenError {
        message: "Target::HirFhir is a serialization dispatch, not a codegen backend. Use the emit workflow."
            .to_owned(),
        args: vec![DiagnosticArg::new("issue", "hir_fhir_requires_emit_workflow")],
    }
}

/// Rejection error for `MIR`-backed targets: routing belongs to the driver.
fn mir_backed_requires_driver() -> CodegenError {
    CodegenError {
        message: "target is MIR-backed and must be routed through the driver".to_owned(),
        args: vec![DiagnosticArg::new("issue", "mir_backed_requires_driver")],
    }
}

/// Emit an analyzed HIR module in application mode with no explicit module name.
///
/// Equivalent to `generate_from_analyzed_with_options` with `OutputMode::Application`
/// and `None`. `analysis` must contain successfully analyzed, target-qualified HIR
/// and companion tables from the same snapshot. `surface` is the output keyword
/// surface for Faber re-emission and the intrinsic spelling surface for TypeScript.
/// Success returns owned source; it does not validate that source with host tools.
///
/// # Errors
///
/// Returns `CodegenError` for shared recovery/type/leaf rejections, an unavailable
/// target, a serialization or MIR target requiring another driver path, provider
/// carriage/analysis failures, or a leaf-specific unsupported construct.
pub fn generate_from_analyzed(
    target: Target,
    analysis: &dyn CodegenAnalysis,
    surface: &KeywordSurface<'_>,
) -> Result<crate::Output, CodegenError> {
    generate_from_analyzed_with_options(target, analysis, surface, OutputMode::Application, None)
}

/// Emit analyzed HIR with output-mode and generated-host worker policy.
///
/// The worker option is target-neutral; only the selected leaf emitter interprets it.
///
/// # Errors
///
/// Returns `CodegenError` when analyzed HIR is rejected, the target is unavailable
/// or requires another driver path, or analysis/provider or leaf emission fails.
pub fn generate_from_analyzed_with_worker_count(
    target: Target,
    analysis: &dyn CodegenAnalysis,
    #[cfg_attr(not(feature = "hir-faber"), allow(unused_variables))] surface: &KeywordSurface<'_>,
    output_mode: OutputMode,
    module_name: Option<&str>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    generate_from_analyzed_with_host(
        target,
        analysis,
        surface,
        output_mode,
        module_name,
        HostEmissionOptions::process(host_worker_count),
    )
}

/// Compatibility entry point for analyzed HIR with output-mode options but no worker policy.
///
/// # Errors
///
/// Returns `CodegenError` when analyzed HIR is rejected, the target is unavailable
/// or requires another driver path, or analysis/provider or leaf emission fails.
pub fn generate_from_analyzed_with_options(
    target: Target,
    analysis: &dyn CodegenAnalysis,
    #[cfg_attr(not(feature = "hir-faber"), allow(unused_variables))] surface: &KeywordSurface<'_>,
    output_mode: OutputMode,
    module_name: Option<&str>,
) -> Result<crate::Output, CodegenError> {
    generate_from_analyzed_with_worker_count(target, analysis, surface, output_mode, module_name, None)
}

/// Emit analyzed HIR with output-mode, module name, and host emission policy.
///
/// The host policy is target-neutral at this boundary; only the selected leaf
/// interprets it. A browser host is currently available only for TypeScript.
///
/// # Errors
///
/// Returns `CodegenError` when analyzed HIR is rejected, the target is unavailable
/// or requires another driver path, a browser host is requested for a non-TypeScript
/// target, or analysis/provider or leaf emission fails.
pub fn generate_from_analyzed_with_host(
    target: Target,
    analysis: &dyn CodegenAnalysis,
    #[cfg_attr(not(feature = "hir-faber"), allow(unused_variables))] surface: &KeywordSurface<'_>,
    output_mode: OutputMode,
    module_name: Option<&str>,
    host: HostEmissionOptions,
) -> Result<crate::Output, CodegenError> {
    let HostEmissionOptions { worker_count: host_worker_count, environment: host_environment } = host;
    // Omitted declarations must not hide recovery HIR from admission. Type guards
    // use the original arena; Python rational admission follows HIR type roots.
    radix_codegen_shared::reject_hir_errors(analysis.hir())?;
    radix_codegen_shared::reject_space_loop(analysis.hir(), analysis.types(), target)?;
    analysis.reject_rational_route(target.as_str(), radix_codegen_shared::target_admits_rational(target))?;
    radix_codegen_shared::reject_bits_type(analysis.types(), target)?;
    radix_codegen_shared::reject_pages_type(analysis.types(), target)?;
    radix_codegen_shared::reject_non_native_int_type(analysis.types(), target)?;
    radix_codegen_shared::reject_complex_type(analysis.types(), target)?;
    radix_codegen_shared::reject_param_float_type(analysis.types(), target)?;
    radix_codegen_shared::reject_param_decimal_type(analysis.types(), target)?;
    radix_codegen_shared::reject_ledger_type(analysis.types(), target)?;
    radix_codegen_shared::reject_ranged_int_type(analysis.types(), target)?;
    radix_codegen_shared::reject_ranged_float_type(analysis.types(), target)?;
    radix_codegen_shared::reject_ranged_list_type(analysis.types(), target)?;
    radix_codegen_shared::reject_carried_reduce(analysis.hir(), target)?;
    radix_codegen_shared::reject_reduction_binder_conversion(analysis.hir(), target)?;
    radix_codegen_shared::reject_unbounded_range_loop(analysis.hir(), target)?;
    reject_unsupported_leaves_for_host(analysis, target, host_environment)?;
    if !target.is_available() {
        return Err(unavailable_target_error(target));
    }
    // `ts` is the canonical TypeScript label; only that leaf has a browser profile.
    if host_environment == HostEnvironment::Browser && target.as_str() != "ts" {
        return Err(CodegenError {
            message: format!("target `{target}` cannot emit a browser host program"),
            args: vec![
                DiagnosticArg::new("issue", "host_environment_unsupported"),
                DiagnosticArg::new("target", target.to_string()),
            ],
        });
    }
    let deprecated_console = analysis
        .resolver()
        .deprecated_io_console(analysis.interner());
    let console_read = analysis
        .resolver()
        .deprecated_io_console(analysis.interner())
        .and_then(|module| {
            let member = analysis.interner().lookup("read_line")?;
            Some((module, member))
        });
    let console = if target.is_swift() {
        None
    } else {
        input::DeprecatedConsoleEmission::new(analysis)
    };
    let analysis = console
        .as_ref()
        .map_or(analysis, |view| view as &dyn CodegenAnalysis);
    // Declaration-only `@ nondum` functions have nothing to emit. The Faber
    // re-emitter below reads the full module so the declaration survives.
    let emit_hir = analysis
        .hir()
        .without_unavailable_declarations(analysis.interner());
    let hir = &*emit_hir;
    match target {
        Target::HirRust => generate_rust_from_analyzed(analysis, hir, host_worker_count),
        Target::HirTypeScript => Err(unavailable_target_error(Target::HirTypeScript)),
        Target::HirGo => generate_go_from_analyzed(analysis, hir, module_name, host_worker_count, console_read),
        Target::HirSwift => generate_swift_from_analyzed(analysis, hir, output_mode, module_name, host_worker_count),
        Target::HirPython => generate_python_from_analyzed(analysis, hir, host_worker_count, deprecated_console),
        Target::HirC => generate_c_from_analyzed(analysis, hir, host_worker_count),
        #[cfg(feature = "hir-faber")]
        Target::HirFaber => faber::generate_from_analyzed(analysis, surface),
        #[cfg(not(feature = "hir-faber"))]
        Target::HirFaber => Err(unavailable_target_error(target)),
        Target::HirFhir => Err(hir_fhir_requires_emit_workflow()),
        Target::MirStepper
        | Target::MirWasm
        | Target::MirClif
        | Target::MirAmd
        | Target::MirMetal
        | Target::MirScena => Err(mir_backed_requires_driver()),
    }
}

/// Preserve the dispatch signature; Rust emission is served by the external `faber-emit-rust` plugin.
fn generate_rust_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirRust))
}

/// Clone the module's localized runtime display tokens for installation on an emitter.
/// The clone decouples mutable emitter configuration from the borrowed analysis.
#[cfg(test)]
pub(crate) fn display_tokens_for_module(analysis: &dyn CodegenAnalysis) -> radix_codegen_shared::names::DisplayTokens {
    analysis.display_tokens().clone()
}

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod display_tokens_test;

/// Collect TypeScript unbound runtime size parameter descriptors for exported
/// functions (empty now that TypeScript emission is served externally).
#[must_use]
pub fn collect_ts_unbound_size_params(
    _hir: &HirModule,
    _types: &radix_types::TypeTable,
    _interner: &crate::lexer::Interner,
    _public_exports: &std::collections::BTreeSet<&String>,
) -> std::collections::BTreeMap<String, Vec<(usize, String, bool)>> {
    std::collections::BTreeMap::new()
}

/// Go emission is served by the external `faber-emit-go` plugin.
fn generate_go_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _private_nominal_prefix: Option<&str>,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
    _console_read: Option<(crate::hir::DefId, crate::lexer::Symbol)>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirGo))
}

/// Swift emission is served by the external `faber-emit-swift` plugin.
fn generate_swift_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _output_mode: OutputMode,
    _module_name: Option<&str>,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirSwift))
}

/// Python emission is served by the external `faber-emit-python` plugin; in-tree dispatch always refuses.
fn generate_python_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
    _deprecated_console: Option<crate::hir::DefId>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirPython))
}

/// C emission is served by the external `faber-emit-c` plugin; in-tree dispatch always refuses.
fn generate_c_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirC))
}

/// Placeholder console sink map retained for `generate_rust_cli`'s stub signature.
pub type RustConsoleSinks = handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), ()>;

/// Emit Rust product source for an analyzed CLI program (unavailable in-tree; served by external plugin).
pub fn generate_rust_cli(
    #[allow(unused_variables)] hir: &HirModule,
    #[allow(unused_variables)] types: &TypeTable,
    #[allow(unused_variables)] interner: &Interner,
    #[allow(unused_variables)] cli_program: &crate::cli::CliProgram,
    #[allow(unused_variables)] display_tokens: &radix_codegen_shared::names::DisplayTokens,
    #[allow(unused_variables)] host_worker_count: Option<crate::driver::HostWorkerCount>,
    #[allow(unused_variables)] console_sinks: RustConsoleSinks,
) -> Result<crate::RustOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirRust))
}

/// Emit Go product source for an analyzed CLI program.
///
/// The HIR, type arena, interner, and CLI model must belong to the same analysis.
/// Display tokens are moved into the Go emitter. Unavailable declarations are
/// removed; imported provider assembly and ordinary dispatch's wider side-table
/// setup are not performed. Success returns source, not a compiled executable.
///
/// # Errors
///
/// Go CLI emission is served by the external `faber-emit-go` plugin.
pub fn generate_go_cli(
    _analysis: &dyn CodegenAnalysis,
    _cli_program: &crate::cli::CliProgram,
    _display_tokens: radix_codegen_shared::names::DisplayTokens,
    _private_nominal_prefix: Option<&str>,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::GoOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirGo))
}

/// Emit Python product source for an analyzed single-command or subcommand CLI.
///
/// Python CLI emission is served by the external `faber-emit-python` plugin.
pub fn generate_python_cli(
    _hir: &HirModule,
    _types: &TypeTable,
    _interner: &Interner,
    _cli_program: &crate::cli::CliProgram,
    _tensor_edge_policies: &radix_hir::TensorEdgePolicyTable,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::PythonOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirPython))
}

/// Emit Swift product source for an analyzed single-command or subcommand CLI.
///
/// Swift CLI emission is served by the external `faber-emit-swift` plugin.
pub fn generate_swift_cli(
    _hir: &HirModule,
    _types: &TypeTable,
    _interner: &Interner,
    _cli_program: &crate::cli::CliProgram,
    _tensor_edge_policies: &radix_hir::TensorEdgePolicyTable,
    _display_tokens: &radix_codegen_shared::names::DisplayTokens,
) -> Result<crate::SwiftOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirSwift))
}

/// Reject unsupported native leaf routes across an analyzed module and its providers.
///
/// Collects local `ad` routes, imported handler routes from the resolver, and routes
/// in recursively carried provider analyses whose bodies the target links. Swift's
/// directly lowered console namespace does not link the substituted provider bodies, and
/// the C emitter links only relative package imports, never a library module. All symbols must use their own unit's
/// interner; the provider graph must be finite and acyclic. Absent or failed provider
/// entries are skipped by this check, not validated as successful analyses.
///
/// Success means every collected route passes the target's leaf policy, not that
/// the target is available or emission will succeed. Empty input is accepted.
/// No diagnostics are emitted and no input tables are mutated. The walk has no
/// visited set: shared provider subgraphs may be revisited and cycles are not rejected
/// here. Actual source assembly may impose stricter requirements on carried providers.
///
/// # Errors
///
/// Returns `CodegenError` with issue `leaf_unsupported_on_target` when a collected
/// route names a leaf the target does not support.
pub fn reject_unsupported_leaves(
    analysis: &dyn crate::codegen::input::CodegenAnalysis,
    target: Target,
) -> Result<(), CodegenError> {
    reject_unsupported_leaves_for_host(analysis, target, HostEnvironment::Process)
}

/// Reject unsupported native leaf routes for a specific target and host environment.
///
/// Extends [`reject_unsupported_leaves`] with host-environment policy: browser
/// TypeScript hosts refuse Node-only leaves (`fs`, `process`, `tcp`, `http`,
/// `websocket`) by name.
///
/// # Errors
///
/// Returns `CodegenError` with issue `leaf_unsupported_on_target` when a collected
/// route names a leaf excluded by the target or host environment.
pub fn reject_unsupported_leaves_for_host(
    analysis: &dyn crate::codegen::input::CodegenAnalysis,
    target: Target,
    host_environment: HostEnvironment,
) -> Result<(), CodegenError> {
    let mut routes = Vec::new();
    collect_analysis_ad_routes(analysis, target, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf_for_host(&routes, target, host_environment)
}

/// Traverse carried analyses without reopening imports; failed carriage is handled
/// by emission rather than converted into a leaf-policy result here. Keep this walk
/// independent of source assembly: a policy rejection must not require rendering a
/// provider or interpreting its symbols with the consumer's interner. Shared provider
/// subgraphs contribute routes only once.
fn collect_analysis_ad_routes(analysis: &dyn CodegenAnalysis, target: Target, routes: &mut Vec<String>) {
    fn collect(
        analysis: &dyn CodegenAnalysis,
        target: Target,
        routes: &mut Vec<String>,
        visited: &mut std::collections::HashSet<*const HirModule>,
    ) {
        if !visited.insert(std::ptr::from_ref(analysis.hir())) {
            return;
        }
        collect_module_ad_routes(analysis.hir(), analysis.interner(), analysis.resolver(), routes);
        let mut keys = analysis.provider_keys();
        if target.is_swift() || target == Target::HirC || target.is_python() {
            // The first missing leaf is the diagnostic; provider hash order
            // must not change which missing capability gets reported.
            keys.sort_unstable();
        }
        for key in keys {
            if let Some(CodegenProvider::Unit(unit)) = analysis.provider(&key) {
                if !provider_bodies_are_linked(target, analysis, &key) {
                    continue;
                }
                collect(&*unit, target, routes, visited);
            }
        }
    }

    collect(analysis, target, routes, &mut std::collections::HashSet::new());
}

/// Whether a carried provider's route bodies can reach code generated for `target`.
///
/// A provider whose bodies the target never links contributes no route the
/// gate could meaningfully refuse: Swift's and Python's directly lowered console
/// namespaces substitute for the console provider, and the C emitter refuses
/// every library-module import before emitting a body, so only relative
/// package imports link there. A relative import's unit is read on every route:
/// outside package mode the emitter refuses that import too, and a consumer
/// reaching a read through the module is refused for the leaf first. The
/// consumer's own routes stay gated, so it is
/// still refused, by the construct it wrote rather than by an uncalled route
/// inside a library.
fn provider_bodies_are_linked(target: Target, analysis: &dyn CodegenAnalysis, key: &str) -> bool {
    if target.is_swift() || target.is_python() {
        return !console_policy::replaces_provider(analysis, key);
    }
    if target == Target::HirC {
        return key.starts_with("./") || key.starts_with("../");
    }
    true
}

/// Include resolver-owned imported handlers even when no local HIR body names them.
fn collect_module_ad_routes(
    hir: &HirModule,
    interner: &Interner,
    resolver: &crate::semantic::Resolver,
    routes: &mut Vec<String>,
) {
    radix_codegen_shared::collect_ad_routes(hir, interner, routes);
    for imported in resolver.imported_ad_routes() {
        let route = interner.resolve(imported.route);
        if !routes.iter().any(|existing| existing == route) {
            routes.push(route.to_owned());
        }
    }
}
