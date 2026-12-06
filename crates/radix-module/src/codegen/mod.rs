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
#[cfg(feature = "hir-c")]
/// C source-emitter facade, compiled only with `hir-c`.
pub mod c;
/// Conversion from analyzed CLI programs to the neutral emitter-facing CLI model.
pub mod cli_ir;
#[cfg(feature = "hir-cobol")]
/// COBOL source-emitter facade, compiled only with `hir-cobol`.
pub mod cobol;
/// Structural conversion-coverage classifier; separate from production target admission.
pub mod conversio_coverage;
#[cfg(feature = "hir-faber")]
/// Faber re-emission facade, including locale and presentation adapters.
pub mod faber;
#[cfg(feature = "hir-fortran")]
/// Fortran source-emitter facade, compiled only with `hir-fortran`.
pub mod fortran;
#[cfg(feature = "hir-go")]
/// Go source-emitter facade and CLI-specific module adapters.
pub mod go;
#[cfg(feature = "hir-haskell")]
/// Haskell source-emitter facade, compiled only with `hir-haskell`.
pub mod haskell;
/// Shared generated-name helpers; target declaration catalogs remain with each emitter.
pub(crate) mod hygiene;
/// Read-only analyzed-fact and carried-provider contracts for HIR source emission.
pub mod input;
mod names;
/// Feature-gated structural import/helper/runtime requirement collectors.
pub mod needs;
#[cfg(feature = "hir-odin")]
/// Odin source-emitter facade, compiled only with `hir-odin`.
pub mod odin;
#[cfg(feature = "hir-pascal")]
/// Free Pascal source-emitter facade, compiled only with `hir-pascal`.
pub mod pascal;
#[cfg(feature = "hir-python")]
/// Python source-emitter facade and compiler integration tests.
pub mod python;
/// Optional Python helpers for assembling separately emitted modules.
pub mod python_support;
#[cfg(feature = "hir-rust")]
/// Rust source-emitter facade and adapters for semantic facts and resolver metadata.
pub mod rust;
#[cfg(feature = "hir-swift")]
/// Swift source-emitter facade and structural requirement collector.
pub mod swift;
#[cfg(feature = "hir-ts")]
/// TypeScript source-emitter facade and reader-locale intrinsic adapter.
pub mod ts;

#[cfg(all(test, feature = "hir-go"))]
#[path = "go_provider_traversal_test.rs"]
mod go_provider_traversal_test;

#[cfg(test)]
mod coherence_test;

#[cfg(test)]
mod coverage_test;

#[cfg(test)]
#[path = "reduction_axis_head_test.rs"]
mod reduction_axis_head_test;

#[cfg(test)]
#[path = "await_store_emit_test.rs"]
mod await_store_emit_test;

#[cfg(test)]
#[path = "leaf_gate_emit_test.rs"]
mod leaf_gate_emit_test;

#[cfg(test)]
#[path = "indexed_apud_emit_test.rs"]
mod indexed_apud_emit_test;

#[cfg(all(test, feature = "hir-rust"))]
#[path = "rust_half_float_cell_test.rs"]
mod rust_half_float_cell_test;

#[cfg(test)]
#[path = "tensor_checked_method_emit_test.rs"]
mod tensor_checked_method_emit_test;

#[cfg(test)]
#[path = "saturating_fuzzy_incdec_emit_test.rs"]
mod saturating_fuzzy_incdec_emit_test;

#[cfg(test)]
#[path = "statica_emit_test.rs"]
mod statica_emit_test;

#[cfg(test)]
#[path = "copy_into_emit_test.rs"]
mod copy_into_emit_test;

#[cfg(all(test, feature = "hir-rust"))]
#[path = "receiver_alias_bind_emit_test.rs"]
mod receiver_alias_bind_emit_test;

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

// The failable-facts conversion under test is gated to the non-rust backends
// that call it, so its tests carry the same feature gate.
#[cfg(all(
    test,
    any(
        feature = "hir-go",
        feature = "hir-ts",
        feature = "hir-swift",
        feature = "hir-haskell"
    )
))]
#[path = "failable_facts_test.rs"]
mod failable_facts_test;

#[cfg(all(test, feature = "hir-haskell"))]
#[path = "haskell_emit_test.rs"]
mod haskell_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift",
    feature = "hir-python"
))]
#[path = "float_integer_conversio_emit_test.rs"]
mod float_integer_conversio_emit_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_contract_call_label_test.rs"]
mod swift_contract_call_label_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_record_hole_test.rs"]
mod swift_record_hole_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_name_hole_test.rs"]
mod swift_name_hole_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_package_member_test.rs"]
mod swift_package_member_test;

#[cfg(test)]
#[path = "reduction_binder_conversion_wiring_test.rs"]
mod reduction_binder_conversion_wiring_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-python"
))]
#[path = "approx_integer_run_test.rs"]
mod approx_integer_run_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_shape_boundary_run_test.rs"]
mod swift_shape_boundary_run_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_keyword_names_run_test.rs"]
mod swift_keyword_names_run_test;

#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_lockstep_shortest_run_test.rs"]
mod swift_lockstep_shortest_run_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift"
))]
#[path = "ordo_conversio_emit_test.rs"]
mod ordo_conversio_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift"
))]
#[path = "littera_conversio_emit_test.rs"]
mod littera_conversio_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift"
))]
#[path = "conversio_function_emit_test.rs"]
mod conversio_function_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift",
    feature = "hir-python"
))]
#[path = "unhandled_call_main_emit_test.rs"]
mod unhandled_call_main_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-faber",
    feature = "hir-swift",
    feature = "hir-python",
    feature = "hir-haskell"
))]
#[path = "non_null_method_call_emit_test.rs"]
mod non_null_method_call_emit_test;

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-faber",
    feature = "hir-swift",
    feature = "hir-python",
    feature = "hir-haskell"
))]
#[path = "nondum_function_emit_test.rs"]
mod nondum_function_emit_test;

#[cfg(all(test, feature = "hir-rust", feature = "hir-go"))]
#[path = "optional_list_literal_emit_test.rs"]
mod optional_list_literal_emit_test;

#[cfg(feature = "hir-go")]
/// Go requirement carrier and collector, also exposed through `needs`.
pub use needs::{GoNeeds, collect_go_needs};
#[cfg(feature = "hir-rust")]
/// Rust requirement carrier and collector, also exposed through `needs`.
pub use needs::{RustNeeds, collect_rust_needs};
/// Shared writer, HIR emitter trait, and structured error API from `radix-codegen-shared`.
/// The trait constructs a target artifact; it does not build or execute it.
pub use radix_codegen_shared::{
    CodeWriter, Codegen, CodegenError, HostEmissionOptions, HostEnvironment, HostWorkerCount,
};

/// A valid feature this target has not implemented yet, named by its stable issue.
///
/// The issue carries the shared `_not_yet` suffix, once, so a caller passes the
/// unsuffixed slug.
pub(crate) fn not_yet(message: impl Into<String>, issue: &'static str) -> CodegenError {
    CodegenError::not_yet(message, vec![DiagnosticArg::new("issue", issue)])
}
#[cfg(feature = "hir-rust")]
/// Rust leaf representation-planning API; semantic adaptation lives in `rust`.
pub use radix_hir_rust::representation_plan;
#[cfg(feature = "hir-rust")]
/// Build the leaf's representation plan from analyzed semantic capability facts.
pub use rust::build_representation_plan;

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
#[cfg(feature = "hir-rust")]
use crate::semantic::{NumericWidth, Type, TypeId};

/// Neutral target identity, leaf support, output mode, and package MIR route vocabulary.
/// Definitions live in `radix-target`; an identity alone does not imply a compiled-in
/// backend or a supported product route.
pub use radix_target::{Leaf, OutputMode, PackageMirArtifactRoute, Target};

/// Name the missing target feature without treating absence as an emission fallback.
/// Targets without a specific feature use `full-targets` in the rebuild hint.
fn unavailable_target_error(target: Target) -> CodegenError {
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

/// Convert analyzed function facts once at the dispatch boundary.
///
/// Participating non-Rust backends consume this neutral carrier. Definition sets
/// exclude entry facts; declared error types are copied only when present. Empty
/// sets/maps mean no recorded rows of that kind, not a newly inferred effect.
#[cfg(any(
    feature = "hir-go",
    feature = "hir-ts",
    feature = "hir-swift",
    feature = "hir-python",
    feature = "hir-haskell"
))]
fn failable_facts(facts: &crate::semantic::FunctionFactTable) -> radix_hir::FailableFacts {
    let mut err_tys = handroll::FxHashMap::default();
    for (def_id, fact) in facts.iter() {
        if let Some(err_ty) = fact.err_ty {
            err_tys.insert(def_id, err_ty);
        }
    }
    radix_hir::FailableFacts { failable: facts.failable_defs(), err_tys, async_defs: facts.async_defs() }
}

/// Copy imported callback/owner identities and their qualified Rust lookup spellings.
/// Symbols must resolve in this resolver's interner; no provider body is inspected.
#[cfg(feature = "hir-rust")]
fn imported_tensor_edge_policy_callback_identities(
    resolver: &crate::semantic::Resolver,
    interner: &crate::lexer::Interner,
) -> Vec<(radix_hir::DefId, radix_hir::DefId, String, String)> {
    resolver
        .imported_file_method_identities()
        .into_iter()
        .map(|(callback, owner, namespace, owner_name, method)| {
            let namespace = interner.resolve(namespace);
            let owner_name = interner.resolve(owner_name);
            let method = interner.resolve(method).to_owned();
            (callback, owner, format!("{namespace}::{owner_name}::{method}"), method)
        })
        .collect()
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
    // likewise use the original arena rather than a reachability-filtered type set.
    radix_codegen_shared::reject_hir_errors(analysis.hir())?;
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
    reject_unsupported_leaves(analysis, target)?;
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
    // Declaration-only `@ nondum` functions have nothing to emit. The Faber
    // re-emitter below reads the full module so the declaration survives.
    let emit_hir = analysis
        .hir()
        .without_unavailable_declarations(analysis.interner());
    let hir = &*emit_hir;
    match target {
        Target::HirRust => generate_rust_from_analyzed(analysis, hir, host_worker_count),
        Target::HirTypeScript => {
            #[cfg(feature = "hir-ts")]
            {
                // Library-mode TypeScript must use the module entry path so
                // provider files carry named exports and their namespace
                // aggregate. Clone the analyzed interner only to intern the
                // output module name; HIR symbol ids remain stable.
                let mut module_interner = analysis.interner().clone();
                let ts_surface = ts::TsKeywordSurfaceBridge(*surface);
                let mut r#gen = if output_mode == OutputMode::Library {
                    let namespace = module_interner.intern(module_name.unwrap_or("FaberModule"));
                    ts::TsCodegen::new_module(hir, analysis.types(), &module_interner, namespace)
                } else {
                    ts::TsCodegen::new(hir, analysis.types(), &module_interner)
                };
                r#gen.set_display_tokens(display_tokens_for_module(analysis));
                r#gen.set_failable_facts(&failable_facts(analysis.function_facts()));
                r#gen.set_library_registry(analysis.libraries());
                r#gen.set_gpu_builtins(&ts_gpu_builtins(analysis.gpu_builtins()));
                r#gen.set_intrinsic_surface(&ts_surface);
                r#gen.set_host_environment(host_environment);
                // A named module is a unit of a built Node project, which also
                // emits the provider files of its Norma imports.
                r#gen.set_provider_imports_carried(module_name.is_some());
                if let Some(count) = host_worker_count {
                    r#gen.set_host_worker_count(count);
                }
                r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
                if let Some(identity) = analysis.module_identity() {
                    r#gen.set_module_identity(format_module_identity(identity));
                }
                register_cross_file_defids(
                    &mut r#gen,
                    hir,
                    analysis.resolver(),
                    analysis.libraries(),
                    analysis.types(),
                    &module_interner,
                );
                let output = r#gen.generate(hir, analysis.types(), &module_interner)?;
                Ok(crate::Output::TypeScript(crate::TypeScriptOutput { code: output.code }))
            }
            #[cfg(not(feature = "hir-ts"))]
            {
                Err(unavailable_target_error(Target::HirTypeScript))
            }
        }
        Target::HirGo => generate_go_from_analyzed(analysis, hir, module_name, host_worker_count),
        Target::HirSwift => generate_swift_from_analyzed(analysis, hir, output_mode, module_name, host_worker_count),
        Target::HirPython => generate_python_from_analyzed(analysis, hir, host_worker_count),
        Target::HirHaskell => generate_haskell_from_analyzed(analysis, hir),
        Target::HirPascal => generate_pascal_from_analyzed(analysis, hir),
        Target::HirCobol => generate_cobol_from_analyzed(analysis, hir),
        Target::HirFortran => generate_fortran_from_analyzed(analysis, hir),
        Target::HirOdin => generate_odin_from_analyzed(analysis, hir),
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
        | Target::MirWgsl
        | Target::AirStableHlo
        | Target::MirSexp
        | Target::MirEvm
        | Target::MirBasic
        | Target::MirScena => Err(mir_backed_requires_driver()),
    }
}

/// Install Rust-specific facts and emit the consumer plus carried provider modules.
/// Policy implementations are deduplicated across consumer/providers before emission;
/// provider-emitted failable signatures then widen the consumer's import effects.
#[cfg(feature = "hir-rust")]
fn generate_rust_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    reject_rust_unsupported_types(analysis.types())?;

    let mut namespace_info =
        rust::build_file_import_namespaces(hir, analysis.interner(), &rust::ResolverImportsBridge(analysis.resolver()));
    let callback_identities = imported_tensor_edge_policy_callback_identities(analysis.resolver(), analysis.interner());
    // Reserve consumer-owned policy keys before visiting providers, so an implementation
    // shared by both is emitted once while each provider still uses its own type arena.
    let mut emitted_tensor_policy_providers = handroll::FxHashSet::default();
    let mut policy_identity_codegen = rust::RustCodegen::new_with_types(hir, analysis.interner(), analysis.types());
    policy_identity_codegen.set_imported_namespace_type_paths(namespace_info.type_paths.clone());
    for provider in &analysis.tensor_edge_policies().provider_impls {
        if let Some(key) = policy_identity_codegen.tensor_edge_policy_provider_key(provider, analysis.types(), None)? {
            emitted_tensor_policy_providers.insert(key);
        }
    }
    let provider_modules = emit_provider_modules(analysis, &mut emitted_tensor_policy_providers, host_worker_count)?;
    let gpu_builtins = rust::rust_gpu_builtins(analysis.gpu_builtins());
    let function_facts = rust::rust_function_facts(analysis.function_facts());
    let used_imports = rust::used_import_defs(analysis.resolved_uses());

    // Provider-emitted signatures decide importer call-site
    // unwrapping: an `ad`-verb provider function emits `Result`
    // even without a declared `⇥` channel, so widen the imported
    // namespace effects for those members.
    let mut provider_failable_exports = handroll::FxHashMap::default();
    for (name, _, failable_exports) in &provider_modules {
        provider_failable_exports
            .entry(name.as_str())
            .or_insert(failable_exports);
    }
    for ((def_id, member), effects) in &mut namespace_info.function_effects {
        let Some(modules) = namespace_info.modules.get(def_id) else {
            continue;
        };
        if let Some(failable_exports) = modules
            .iter()
            .find_map(|segment| provider_failable_exports.get(segment.as_str()))
            && failable_exports.contains(member)
        {
            effects.is_failable = true;
        }
    }
    let mut r#gen = rust::RustCodegen::new_with_types(hir, analysis.interner(), analysis.types());
    r#gen.set_display_tokens(display_tokens_for_module(analysis));
    r#gen.set_shape_obligations(rust::rust_shape_obligations(analysis.shape_obligations()));
    r#gen.set_tensor_edge_policy_table(Some(analysis.tensor_edge_policies()));
    r#gen.set_tensor_edge_policy_callback_identities(callback_identities.iter().cloned());
    r#gen.set_gpu_builtins(&gpu_builtins);
    r#gen.set_function_facts(&function_facts);
    r#gen.set_returned_borrow_origins(&rust::rust_returned_borrow_origins(analysis.provenance()));
    r#gen.set_used_import_defs(&used_imports);
    r#gen.set_imported_namespace_info(namespace_info);
    r#gen.set_console_sinks(rust_console_sinks(analysis, hir));
    if let Some(count) = host_worker_count {
        r#gen.set_host_worker_count(count);
    }
    let mut output = r#gen.generate(hir, analysis.types(), analysis.interner())?;

    if !provider_modules.is_empty() {
        let mut module_block = String::new();
        for (module_name, module_code, _failable) in &provider_modules {
            module_block.push_str("pub mod ");
            module_block.push_str(module_name);
            module_block.push_str(" {\n");
            module_block.push_str(module_code);
            if !module_code.ends_with('\n') {
                module_block.push('\n');
            }
            module_block.push_str("}\n\n");
        }
        output.code = insert_modules_after_leading_crate_attributes(&output.code, &module_block);
    }

    Ok(crate::Output::Rust(crate::RustOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-rust"))]
fn generate_rust_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirRust))
}

/// Clone the module's localized runtime display tokens for installation on an emitter.
/// The clone decouples mutable emitter configuration from the borrowed analysis.
#[cfg(any(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-python",
    feature = "hir-haskell"
))]
pub(crate) fn display_tokens_for_module(analysis: &dyn CodegenAnalysis) -> radix_codegen_shared::names::DisplayTokens {
    analysis.display_tokens().clone()
}

#[cfg(all(
    test,
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-python",
    feature = "hir-haskell"
))]
#[path = "display_tokens_test.rs"]
mod display_tokens_test;

#[cfg(all(test, feature = "hir-ts", feature = "hir-go"))]
#[path = "cross_locale_import_names_test.rs"]
mod cross_locale_import_names_test;

#[cfg(all(test, feature = "hir-ts"))]
#[path = "ts_shadowed_import_method_test.rs"]
mod ts_shadowed_import_method_test;

/// Register cross-file `DefIds` from sibling module imports into the TS codegen.
///
/// When a package file imports another local file (`importa ex "./bridge"`),
/// the type checker assigns `DefIds` for the exported types via the file
/// interface system. The TS `NameCatalog` only collects local HIR declarations,
/// so those cross-file `DefIds` would be unresolvable during code generation.
/// This mirrors the Rust backend's `build_file_import_namespaces` by reading
/// the resolver's file interface exports and registering them as external defs.
///
/// Transitive types may occur in facade signatures without a consumer HIR import
/// binding. Register them too so emitted type references have a name.
///
/// The interface's member is the consumer-locale surface spelling; the
/// exporting unit declares the canonical spelling, so every registration maps
/// through `Resolver::imported_export_canonical_name` exactly as the Rust
/// backend does. Library items keep their library-registry spelling: the
/// bindingless walk skips them so a file interface cannot shadow `libraries`.
/// Collision-free length-prefixed encoding of a module's full identity
/// (`provider`, optional `package`, and `module_path`), used to keep runtime
/// TypeScript enum markers distinct even when different directories share a
/// final segment (e.g. `a/kit` vs `b/kit`).
#[cfg(feature = "hir-ts")]
pub(crate) fn format_module_identity(identity: &crate::file_interface::InterfaceLibraryIdentity) -> String {
    let mut out = format!("{}:{}:", identity.provider.len(), identity.provider);
    match &identity.package {
        Some(package) => {
            out.push_str(&format!("1:{}:{}:", package.len(), package));
        }
        None => out.push_str("0:"),
    }
    out.push_str(&format!("{}", identity.module_path.len()));
    for segment in &identity.module_path {
        out.push_str(&format!(":{}:{}", segment.len(), segment));
    }
    out
}

#[cfg(feature = "hir-ts")]
fn register_cross_file_defids(
    r#gen: &mut ts::TsCodegen<'_>,
    hir: &HirModule,
    resolver: &crate::semantic::Resolver,
    libraries: &crate::hir::LibraryRegistry,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
) {
    let mut enum_bindings = std::collections::HashMap::new();
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !resolver.namespace_has_file_interface(binding) {
                continue;
            }
            for export in resolver.imported_file_type_exports(binding) {
                let canonical = resolver.imported_export_canonical_name(binding, export.member);
                r#gen.register_external_def(export.def_id, canonical, binding);
                enum_bindings.insert(export.def_id, binding);
            }
        }
    }
    for namespace in resolver.file_interface_namespaces() {
        for export in resolver.imported_file_type_exports(namespace) {
            if libraries.items.contains_key(&export.def_id) {
                continue;
            }
            let canonical = resolver.imported_export_canonical_name(namespace, export.member);
            r#gen.register_named_def(export.def_id, canonical);
        }
    }
    // The variants of every imported enum: a qualified variant pattern or
    // constructor names a variant def the exporting unit owns.
    for (enum_def, _, variants) in resolver.imported_file_enums() {
        let commune: Vec<_> = resolver
            .commune_fields(enum_def)
            .iter()
            .map(|field| field.name)
            .collect();
        let enum_module = resolver
            .nominal_module_identity(enum_def)
            .as_ref()
            .map(format_module_identity);
        for variant in variants {
            let fields = commune
                .iter()
                .copied()
                .chain(variant.fields.iter().map(|field| field.name))
                .collect();
            r#gen.register_external_variant(
                enum_def,
                enum_module.as_deref(),
                variant.def_id,
                variant.name,
                fields,
                enum_bindings.get(&enum_def).copied(),
            );
        }
    }
    // An `obj.m(..)` call on an imported nominal: the same gap as the
    // namespace case, keyed by the nominal's consumer definition.
    for (owner, member) in resolver.imported_file_failable_methods() {
        r#gen.register_external_failable_method(owner, member);
    }
    // A method the exporting module emits as `name$m` (it collides with an
    // instance field there) keeps that spelling at every importing call site;
    // register the same collision on the nominal's consumer definition.
    for (struct_def, fields, methods, _) in resolver.imported_file_structs() {
        let field_names: std::collections::HashSet<_> = fields
            .iter()
            .map(|field| interner.resolve(field.name))
            .collect();
        for method in methods {
            if field_names.contains(interner.resolve(method.name))
                || field_names.contains(interner.resolve(method.surface_name))
            {
                r#gen.register_colliding_method(struct_def, method.name);
                r#gen.register_colliding_method(struct_def, method.surface_name);
            }
        }
    }
    // A `ns.f(..)` call to an imported failable function: the importing
    // module's own function facts do not cover the callee, so its `⇥` channel
    // is read from the file interface.
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            for (member, sig) in resolver.namespace_file_function_exports(binding) {
                if sig.err.is_some() {
                    r#gen.register_external_failable_fn(import_item.def_id, member);
                }
                if let Some(params) = resolver.namespace_file_function_unbound_size_params(binding, member)
                    && !params.is_empty()
                {
                    let external_params = params
                        .iter()
                        .map(|&(index, name, whole_shape)| radix_hir_ts::ExternalSizeParam { index, name, whole_shape })
                        .collect();
                    r#gen.register_external_size_params(import_item.def_id, member, external_params);
                }
                if let Some(params) = resolver.namespace_file_function_word_policy_params(binding, member)
                    && !params.is_empty()
                {
                    r#gen.register_external_word_policy_params(import_item.def_id, member, params.to_vec());
                }
                if let Some((_, requirements)) =
                    resolver.namespace_file_tensor_edge_policy_requirements_canonical(binding, member)
                {
                    let mut policies: Vec<(usize, crate::lexer::Symbol)> = Vec::new();
                    for requirement in requirements {
                        let radix_types::Type::Param(policy) = types.get(requirement.policy_type) else {
                            continue;
                        };
                        let index = sig
                            .type_params
                            .iter()
                            .filter(|param| matches!(param.sort, radix_types::GenericParamSort::Type))
                            .position(|param| param.name == *policy);
                        if let Some(index) = index
                            && !policies.contains(&(index, *policy))
                        {
                            policies.push((index, *policy));
                        }
                    }
                    if !policies.is_empty() {
                        r#gen.register_external_policy_params(import_item.def_id, member, policies);
                    }
                }
            }
        }
    }
    register_shadowed_namespace_calls(r#gen, hir, resolver, types, interner);
    r#gen.prepare_imported_word_policy_params(hir);
}

/// Register calls whose path receiver shadows an import binding while its member still names an
/// exported function of that namespace. A genuine intrinsic method, or a method the receiver's
/// nominal type declares (locally or in an imported file interface), wins over the namespace
/// spelling, matching the analyzer's receiver-type guard. The walk also publishes the module's
/// declared parameter and local binding types, the guard's fallback for a receiver expression
/// without its own type.
#[cfg(feature = "hir-ts")]
fn register_shadowed_namespace_calls(
    r#gen: &mut ts::TsCodegen<'_>,
    hir: &HirModule,
    resolver: &crate::semantic::Resolver,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
) {
    use crate::hir::visit::{HirVisitor, walk_expr, walk_local, walk_program};
    use crate::hir::{HirExpressionKind, HirItemKind};
    use std::collections::{HashMap, HashSet};

    let names = radix_codegen_shared::names::NameCatalog::new(hir, interner);
    let binding_names: HashMap<_, _> = radix_codegen_shared::names::collect_names(hir)
        .into_iter()
        .collect();
    let mut imports: HashMap<crate::lexer::Symbol, crate::hir::DefId> = HashMap::new();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.selective || import.items.len() != 1 {
            continue;
        }
        let import_item = &import.items[0];
        imports.insert(import_item.alias.unwrap_or(import_item.name), import_item.def_id);
    }
    if imports.is_empty() {
        return;
    }
    let mut local_methods: HashSet<(crate::hir::DefId, crate::lexer::Symbol)> = HashSet::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    local_methods.insert((item.def_id, method.func.name));
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    local_methods.insert((item.def_id, method.name));
                }
            }
            _ => {}
        }
    }
    let mut calls = Vec::new();
    struct Calls<'a> {
        resolver: &'a crate::semantic::Resolver,
        types: &'a crate::semantic::TypeTable,
        interner: &'a crate::lexer::Interner,
        imports: &'a HashMap<crate::lexer::Symbol, crate::hir::DefId>,
        binding_names: &'a HashMap<crate::hir::DefId, crate::lexer::Symbol>,
        names: &'a radix_codegen_shared::names::NameCatalog<'a>,
        local_methods: &'a HashSet<(crate::hir::DefId, crate::lexer::Symbol)>,
        declared_types: HashMap<crate::hir::DefId, crate::semantic::TypeId>,
        calls: &'a mut Vec<(crate::hir::DefId, crate::lexer::Symbol, crate::hir::DefId)>,
    }
    impl HirVisitor for Calls<'_> {
        fn visit_param(&mut self, param: &crate::hir::HirParam) {
            self.declared_types.insert(param.def_id, param.ty);
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_local(&mut self, local: &crate::hir::HirLocal) {
            // The analyzer reads the binding's checked type; an unannotated local
            // carries it on its initializer instead.
            if let Some(ty) = local
                .ty
                .or_else(|| local.init.as_ref().and_then(|init| init.ty))
            {
                self.declared_types.insert(local.def_id, ty);
            }
            walk_local(self, local);
        }

        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
                && let HirExpressionKind::Path(def) = &receiver.kind
                && (self.names.binding_kind(*def).is_some()
                    || self.resolver.get_symbol(*def).is_some_and(|symbol| {
                        matches!(
                            symbol.kind,
                            crate::semantic::SymbolKind::Local | crate::semantic::SymbolKind::Param
                        )
                    }))
                && let Some(name) = self
                    .resolver
                    .get_symbol(*def)
                    .map(|symbol| symbol.name)
                    .or_else(|| self.binding_names.get(def).copied())
                && let Some(import_def) = self.imports.get(&name)
                && *import_def != *def
                && self
                    .resolver
                    .namespace_file_function_canonical(name, *method)
                    .is_some()
                && !self.receiver_has_genuine_method(receiver, *method, args.len())
            {
                self.calls.push((*def, *method, *import_def));
            }
            walk_expr(self, expr);
        }
    }
    impl Calls<'_> {
        fn receiver_has_genuine_method(
            &self,
            receiver: &crate::hir::HirExpression,
            method: crate::lexer::Symbol,
            arg_count: usize,
        ) -> bool {
            // Mirror the analyzer's receiver guard, which falls back to the
            // binding's declared type when the expression carries none.
            let Some(ty) = receiver.ty.or_else(|| match &receiver.kind {
                HirExpressionKind::Path(def) => self.declared_types.get(def).copied(),
                _ => None,
            }) else {
                return false;
            };
            let method_name = self.interner.resolve(method);
            let mut ty = self.types.peel_access_marker(ty).1;
            while let radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) = self.types.get(ty) {
                ty = *inner;
            }
            let normalized = self.types.get(ty);
            if crate::intrinsics::lookup_method_for_type(normalized, method_name, arg_count).is_some() {
                return true;
            }
            let owner = match normalized {
                radix_types::Type::Struct(def) | radix_types::Type::Interface(def) => Some(*def),
                radix_types::Type::Applied(base, _) => match self.types.get(*base) {
                    radix_types::Type::Struct(def) | radix_types::Type::Interface(def) => Some(*def),
                    _ => None,
                },
                _ => None,
            };
            owner.is_some_and(|def| {
                self.local_methods.contains(&(def, method))
                    || self
                        .resolver
                        .imported_method_canonical_name(def, method)
                        .is_some()
            })
        }
    }
    let mut collector = Calls {
        resolver,
        types,
        interner,
        imports: &imports,
        binding_names: &binding_names,
        names: &names,
        local_methods: &local_methods,
        declared_types: HashMap::new(),
        calls: &mut calls,
    };
    walk_program(&mut collector, hir);
    // The walk's declared types are the binding half of the analyzer's
    // receiver guard: publish them so an untyped receiver expression lowers
    // its member through the binding's declared type, as the checker resolves
    // it.
    r#gen.register_binding_declared_types(collector.declared_types);
    for (binding, method, import_def) in calls {
        r#gen.register_shadowed_namespace_call(binding, method, import_def);
    }
}

/// Collect TypeScript unbound runtime size parameter descriptors for exported
/// functions, or an empty map when `hir-ts` is not enabled.
#[cfg(feature = "hir-ts")]
#[must_use]
pub fn collect_ts_unbound_size_params(
    hir: &HirModule,
    types: &radix_types::TypeTable,
    interner: &crate::lexer::Interner,
    public_exports: &std::collections::BTreeSet<&String>,
) -> std::collections::BTreeMap<String, Vec<(usize, String, bool)>> {
    let mut out = std::collections::BTreeMap::new();
    for item in &hir.items {
        let crate::hir::HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let name = interner.resolve(func.name).to_owned();
        if !public_exports.contains(&name) {
            continue;
        }
        let params = ts::unbound_size_param_descriptors(types, func);
        if !params.is_empty() {
            out.insert(
                name,
                params
                    .into_iter()
                    .map(|param| (param.index, interner.resolve(param.name).to_owned(), param.whole_shape))
                    .collect(),
            );
        }
    }
    out
}

/// Collect TypeScript unbound runtime size parameter descriptors for exported
/// functions, or an empty map when `hir-ts` is not enabled.
#[cfg(not(feature = "hir-ts"))]
#[must_use]
pub fn collect_ts_unbound_size_params(
    _hir: &HirModule,
    _types: &radix_types::TypeTable,
    _interner: &crate::lexer::Interner,
    _public_exports: &std::collections::BTreeSet<&String>,
) -> std::collections::BTreeMap<String, Vec<(usize, String, bool)>> {
    std::collections::BTreeMap::new()
}

/// Map compiler-owned GPU builtin `DefId`s to their TypeScript spellings.
///
/// GPU builtins are resolver-owned symbols with no local HIR declaration, so
/// the TS name catalog cannot resolve them; the backend emits a self-contained
/// host placeholder for these `DefId`s. Mirrors the Rust backend's
/// `set_gpu_builtins` seam at the same dispatch boundary.
#[cfg(feature = "hir-ts")]
fn ts_gpu_builtins(
    gpu_builtins: &[(crate::hir::DefId, radix_types::MirKernelBuiltin)],
) -> Vec<(crate::hir::DefId, &'static str)> {
    gpu_builtins
        .iter()
        .map(|(def_id, builtin)| (*def_id, builtin.spelling()))
        .collect()
}

/// Register cross-file `DefIds` from sibling module imports into the Swift codegen.
///
/// A package unit's HIR references types and value variants declared by a
/// sibling module. The Swift name catalog collects only local HIR
/// declarations, so those `DefIds` have no row, and the provider's nominals
/// live inside its package namespace enum rather than at the fold's file
/// scope. Mirroring the Go and TypeScript adapters, register each exported
/// nominal's canonical spelling and route it through the provider namespace;
/// register each imported enum variant with its parent and payload labels.
///
/// The interface's member is the consumer-locale surface spelling; the
/// exporting unit declares the canonical spelling, so every registration maps
/// through `Resolver::imported_export_canonical_name`. Library items keep
/// their library-registry spelling: the bindingless walk skips them so a file
/// interface cannot shadow `libraries`.
#[cfg(feature = "hir-swift")]
fn register_swift_cross_file_defids(
    r#gen: &mut swift::SwiftCodegen<'_>,
    hir: &HirModule,
    analysis: &dyn CodegenAnalysis,
    alias_namespaces: &std::collections::HashMap<String, String>,
) {
    let resolver = analysis.resolver();
    let libraries = analysis.libraries();
    let interner = analysis.interner();
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !resolver.namespace_has_file_interface(binding) {
                continue;
            }
            let Some(namespace) = alias_namespaces.get(interner.resolve(binding)) else {
                continue;
            };
            for export in resolver.imported_file_type_exports(binding) {
                let canonical = resolver.imported_export_canonical_name(binding, export.member);
                r#gen.register_external_def(export.def_id, canonical);
                r#gen.register_external_namespace(export.def_id, namespace);
            }
        }
    }
    for namespace in resolver.file_interface_namespaces() {
        for export in resolver.imported_file_type_exports(namespace) {
            if libraries.items.contains_key(&export.def_id) {
                continue;
            }
            let canonical = resolver.imported_export_canonical_name(namespace, export.member);
            r#gen.register_external_def(export.def_id, canonical);
        }
    }
    for (enum_def, _, variants) in resolver.imported_file_enums() {
        let commune: Vec<_> = resolver
            .commune_fields(enum_def)
            .iter()
            .map(|field| field.name)
            .collect();
        for variant in variants {
            let fields = commune
                .iter()
                .copied()
                .chain(variant.fields.iter().map(|field| field.name))
                .collect();
            r#gen.register_external_def(variant.def_id, variant.name);
            r#gen.register_external_variant(variant.def_id, enum_def, fields);
        }
    }
}

/// Register cross-file `DefIds` from sibling module imports into the Go codegen.
///
/// When a package file imports another local file, the type checker assigns
/// `DefIds` for the exported types via the file interface system. The Go name
/// catalog only collects local HIR declarations, so those cross-file `DefIds`
/// would be unresolvable during code generation. The flattened Go package
/// declares the imported items in a sibling file, so registering the exported
/// member name is enough for the reference to resolve.
///
/// The interface's member is the consumer-locale surface spelling; the
/// exporting unit declares the canonical spelling, so every registration maps
/// through `Resolver::imported_export_canonical_name` exactly as the Rust
/// backend does. Library items keep their library-registry spelling: the
/// bindingless walk skips them so a file interface cannot shadow `libraries`.
#[cfg(feature = "hir-go")]
fn register_go_cross_file_defids(
    r#gen: &mut go::GoCodegen<'_>,
    hir: &HirModule,
    resolver: &crate::semantic::Resolver,
    libraries: &crate::hir::LibraryRegistry,
) {
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !resolver.namespace_has_file_interface(binding) {
                continue;
            }
            for export in resolver.imported_file_type_exports(binding) {
                let canonical = resolver.imported_export_canonical_name(binding, export.member);
                r#gen.register_external_def(export.def_id, canonical);
            }
        }
    }
    for namespace in resolver.file_interface_namespaces() {
        for export in resolver.imported_file_type_exports(namespace) {
            if libraries.items.contains_key(&export.def_id) {
                continue;
            }
            let canonical = resolver.imported_export_canonical_name(namespace, export.member);
            r#gen.register_external_def(export.def_id, canonical);
        }
    }
}

/// Install Go effect, ordering, library, import, and rebuilt struct-default facts.
/// Imported metadata stays in the consumer's identity space; output is a single Go
/// source carrier, with sibling-provider assembly left to the package layer.
#[cfg(feature = "hir-go")]
fn generate_go_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    private_nominal_prefix: Option<&str>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    /// Imported functions that declare a `⇥` channel, keyed by (module path def,
    /// member) with the declared error type. The file interface carries each
    /// member's signature; the facts table only covers this unit's own functions.
    /// A missing signature or error channel adds no row; it is not a diagnostic.
    fn go_imported_failable_members(
        analysis: &dyn CodegenAnalysis,
        hir: &HirModule,
    ) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::TypeId> {
        use crate::hir::HirExpressionKind;
        use crate::hir::visit::HirVisitor;
        /// Inspect call sites in consumer identity space, never provider-owned HIR IDs.
        struct Reads<'u> {
            analysis: &'u dyn CodegenAnalysis,
            found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::TypeId>,
        }
        impl Reads<'_> {
            /// Only a resolved module path supplies namespace-interface function facts.
            fn note(&mut self, object: &crate::hir::HirExpression, member: crate::lexer::Symbol) {
                if let HirExpressionKind::Path(module) = &object.kind
                    && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                    && namespace.kind == crate::semantic::SymbolKind::Module
                    && let Some(err) = self
                        .analysis
                        .resolver()
                        .namespace_file_function_canonical(namespace.name, member)
                        .and_then(|sig| sig.err)
                {
                    self.found.insert((*module, member), err);
                }
            }
        }
        impl HirVisitor for Reads<'_> {
            fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
                match &expr.kind {
                    HirExpressionKind::Call(callee, ..) => {
                        if let HirExpressionKind::Field(object, member) = &callee.kind {
                            self.note(object, *member);
                        }
                    }
                    HirExpressionKind::MethodCall(receiver, method, ..) => self.note(receiver, *method),
                    _ => {}
                }
                crate::hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = Reads { analysis, found: handroll::FxHashMap::default() };
        crate::hir::visit::walk_program(&mut reads, hir);
        reads.found
    }

    /// Full canonical signatures of the namespace-file functions call sites
    /// reach as `module.member`, so argument emission can honor optional and
    /// `mut` slots exactly as a same-module call does.
    fn go_imported_function_sigs(
        analysis: &dyn CodegenAnalysis,
        hir: &HirModule,
    ) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::FuncSig> {
        use crate::hir::HirExpressionKind;
        use crate::hir::visit::HirVisitor;
        /// Inspect call sites in consumer identity space, never provider-owned HIR IDs.
        struct Reads<'u> {
            analysis: &'u dyn CodegenAnalysis,
            found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::FuncSig>,
        }
        impl Reads<'_> {
            /// Only a resolved module path supplies namespace-interface function facts.
            fn note(&mut self, object: &crate::hir::HirExpression, member: crate::lexer::Symbol) {
                if let HirExpressionKind::Path(module) = &object.kind
                    && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                    && namespace.kind == crate::semantic::SymbolKind::Module
                    && let Some(sig) = self
                        .analysis
                        .resolver()
                        .namespace_file_function_canonical(namespace.name, member)
                {
                    self.found.insert((*module, member), sig.clone());
                }
            }
        }
        impl HirVisitor for Reads<'_> {
            fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
                match &expr.kind {
                    HirExpressionKind::Call(callee, ..) => {
                        if let HirExpressionKind::Field(object, member) = &callee.kind {
                            self.note(object, *member);
                        }
                    }
                    HirExpressionKind::MethodCall(receiver, method, ..) => self.note(receiver, *method),
                    _ => {}
                }
                crate::hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = Reads { analysis, found: handroll::FxHashMap::default() };
        crate::hir::visit::walk_program(&mut reads, hir);
        reads.found
    }

    /// Leading run-time size parameters of imported `module.member` callees,
    /// computed from each carried provider's own HIR so the consumer's call
    /// fills the same leading slots the provider's declaration emits. Facts
    /// are keyed in the consumer's identity space; a missing edge, member, or
    /// function keeps the conservative `go_size_value_unbound` decline.
    #[cfg(feature = "hir-go")]
    fn go_imported_runtime_size_params(
        analysis: &dyn CodegenAnalysis,
        hir: &HirModule,
    ) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), Vec<(usize, String)>> {
        use crate::hir::HirExpressionKind;
        use crate::hir::HirItemKind;
        use crate::hir::visit::{HirVisitor, walk_program};

        // Import specifier of each namespace path def, in consumer identity space.
        let module_paths: handroll::FxHashMap<crate::hir::DefId, crate::lexer::Symbol> = hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Import(import) if !import.selective && import.target.is_none() => Some(
                    import
                        .items
                        .iter()
                        .map(move |import_item| (import_item.def_id, import.path)),
                ),
                _ => None,
            })
            .flatten()
            .collect();

        /// Inspect call sites in consumer identity space, never provider-owned HIR IDs.
        struct Reads<'u> {
            analysis: &'u dyn CodegenAnalysis,
            module_paths: &'u handroll::FxHashMap<crate::hir::DefId, crate::lexer::Symbol>,
            found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), Vec<(usize, String)>>,
        }
        impl Reads<'_> {
            /// Only a resolved module path with an interface function carries
            /// provider size facts.
            fn note(&mut self, object: &crate::hir::HirExpression, member: crate::lexer::Symbol) {
                if let HirExpressionKind::Path(module) = &object.kind
                    && let Some(path) = self.module_paths.get(module).copied()
                    && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                    && namespace.kind == crate::semantic::SymbolKind::Module
                    && self
                        .analysis
                        .resolver()
                        .namespace_file_function_canonical(namespace.name, member)
                        .is_some()
                    && let Some(sizes) = go_provider_size_params(self.analysis, path, namespace.name, member)
                {
                    self.found.insert((*module, member), sizes);
                }
            }
        }
        impl HirVisitor for Reads<'_> {
            fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
                match &expr.kind {
                    HirExpressionKind::Call(callee, ..) => {
                        if let HirExpressionKind::Field(object, member) = &callee.kind {
                            self.note(object, *member);
                        }
                    }
                    HirExpressionKind::MethodCall(receiver, method, ..) => {
                        self.note(receiver, *method);
                    }
                    _ => {}
                }
                crate::hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = Reads { analysis, module_paths: &module_paths, found: handroll::FxHashMap::default() };
        walk_program(&mut reads, hir);
        reads.found
    }

    /// The leading size parameters one carried provider's exported function
    /// takes, computed from the provider's own HIR. Kernels keep their
    /// decline; a missing edge or member contributes no facts, and names stay
    /// owned because the two units intern independently.
    #[cfg(feature = "hir-go")]
    fn go_provider_size_params(
        analysis: &dyn CodegenAnalysis,
        import_path: crate::lexer::Symbol,
        namespace: crate::lexer::Symbol,
        member: crate::lexer::Symbol,
    ) -> Option<Vec<(usize, String)>> {
        let provider = match analysis.provider(analysis.interner().resolve(import_path))? {
            CodegenProvider::Unit(unit) => unit,
            CodegenProvider::Failed { .. } => return None,
        };
        let canonical = analysis
            .resolver()
            .imported_export_canonical_name(namespace, member);
        let canonical = analysis.interner().resolve(canonical);
        for item in &provider.hir().items {
            let crate::hir::HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            if func.is_kernel || provider.interner().resolve(func.name) != canonical {
                continue;
            }
            let sizes = radix_hir_go::unbound_size_param_descriptors(provider.types(), func);
            return (!sizes.is_empty()).then_some(
                sizes
                    .into_iter()
                    .map(|(index, name)| (index, provider.interner().resolve(name).to_owned()))
                    .collect(),
            );
        }
        None
    }

    fn go_imported_comparable_params(
        analysis: &dyn CodegenAnalysis,
        hir: &HirModule,
    ) -> radix_hir::comparable_keys::ImportedComparableParams {
        let mut imported = radix_hir::comparable_keys::ImportedComparableParams {
            nominals: analysis.resolver().imported_comparable_nominals().clone(),
            ..Default::default()
        };
        for item in &hir.items {
            let crate::hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.selective {
                for import_item in &import.items {
                    if let Some(flags) = analysis
                        .resolver()
                        .namespace_file_function_comparable_canonical(import.path, import_item.name)
                    {
                        imported.nominals.insert(import_item.def_id, flags.to_vec());
                    }
                    if let Some(names) = analysis
                        .resolver()
                        .namespace_file_function_param_names_canonical(import.path, import_item.name)
                    {
                        imported
                            .def_func_param_names
                            .insert(import_item.def_id, names.to_vec());
                    }
                }
                continue;
            }
            let Some(namespace) = analysis.resolver().get_symbol(item.def_id) else {
                continue;
            };
            if namespace.kind != crate::semantic::SymbolKind::Module {
                continue;
            }
            for member in analysis
                .resolver()
                .namespace_file_export_names(namespace.name)
            {
                if let Some(flags) = analysis
                    .resolver()
                    .namespace_file_function_comparable_canonical(namespace.name, member)
                {
                    imported.funcs.insert((item.def_id, member), flags.to_vec());
                }
                if let Some(names) = analysis
                    .resolver()
                    .namespace_file_function_param_names_canonical(namespace.name, member)
                {
                    imported
                        .ns_func_param_names
                        .insert((item.def_id, member), names.to_vec());
                }
            }
        }
        imported
    }

    let mut r#gen = go::GoCodegen::new(hir, analysis.types(), analysis.interner());
    if let Some(prefix) = private_nominal_prefix {
        r#gen.set_private_nominal_prefix(prefix, hir);
    }
    r#gen.set_display_tokens(display_tokens_for_module(analysis));
    r#gen.set_failable_facts(&failable_facts(analysis.function_facts()));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
    r#gen.set_library_registry(analysis.libraries());
    r#gen.set_imported_constants(go_imported_constants(analysis, hir));
    r#gen.set_console_sinks(go_console_sinks(analysis, hir));
    r#gen.set_console_writes(go_console_writes(analysis, hir));
    r#gen.set_time_sleeps(go_time_sleeps(analysis, hir));
    r#gen.set_imported_selective_bindings(go_selective_import_bindings(analysis, hir));
    r#gen.set_imported_generators(go_imported_generators(analysis, hir));
    if hir.entry.is_some() {
        r#gen.set_imported_ad_routes(go_imported_ad_routes(analysis)?);
    }
    r#gen.set_imported_failable_members(go_imported_failable_members(analysis, hir));
    r#gen.set_imported_function_sigs(go_imported_function_sigs(analysis, hir));
    r#gen.set_imported_runtime_size_params(go_imported_runtime_size_params(analysis, hir));
    register_go_cross_file_defids(&mut r#gen, hir, analysis.resolver(), analysis.libraries());
    let mut statics = handroll::FxHashMap::default();
    let mut imported_structs = Vec::new();
    for (def_id, fields, _, _) in analysis.resolver().imported_file_structs() {
        let mut instance_fields = Vec::with_capacity(fields.len());
        for field in fields {
            if field.modifier == Some(radix_syntax::FieldModifier::Const) {
                if let Some(init) = field.init {
                    statics.insert((def_id, field.name), init);
                }
                continue;
            }
            // The resolver rebuilt this default in the importer's symbol and
            // type space; the declaring file's own expression indexes a
            // different interner and must never be read here.
            instance_fields.push(go::ImportedStructField {
                name: field.name,
                ty: field.ty,
                sponte: field.optional,
                init: field.init,
            });
        }
        imported_structs.push((def_id, instance_fields));
    }
    r#gen.set_imported_static_fields(statics);
    r#gen.set_imported_structs(imported_structs);
    let imported_comparable = go_imported_comparable_params(analysis, hir);
    r#gen.set_imported_comparable_params(imported_comparable.nominals, imported_comparable.funcs);
    r#gen.set_imported_function_param_names(
        imported_comparable.ns_func_param_names,
        imported_comparable.def_func_param_names,
    );
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    // WHY: a module with a lowered lane launch names `faberGeneratedWorkerCount`,
    // so it always carries the declaration (the runtime default when the
    // invocation pins no count).
    let count = host_worker_count
        .or_else(|| go::module_has_lane_launch(hir).then_some(crate::driver::HostWorkerCount::RuntimeDefault));
    let code = match count {
        Some(count) => go::with_host_worker_count(output.code, count),
        None => output.code,
    };
    Ok(crate::Output::Go(crate::GoOutput { code }))
}

/// Collect provider-owned route and handler names without interpreting their IDs
/// in the consumer's arenas. Repeated import edges contribute one table entry;
/// package analysis owns duplicate-route validation across distinct providers.
/// The result is sorted by route then handler, with identical pairs collapsed.
/// Missing edges are skipped; explicitly failed provider edges return an error.
#[cfg(feature = "hir-go")]
fn go_imported_ad_routes(analysis: &dyn CodegenAnalysis) -> Result<Vec<(String, String)>, CodegenError> {
    /// Mark before recursion so repeated aliases do not re-enter a carried provider.
    /// Pointer identity is valid only while this borrowed provider graph stays alive.
    fn collect(
        analysis: &dyn CodegenAnalysis,
        routes: &mut std::collections::BTreeSet<(String, String)>,
        visited: &mut std::collections::HashSet<*const crate::hir::HirModule>,
    ) -> Result<(), CodegenError> {
        if !mark_go_provider_seen(visited, analysis.hir()) {
            return Ok(());
        }
        let mut keys = analysis.provider_keys();
        keys.sort();
        for key in keys {
            match analysis.provider(&key) {
                Some(CodegenProvider::Unit(provider)) => {
                    for item in &provider.hir().items {
                        let crate::hir::HirItemKind::Function(func) = &item.kind else {
                            continue;
                        };
                        if let Some(route) = item
                            .annotations
                            .iter()
                            .find_map(|a| a.ad_route(provider.interner()))
                        {
                            routes.insert((
                                provider.interner().resolve(route).to_owned(),
                                provider.interner().resolve(func.name).to_owned(),
                            ));
                        }
                    }
                    collect(&*provider, routes, visited)?;
                }
                Some(CodegenProvider::Failed { message }) => {
                    return Err(CodegenError {
                        message: format!("cannot collect Go routes from `{key}`: {message}"),
                        args: vec![DiagnosticArg::new("issue", "go_route_provider_failed")],
                    });
                }
                None => {}
            }
        }
        Ok(())
    }
    let mut routes = std::collections::BTreeSet::new();
    let mut visited = std::collections::HashSet::new();
    collect(analysis, &mut routes, &mut visited)?;
    Ok(routes.into_iter().collect())
}

/// Record a provider module once even when several import aliases point to it.
#[cfg(feature = "hir-go")]
fn mark_go_provider_seen(
    visited: &mut std::collections::HashSet<*const crate::hir::HirModule>,
    hir: &crate::hir::HirModule,
) -> bool {
    visited.insert(std::ptr::from_ref(hir))
}

/// Folded imported module constants read as `module.NAME` in `hir`.
///
/// Go output is one `main` package, so a provider module has no Go namespace:
/// each such read prints the folded literal the file interface carries (the
/// same value source as the MIR lowering's imported-constant map).
#[cfg(feature = "hir-go")]
fn go_imported_constants(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), go::ImportedConst> {
    use crate::file_interface::InterfaceConstValue;
    use crate::hir::HirExpressionKind;
    use crate::hir::visit::HirVisitor;
    /// Record only scalar interface constants actually read through a module path.
    struct Reads<'u> {
        analysis: &'u dyn CodegenAnalysis,
        found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), go::ImportedConst>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let HirExpressionKind::Field(object, member) = &expr.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                && namespace.kind == crate::semantic::SymbolKind::Module
                && let Some(value) = self
                    .analysis
                    .resolver()
                    .namespace_file_const_value_canonical(namespace.name, *member)
            {
                let value = match value {
                    InterfaceConstValue::Int(v) => go::ImportedConst::Int(*v),
                    InterfaceConstValue::Float(v) => go::ImportedConst::Float(*v),
                    InterfaceConstValue::Bool(v) => go::ImportedConst::Bool(*v),
                    InterfaceConstValue::Text(v) => go::ImportedConst::Text(v.clone()),
                    // The Go emitter inlines scalars only; a list keeps the
                    // package-linked read.
                    InterfaceConstValue::List(_) => return crate::hir::visit::walk_expr(self, expr),
                };
                self.found.insert((*module, *member), value);
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, found: handroll::FxHashMap::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

// The two Norma timer wrappers both materialize the same leaf route. Only
// resolved library members with their expected signature get this lowering.
#[cfg(feature = "hir-go")]
fn go_time_sleeps(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashSet<(crate::hir::DefId, crate::lexer::Symbol)> {
    use crate::hir::{HirExpressionKind, HirItemKind, visit::HirVisitor};
    use radix_types::{Primitive, Type};
    struct Reads<'a> {
        analysis: &'a dyn CodegenAnalysis,
        hir: &'a HirModule,
        found: handroll::FxHashSet<(crate::hir::DefId, crate::lexer::Symbol)>,
    }
    impl Reads<'_> {
        fn note(&mut self, receiver: &crate::hir::HirExpression, member: crate::lexer::Symbol) {
            let HirExpressionKind::Path(module) = receiver.kind else {
                return;
            };
            let resolver = self.analysis.resolver();
            let Some(namespace) = resolver.get_symbol(module) else {
                return;
            };
            if namespace.kind != crate::semantic::SymbolKind::Module {
                return;
            }
            let Some(path) = self.hir.items.iter().find_map(|item| {
                let HirItemKind::Import(import) = &item.kind else {
                    return None;
                };
                (!import.selective && import.items.iter().any(|entry| entry.def_id == module)).then_some(import.path)
            }) else {
                return;
            };
            let path = self.analysis.interner().resolve(path);
            let identity = resolver.namespace_file_identity(namespace.name);
            if !matches!(path, "norma:time" | "norma/time")
                || !matches!(identity,
                Some(id) if id.module_path.as_slice() == ["time"] &&
                    (id.provider == "norma" || id.package.as_deref() == Some("norma")))
            {
                return;
            }
            let canonical = resolver.imported_export_canonical_name(namespace.name, member);
            let name = self.analysis.interner().resolve(canonical);
            if !matches!(name, "sleep" | "sleep_async") {
                return;
            }
            let Some(sig) = resolver.namespace_file_function_canonical(namespace.name, member) else {
                return;
            };
            if sig.type_params.is_empty()
                && !sig.is_generator
                && sig.err.is_none()
                && sig.is_async == (name == "sleep_async")
                && match self.analysis.types().get(sig.ret) {
                    Type::Primitive(Primitive::Void) => !sig.is_async,
                    Type::Promise(inner) => {
                        sig.is_async && matches!(self.analysis.types().get(*inner), Type::Primitive(Primitive::Void))
                    }
                    _ => false,
                }
                && matches!(sig.params.as_slice(), [param] if matches!(self.analysis.types().get(param.ty), Type::Primitive(Primitive::Int)))
            {
                self.found.insert((module, member));
            }
        }
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            match &expr.kind {
                HirExpressionKind::Field(receiver, member) => self.note(receiver, *member),
                HirExpressionKind::MethodCall(receiver, member, ..) => self.note(receiver, *member),
                _ => {}
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, hir, found: handroll::FxHashSet::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// Resolve console writes by library identity and signature, not their spelling alone.
#[cfg(feature = "hir-go")]
fn go_console_writes(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), go::StdioWriteShim> {
    use crate::hir::{HirExpressionKind, HirItemKind, visit::HirVisitor};
    struct Reads<'a> {
        analysis: &'a dyn CodegenAnalysis,
        hir: &'a HirModule,
        found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), go::StdioWriteShim>,
    }
    impl Reads<'_> {
        fn note(&mut self, receiver: &crate::hir::HirExpression, member: crate::lexer::Symbol) {
            let HirExpressionKind::Path(module) = receiver.kind else {
                return;
            };
            let resolver = self.analysis.resolver();
            let Some(namespace) = resolver.get_symbol(module) else {
                return;
            };
            if namespace.kind != crate::semantic::SymbolKind::Module {
                return;
            }
            let Some(path) = self.hir.items.iter().find_map(|item| {
                let HirItemKind::Import(import) = &item.kind else {
                    return None;
                };
                (!import.selective && import.items.iter().any(|entry| entry.def_id == module)).then_some(import.path)
            }) else {
                return;
            };
            if !is_console_module(
                self.analysis.interner().resolve(path),
                resolver.namespace_file_identity(namespace.name),
            ) {
                return;
            }
            let canonical = resolver.imported_export_canonical_name(namespace.name, member);
            let shim = match self.analysis.interner().resolve(canonical) {
                "print" | "write_line" => go::StdioWriteShim::Line,
                "write_partial" => go::StdioWriteShim::Partial,
                "write_bytes" => go::StdioWriteShim::Bytes,
                _ => return,
            };
            if resolver
                .namespace_file_function_canonical(namespace.name, member)
                .is_some_and(|sig| stdio_write_sig_matches(self.analysis.types(), sig, shim))
            {
                self.found.insert((module, member), shim);
            }
        }
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            match &expr.kind {
                HirExpressionKind::Field(receiver, member) => self.note(receiver, *member),
                HirExpressionKind::MethodCall(receiver, member, ..) => self.note(receiver, *member),
                _ => {}
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, hir, found: handroll::FxHashMap::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// `norma:console` sink constants this unit writes through by module path.
///
/// A whole-module `norma:console` import has no Go namespace binding for its
/// constants (the assembled namespace variable for a carried library binds the
/// library's functions only), so `console.out ⇇ item` would reference an
/// undeclared `console`. The dispatch seam records the sink identity keyed by
/// the import binding def and the member, and the leaf lowers the write to the
/// raw stdout/stderr write the console body makes.
#[cfg(feature = "hir-go")]
fn go_console_sinks(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), go::ConsoleSink> {
    use crate::hir::HirExpressionKind;
    use crate::hir::HirItemKind;
    use crate::hir::visit::HirVisitor;
    use go::ConsoleSink;

    /// The source import specifier that introduced `module` as a namespace.
    fn import_path_for_module(hir: &HirModule, module: crate::hir::DefId) -> Option<crate::lexer::Symbol> {
        hir.items.iter().find_map(|item| {
            let HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            import
                .items
                .iter()
                .any(|entry| entry.def_id == module)
                .then_some(import.path)
        })
    }

    /// Record console sink constants reached as a `SinkInto` receiver.
    struct Reads<'u> {
        analysis: &'u dyn CodegenAnalysis,
        hir: &'u HirModule,
        found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), ConsoleSink>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let HirExpressionKind::SinkInto { sink, .. } = &expr.kind
                && let HirExpressionKind::Field(object, member) = &sink.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                && namespace.kind == crate::semantic::SymbolKind::Module
                && let Some(import_path) = import_path_for_module(self.hir, *module)
                && is_console_module(
                    self.analysis.interner().resolve(import_path),
                    self.analysis
                        .resolver()
                        .namespace_file_identity(namespace.name),
                )
                && self
                    .analysis
                    .resolver()
                    .namespace_file_const(namespace.name, *member)
                    .is_some()
            {
                // The member may be projected under a locale surface spelling;
                // the sink identity is the canonical export name.
                let canonical = self
                    .analysis
                    .resolver()
                    .imported_export_canonical_name(namespace.name, *member);
                let kind = match self.analysis.interner().resolve(canonical) {
                    "out" => Some(ConsoleSink::Out),
                    "err" => Some(ConsoleSink::Err),
                    _ => None,
                };
                if let Some(kind) = kind {
                    self.found.insert((*module, *member), kind);
                }
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, hir, found: handroll::FxHashMap::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// `norma:console` sink constants this unit writes through by module path.
///
/// A whole-module `norma:console` import emits no value for its constants
/// (the namespace member spelling `crate::console::<member>` resolves only
/// for the module's types and functions), so `console.out ⇇ item` would fail
/// rustc with E0425 on an unresolved value. The dispatch seam records the
/// sink identity keyed by the import binding def and the member, and the
/// leaf lowers the write to the raw stdout/stderr write the console body
/// makes. Mirrors the Go seam's walk exactly.
#[cfg(feature = "hir-rust")]
pub fn rust_console_sinks(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), rust::ConsoleSink> {
    use crate::hir::HirExpressionKind;
    use crate::hir::HirItemKind;
    use crate::hir::visit::HirVisitor;
    use rust::ConsoleSink;

    /// The source import specifier that introduced `module` as a namespace.
    fn import_path_for_module(hir: &HirModule, module: crate::hir::DefId) -> Option<crate::lexer::Symbol> {
        hir.items.iter().find_map(|item| {
            let HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            import
                .items
                .iter()
                .any(|entry| entry.def_id == module)
                .then_some(import.path)
        })
    }

    /// Record console sink constants reached as a `SinkInto` receiver.
    struct Reads<'u> {
        analysis: &'u dyn CodegenAnalysis,
        hir: &'u HirModule,
        found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), ConsoleSink>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let HirExpressionKind::SinkInto { sink, .. } = &expr.kind
                && let HirExpressionKind::Field(object, member) = &sink.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                && namespace.kind == crate::semantic::SymbolKind::Module
                && let Some(import_path) = import_path_for_module(self.hir, *module)
                && is_console_module(
                    self.analysis.interner().resolve(import_path),
                    self.analysis
                        .resolver()
                        .namespace_file_identity(namespace.name),
                )
                && self
                    .analysis
                    .resolver()
                    .namespace_file_const(namespace.name, *member)
                    .is_some()
            {
                // The member may be projected under a locale surface spelling;
                // the sink identity is the canonical export name.
                let canonical = self
                    .analysis
                    .resolver()
                    .imported_export_canonical_name(namespace.name, *member);
                let kind = match self.analysis.interner().resolve(canonical) {
                    "out" => Some(ConsoleSink::Out),
                    "err" => Some(ConsoleSink::Err),
                    _ => None,
                };
                if let Some(kind) = kind {
                    self.found.insert((*module, *member), kind);
                }
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, hir, found: handroll::FxHashMap::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// Go identities of selectively imported members, keyed by each item's
/// caller-owned binding def.
///
/// Go has no per-value import form, so the backend emits a package-level
/// declaration per member. This walk resolves every selective member against
/// the file interface installed under the import path (the same keying the
/// resolver's selective pass uses) and records the identity the Go backend
/// can spell: a folded const, a console write shim, or a type member (whose
/// Go references spell the underlying type, so no declaration is needed).
/// A member with no record here is refused by name at emission.
#[cfg(feature = "hir-go")]
fn go_selective_import_bindings(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<crate::hir::DefId, go::ImportedSelectiveBinding> {
    use crate::file_interface::InterfaceConstValue;
    use crate::hir::HirItemKind;
    use go::{ImportedSelectiveBinding, StdioWriteShim};

    let resolver = analysis.resolver();
    let types = analysis.types();
    let mut found = handroll::FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if !import.selective || !resolver.namespace_has_file_interface(import.path) {
            continue;
        }
        for import_item in &import.items {
            let exported = import_item.name;
            let canonical = resolver.imported_export_canonical_name(import.path, exported);
            if let Some(sig) = resolver.namespace_file_function(import.path, exported) {
                // WHY: the console write shims spell the console *library*
                // module's bodies — the one member family the Go backend owns
                // a stdout/stderr spelling for. The canonical name and the
                // fixed signature alone never identify the provider: a local
                // sibling module that happens to export `print(string) ⇥`
                // would be silently replaced by the shim and its own body
                // never run. Both the import path and the interface identity
                // must name `norma:console` before a shim is installed;
                // anything else falls through to the named refusal.
                if !is_console_module(
                    analysis.interner().resolve(import.path),
                    resolver.namespace_file_identity(import.path),
                ) {
                    continue;
                }
                let shim = match analysis.interner().resolve(canonical) {
                    "print" | "write_line" => StdioWriteShim::Line,
                    "write_partial" => StdioWriteShim::Partial,
                    "write_bytes" => StdioWriteShim::Bytes,
                    _ => continue,
                };
                if !stdio_write_sig_matches(types, sig, shim) {
                    continue;
                }
                found.insert(import_item.def_id, ImportedSelectiveBinding::StdioWrite(shim));
            } else if let Some(ty) = resolver.namespace_file_const(import.path, exported) {
                let Some(value) = resolver.namespace_file_const_value_canonical(import.path, canonical) else {
                    continue;
                };
                let value = match value {
                    InterfaceConstValue::Int(v) => go::ImportedConst::Int(*v),
                    InterfaceConstValue::Float(v) => go::ImportedConst::Float(*v),
                    InterfaceConstValue::Bool(v) => go::ImportedConst::Bool(*v),
                    InterfaceConstValue::Text(v) => go::ImportedConst::Text(v.clone()),
                    // A list const has no single-file identity on this target.
                    InterfaceConstValue::List(_) => continue,
                };
                // TARGET: an unaliased const whose provider is a package
                // module needs no consumer-side declaration: package
                // assembly flattens the provider's own Go file into the same
                // `package main`, and that file already declares the member
                // under the binding's spelling. Re-declaring it here is a
                // duplicate declaration `go build` rejects. An aliased
                // binding, or an interface without the package identity (a
                // contract install or the single-file driver path, where no
                // provider file travels), keeps its own declaration.
                if import_item.alias.is_none()
                    && canonical == exported
                    && matches!(
                        resolver.namespace_file_identity(import.path),
                        Some(identity) if identity.provider == "package"
                    )
                {
                    found.insert(import_item.def_id, ImportedSelectiveBinding::ProviderConst);
                } else {
                    found.insert(import_item.def_id, ImportedSelectiveBinding::Const { value, ty });
                }
            } else if resolver
                .namespace_file_type(import.path, exported)
                .is_some()
            {
                // A type member carries no Go value to bind: every reference
                // spells the underlying type through its TypeId.
                found.insert(import_item.def_id, ImportedSelectiveBinding::TypeMember);
            }
        }
    }
    found
}

/// Whether an import edge names the console library module: the path spells
/// `norma:console` (either separator form) and the interface identity agrees.
///
/// EDGE: the same module carries two documented identity shapes
/// (`lib/norma/locale/*/pack.toml`): `provider = "norma"` on the driver path
/// and `provider = "package", package = "norma"` on the package path. A
/// local sibling module never matches: its path is relative (`./…`), and a
/// project named `norma` still imports its own `console.fab` by a relative
/// path, never by the library spelling.
#[cfg(any(feature = "hir-go", feature = "hir-rust"))]
fn is_console_module(import_path: &str, identity: Option<&crate::file_interface::InterfaceLibraryIdentity>) -> bool {
    let Some((provider, module)) = import_path.split_once([':', '/']) else {
        return false;
    };
    if provider != "norma" || module != "console" {
        return false;
    }
    matches!(
        identity,
        Some(identity)
            if identity.module_path.as_slice() == ["console"]
                && (identity.provider == "norma"
                    || identity.package.as_deref() == Some("norma"))
    )
}

/// Whether the interface signature of a console write member is the fixed
/// shape checked here: one parameter (text, or a byte list), a void result,
/// a declared alternate-exit channel, no generics, and neither async nor generator
/// posture. Parameter access modes are not tested by this predicate.
#[cfg(feature = "hir-go")]
fn stdio_write_sig_matches(
    types: &radix_types::TypeTable,
    sig: &radix_types::FuncSig,
    shim: go::StdioWriteShim,
) -> bool {
    use radix_types::{BitsWidth, Primitive, Type};
    if !sig.type_params.is_empty() || sig.is_async || sig.is_generator || sig.err.is_none() {
        return false;
    }
    if !matches!(types.get(sig.ret), Type::Primitive(Primitive::Void)) {
        return false;
    }
    let [param] = sig.params.as_slice() else {
        return false;
    };
    match types.get(param.ty) {
        Type::Primitive(Primitive::String)
            if matches!(shim, go::StdioWriteShim::Line | go::StdioWriteShim::Partial) =>
        {
            true
        }
        Type::Array(element)
            if matches!(types.get(*element), Type::Bits(BitsWidth::B8))
                && matches!(shim, go::StdioWriteShim::Bytes) =>
        {
            true
        }
        _ => false,
    }
}

/// Record synchronous imported generator calls with an array return as their yield type.
/// Only `module.member(..)` calls with no declared error channel qualify. Missing,
/// async, failable, or non-array signatures leave no entry for the leaf to consume.
#[cfg(feature = "hir-go")]
fn go_imported_generators(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::TypeId> {
    use crate::hir::HirExpressionKind;
    use crate::hir::visit::HirVisitor;
    /// Keep yield-type metadata at calls that the synchronous generator route recognizes.
    struct Reads<'u> {
        analysis: &'u dyn CodegenAnalysis,
        found: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), radix_types::TypeId>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let HirExpressionKind::Call(callee, ..) = &expr.kind
                && let HirExpressionKind::Field(object, member) = &callee.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && let Some(namespace) = self.analysis.resolver().get_symbol(*module)
                && namespace.kind == crate::semantic::SymbolKind::Module
                && let Some(sig) = self
                    .analysis
                    .resolver()
                    .namespace_file_function_canonical(namespace.name, *member)
                && sig.is_generator
                && !sig.is_async
                && sig.err.is_none()
                && let radix_types::Type::Array(elem) = self.analysis.types().get(sig.ret)
            {
                self.found.insert((*module, *member), *elem);
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads { analysis, found: handroll::FxHashMap::default() };
    crate::hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-go"))]
fn generate_go_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _private_nominal_prefix: Option<&str>,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirGo))
}

/// Swift package-member runtime requirements shared across analyzed units.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwiftPackageMemberNeeds {
    pub foundation: bool,
    pub darwin: bool,
    pub regex_runtime: bool,
    pub decimal: bool,
    pub exact_int: bool,
    pub sync_generator: bool,
    pub float_display: bool,
    pub bits: bool,
    pub at: bool,
    pub trap: bool,
    pub valor: bool,
    pub format: bool,
    pub json: bool,
    pub try_bang: bool,
    pub faber_runtime: bool,
    pub ref_box: bool,
    pub bounded_string: bool,
    pub runtime_error: bool,
    pub primitive_throws: bool,
}

/// Package-member source and the union of requirements discovered for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwiftPackageMemberOutput {
    pub code: String,
    pub needs: SwiftPackageMemberNeeds,
}

/// Emit a Swift package member inside a caseless namespace enum.
///
/// `alias_namespaces` is keyed by the source import binding (alias when present,
/// otherwise the imported name); import binding identities are recovered from HIR.
#[cfg(feature = "hir-swift")]
pub fn generate_swift_package_member_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    namespace: &str,
    alias_namespaces: &std::collections::HashMap<String, String>,
    helper_seed: &SwiftPackageMemberNeeds,
) -> Result<SwiftPackageMemberOutput, CodegenError> {
    radix_codegen_shared::reject_reduction_binder_conversion(hir, Target::HirSwift)?;
    let mut generator = swift::SwiftCodegen::new(hir, analysis.types(), analysis.interner());
    generator.set_discard_bindings(analysis.discard_binding_exprs().iter().copied());
    generator.set_display_tokens(display_tokens_for_module(analysis));
    generator.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
    generator.set_word_routes(&analysis.tensor_edge_policies().word_routes);
    generator.set_failable_facts(&failable_facts(analysis.function_facts()));
    generator.set_output_mode(swift::OutputMode::PackageMember, Some(namespace));

    let routes = swift_alias_routes(hir, analysis.interner(), alias_namespaces);
    generator.set_alias_namespaces(&routes);
    register_swift_cross_file_defids(&mut generator, hir, analysis, alias_namespaces);

    let (needs, helpers) = package_member_seed(helper_seed);
    generator.set_runtime_helper_seed(&needs, helpers);
    let output = generator.generate(hir, analysis.types(), analysis.interner())?;
    Ok(SwiftPackageMemberOutput {
        code: output.code,
        needs: package_member_requirements(&output.needs, &output.runtime_helpers),
    })
}

/// Preserve the package-member adapter signature when Swift emission is disabled.
#[cfg(not(feature = "hir-swift"))]
pub fn generate_swift_package_member_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _namespace: &str,
    _alias_namespaces: &std::collections::HashMap<String, String>,
    _helper_seed: &SwiftPackageMemberNeeds,
) -> Result<SwiftPackageMemberOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirSwift))
}

#[cfg(feature = "hir-swift")]
fn swift_alias_routes(
    hir: &HirModule,
    interner: &Interner,
    alias_namespaces: &std::collections::HashMap<String, String>,
) -> std::collections::HashMap<crate::hir::DefId, String> {
    let mut routes = std::collections::HashMap::new();
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.selective {
            continue;
        }
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if let Some(target) = alias_namespaces.get(interner.resolve(binding)) {
                routes.insert(import_item.def_id, target.clone());
            }
        }
    }
    routes
}

/// Emit a package entry unit with the unioned runtime requirements and sibling namespace routes.
#[cfg(feature = "hir-swift")]
pub fn generate_swift_package_entry_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    alias_namespaces: &std::collections::HashMap<String, String>,
    helper_seed: &SwiftPackageMemberNeeds,
) -> Result<SwiftPackageMemberOutput, CodegenError> {
    radix_codegen_shared::reject_reduction_binder_conversion(hir, Target::HirSwift)?;
    let mut generator = swift::SwiftCodegen::new(hir, analysis.types(), analysis.interner());
    generator.set_discard_bindings(analysis.discard_binding_exprs().iter().copied());
    generator.set_display_tokens(display_tokens_for_module(analysis));
    generator.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
    generator.set_word_routes(&analysis.tensor_edge_policies().word_routes);
    generator.set_failable_facts(&failable_facts(analysis.function_facts()));
    generator.set_output_mode(swift::OutputMode::Application, None);
    generator.set_package_imports_elided(true);
    generator.set_alias_namespaces(&swift_alias_routes(hir, analysis.interner(), alias_namespaces));
    register_swift_cross_file_defids(&mut generator, hir, analysis, alias_namespaces);
    let (needs, helpers) = package_member_seed(helper_seed);
    generator.set_runtime_helper_seed(&needs, helpers);
    let output = generator.generate(hir, analysis.types(), analysis.interner())?;
    Ok(SwiftPackageMemberOutput {
        code: output.code,
        needs: package_member_requirements(&output.needs, &output.runtime_helpers),
    })
}

/// Preserve the package-entry adapter signature when Swift emission is disabled.
#[cfg(not(feature = "hir-swift"))]
pub fn generate_swift_package_entry_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _alias_namespaces: &std::collections::HashMap<String, String>,
    _helper_seed: &SwiftPackageMemberNeeds,
) -> Result<SwiftPackageMemberOutput, CodegenError> {
    Err(unavailable_target_error(Target::HirSwift))
}

#[cfg(feature = "hir-swift")]
fn package_member_seed(seed: &SwiftPackageMemberNeeds) -> (swift::SwiftNeeds, swift::RuntimeHelpers) {
    let mut needs = swift::SwiftNeeds::default();
    needs.imports.foundation = seed.foundation;
    needs.imports.darwin = seed.darwin;
    needs.imports.regex_runtime = seed.regex_runtime;
    needs.helpers.decimal = seed.decimal;
    needs.helpers.exact_int = seed.exact_int;
    needs.helpers.sync_generator = seed.sync_generator;
    needs.helpers.bounded_string = seed.bounded_string;
    let helpers = swift::RuntimeHelpers {
        formatting: swift::RuntimeFormattingHelpers {
            uses_float_display: seed.float_display,
            uses_bits_helper: seed.bits,
            uses_at_helper: seed.at,
        },
        support: swift::RuntimeSupportHelpers { uses_trap_helpers: seed.trap, uses_valor: seed.valor },
        uses_format_helper: seed.format,
        uses_json: seed.json,
        uses_try_bang: seed.try_bang,
        uses_faber_runtime: seed.faber_runtime,
        uses_ref_box: seed.ref_box,
        uses_runtime_error: seed.runtime_error,
        has_primitive_throws: seed.primitive_throws,
    };
    (needs, helpers)
}

#[cfg(feature = "hir-swift")]
fn package_member_requirements(needs: &swift::SwiftNeeds, helpers: &swift::RuntimeHelpers) -> SwiftPackageMemberNeeds {
    SwiftPackageMemberNeeds {
        foundation: needs.imports.foundation,
        darwin: needs.imports.darwin,
        regex_runtime: needs.imports.regex_runtime,
        decimal: needs.helpers.decimal,
        exact_int: needs.helpers.exact_int,
        sync_generator: needs.helpers.sync_generator,
        float_display: helpers.formatting.uses_float_display,
        bits: helpers.formatting.uses_bits_helper,
        at: helpers.formatting.uses_at_helper,
        trap: helpers.support.uses_trap_helpers,
        valor: helpers.support.uses_valor,
        format: helpers.uses_format_helper,
        json: helpers.uses_json,
        try_bang: helpers.uses_try_bang,
        faber_runtime: helpers.uses_faber_runtime,
        ref_box: helpers.uses_ref_box,
        bounded_string: needs.helpers.bounded_string,
        runtime_error: helpers.uses_runtime_error,
        primitive_throws: helpers.has_primitive_throws,
    }
}

/// Install Swift effect/ordering/display facts and translate the shared output mode.
/// The optional module name is passed through unchanged; the leaf owns its rendering.
#[cfg(feature = "hir-swift")]
fn generate_swift_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    output_mode: OutputMode,
    module_name: Option<&str>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    /// Copy call/function shape relations and runtime size witnesses into the Swift leaf.
    /// Keep the adapter under the entry point's existing availability gate.
    #[must_use]
    fn swift_shape_obligations(obligations: &crate::semantic::ShapeObligationTable) -> swift::SwiftShapeObligations {
        use swift::{RuntimeSizeBinding, ShapeRelation, ShapeRelationBoundary, SwiftShapeObligations};

        fn relation(row: &crate::semantic::ShapeRelation) -> ShapeRelation {
            ShapeRelation {
                left: row.left,
                right: row.right,
                span: row.span,
                boundary: match row.boundary {
                    crate::semantic::ShapeRelationBoundary::Call => ShapeRelationBoundary::Call,
                    crate::semantic::ShapeRelationBoundary::FunctionEntry => ShapeRelationBoundary::FunctionEntry,
                    crate::semantic::ShapeRelationBoundary::FunctionReturn
                    | crate::semantic::ShapeRelationBoundary::Store => ShapeRelationBoundary::FunctionReturn,
                },
            }
        }
        fn binding(row: &crate::semantic::RuntimeSizeBinding) -> RuntimeSizeBinding {
            RuntimeSizeBinding { parameter: row.parameter, witness: row.witness, span: row.span }
        }

        SwiftShapeObligations {
            calls: obligations
                .calls
                .iter()
                .map(|(id, rows)| (*id, rows.iter().map(relation).collect()))
                .collect(),
            call_size_bindings: obligations
                .call_size_bindings
                .iter()
                .map(|(id, rows)| (*id, rows.iter().map(binding).collect()))
                .collect(),
            functions: obligations
                .functions
                .iter()
                .map(|(id, rows)| (*id, rows.iter().map(relation).collect()))
                .collect(),
            function_size_bindings: obligations
                .function_size_bindings
                .iter()
                .map(|(id, rows)| (*id, rows.iter().map(binding).collect()))
                .collect(),
        }
    }

    let mut r#gen = swift::SwiftCodegen::new(hir, analysis.types(), analysis.interner());
    r#gen.set_discard_bindings(analysis.discard_binding_exprs().iter().copied());
    r#gen.set_display_tokens(display_tokens_for_module(analysis));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
    r#gen.set_word_routes(&analysis.tensor_edge_policies().word_routes);
    r#gen.set_failable_facts(&failable_facts(analysis.function_facts()));
    r#gen.set_shape_obligations(swift_shape_obligations(analysis.shape_obligations()));
    r#gen.set_output_mode(
        match output_mode {
            OutputMode::Application => swift::OutputMode::Application,
            OutputMode::Library => swift::OutputMode::Library,
        },
        module_name,
    );
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    // A lane launch always names `FaberGeneratedWorkerBudget`; give it the
    // runtime-default budget when the host did not pass a fixed worker count.
    let budget = host_worker_count.or_else(|| {
        output
            .needs
            .helpers
            .lane_launch
            .then_some(crate::driver::HostWorkerCount::RuntimeDefault)
    });
    let code = match budget {
        Some(count) => swift::with_host_worker_count(output.code, count),
        None => output.code,
    };
    Ok(crate::Output::Swift(crate::SwiftOutput { code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-swift"))]
fn generate_swift_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _output_mode: OutputMode,
    _module_name: Option<&str>,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirSwift))
}

/// Install Python effect, ordering, and display facts before wrapping the leaf source.
#[cfg(feature = "hir-python")]
fn generate_python_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = python::PythonCodegen::new(hir, analysis.types(), analysis.interner());
    r#gen.set_display_tokens(display_tokens_for_module(analysis));
    r#gen.set_failable_facts(&failable_facts(analysis.function_facts()));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies().ordo_order.comparisons);
    r#gen.set_word_routes(&analysis.tensor_edge_policies().word_routes);
    if let Some(count) = host_worker_count {
        r#gen.set_host_worker_count(count);
    }
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Python(crate::PythonOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-python"))]
fn generate_python_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirPython))
}

/// Supply module display tokens and wrap the COBOL leaf's source carrier.
#[cfg(feature = "hir-cobol")]
fn generate_cobol_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = cobol::CobolCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(analysis.display_tokens().clone());
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Cobol(crate::CobolOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-cobol"))]
fn generate_cobol_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirCobol))
}

/// Supply analyzed function effects and display tokens to the Haskell leaf.
#[cfg(feature = "hir-haskell")]
fn generate_haskell_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = haskell::HaskellCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(display_tokens_for_module(analysis));
    r#gen.set_failable_facts(&failable_facts(analysis.function_facts()));
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Haskell(crate::HaskellOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-haskell"))]
fn generate_haskell_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirHaskell))
}

/// Supply module display tokens and wrap the Free Pascal leaf's source carrier.
#[cfg(feature = "hir-pascal")]
fn generate_pascal_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = pascal::PascalCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(analysis.display_tokens().clone());
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Pascal(crate::PascalOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-pascal"))]
fn generate_pascal_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirPascal))
}

/// Supply module display tokens and wrap the Fortran leaf's source carrier.
#[cfg(feature = "hir-fortran")]
fn generate_fortran_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = fortran::FortranCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(analysis.display_tokens().clone());
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Fortran(crate::FortranOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-fortran"))]
fn generate_fortran_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirFortran))
}

/// Supply module display tokens and wrap the Odin leaf's source carrier.
#[cfg(feature = "hir-odin")]
fn generate_odin_from_analyzed(analysis: &dyn CodegenAnalysis, hir: &HirModule) -> Result<crate::Output, CodegenError> {
    let mut r#gen = odin::OdinCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(analysis.display_tokens().clone());
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    Ok(crate::Output::Odin(crate::OdinOutput { code: output.code }))
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-odin"))]
fn generate_odin_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirOdin))
}

/// Supply module display tokens and wrap the C leaf's translation-unit source.
#[cfg(feature = "hir-c")]
fn generate_c_from_analyzed(
    analysis: &dyn CodegenAnalysis,
    hir: &HirModule,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    let mut r#gen = c::CCodegen::new(hir, analysis.interner());
    r#gen.set_display_tokens(analysis.display_tokens().clone());
    r#gen.set_discard_binding_exprs(analysis.discard_binding_exprs().iter().copied());
    r#gen.set_word_routes(
        analysis
            .tensor_edge_policies()
            .word_routes
            .iter()
            .map(|(site, route)| (*site, *route)),
    );
    if let Some(report) = analysis.callable_discipline() {
        r#gen.set_static_functions(crate::semantic::passes::callable_discipline::settled_static_defs(hir, report));
        r#gen.set_static_closures(crate::semantic::passes::callable_discipline::settled_static_closures(report));
    }
    let output = r#gen.generate(hir, analysis.types(), analysis.interner())?;
    let code = match host_worker_count {
        Some(count) => c::with_host_worker_count(output.code, count),
        None => output.code,
    };
    Ok(crate::Output::C(crate::COutput { code }))
}

/// Emit C product source for an analyzed single-command or subcommand CLI.
///
/// HIR, semantic types, interner, and CLI model must be from the same successfully
/// analyzed/qualified program. The CLI model is converted to the neutral emitter
/// form; unavailable declarations are removed. Command definitions resolve
/// against this module's own items. It returns source only and does not invoke
/// the target runtime.
///
/// # Errors
///
/// Returns `CodegenError` if `hir-c` is disabled, shared type/leaf checks reject
/// the input, or emission rejects a surface beyond the C narrow slice.
#[cfg(feature = "hir-c")]
#[allow(clippy::too_many_arguments)]
pub fn generate_c_cli(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    cli_program: &crate::cli::CliProgram,
    discard_binding_exprs: &[crate::hir::HirId],
    tensor_edge_policies: &radix_hir::TensorEdgePolicyTable,
    callable_discipline: &crate::semantic::passes::callable_discipline::CallableDisciplineReport,
    display_tokens: &radix_codegen_shared::names::DisplayTokens,
) -> Result<crate::COutput, CodegenError> {
    {
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_bits_type(types, Target::HirC)?;
        radix_codegen_shared::reject_pages_type(types, Target::HirC)?;
        radix_codegen_shared::reject_non_native_int_type(types, Target::HirC)?;
        radix_codegen_shared::reject_complex_type(types, Target::HirC)?;
        radix_codegen_shared::reject_param_float_type(types, Target::HirC)?;
        radix_codegen_shared::reject_param_decimal_type(types, Target::HirC)?;
        radix_codegen_shared::reject_ledger_type(types, Target::HirC)?;
        reject_leaf_routes_in_hir(hir, interner, Target::HirC)?;
        let ir = cli_ir::to_cli_ir(cli_program);
        let hir = hir.without_unavailable_declarations(interner);
        let mut r#gen = c::CCodegen::new(&hir, interner);
        r#gen.set_display_tokens(display_tokens.clone());
        r#gen.set_discard_binding_exprs(discard_binding_exprs.iter().copied());
        r#gen.set_word_routes(
            tensor_edge_policies
                .word_routes
                .iter()
                .map(|(site, route)| (*site, *route)),
        );
        r#gen.set_static_functions(crate::semantic::passes::callable_discipline::settled_static_defs(
            &hir,
            callable_discipline,
        ));
        r#gen.set_static_closures(crate::semantic::passes::callable_discipline::settled_static_closures(
            callable_discipline,
        ));
        // Command definitions resolve against this module's own function
        // items; a command the module lacks fails the plan build.
        let command_def = |command: &radix_codegen_shared::cli_ir::CliCommand| {
            hir.items.iter().find_map(|item| {
                let crate::hir::HirItemKind::Function(func) = &item.kind else {
                    return None;
                };
                (func.name == command.function_symbol).then_some(item.def_id)
            })
        };
        let plan = radix_hir_c::build_cli_plan(&ir, &command_def)?;
        r#gen.set_cli_plan(plan);
        let output = r#gen.generate_cli_unit(&hir, types)?;
        Ok(crate::COutput { code: output.code })
    }
}

/// Preserve the dispatch signature in builds without this emitter; always reject.
#[cfg(not(feature = "hir-c"))]
fn generate_c_from_analyzed(
    _analysis: &dyn CodegenAnalysis,
    _hir: &HirModule,
    _host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::Output, CodegenError> {
    Err(unavailable_target_error(Target::HirC))
}

/// Emit carried file-namespace providers in lexicographic module-name order.
/// Each tuple contains the normalized binding name, source, and emitted failable
/// export names. The mutable policy-key set is shared with consumer emission to
/// avoid duplicate implementations. Missing/failed providers or emission errors
/// abort the result; no filesystem resolution or semantic analysis occurs here.
/// This Rust assembly path differs from package linking: names become sibling source
/// modules and IDs are interpreted in each provider's own arenas, not globally remapped.
#[cfg(feature = "hir-rust")]
fn emit_provider_modules(
    analysis: &dyn CodegenAnalysis,
    emitted_tensor_policy_providers: &mut handroll::FxHashSet<String>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<Vec<(String, String, std::collections::BTreeSet<String>)>, CodegenError> {
    use std::collections::BTreeMap;

    let mut modules = BTreeMap::new();
    map_provider_modules(analysis, emitted_tensor_policy_providers, host_worker_count, &mut modules)?;
    Ok(modules
        .into_iter()
        .map(|(name, (code, failable))| (name, code, failable))
        .collect())
}

/// Recursively emit namespace providers using each provider's own analyzed view.
/// Completed modules are keyed by the import binding with hyphens replaced by
/// underscores, not by provider path. Repeated keys are skipped without comparing
/// provider identities, including repeats reached through different import paths.
/// The carried provider graph must be finite and acyclic: insertion follows recursion,
/// so this map is not an in-progress cycle detector. Missing carriage, explicit failure,
/// and provider error diagnostics each return a named `CodegenError`.
#[cfg(feature = "hir-rust")]
fn map_provider_modules(
    analysis: &dyn CodegenAnalysis,
    emitted_tensor_policy_providers: &mut handroll::FxHashSet<String>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
    modules: &mut std::collections::BTreeMap<String, (String, std::collections::BTreeSet<String>)>,
) -> Result<(), CodegenError> {
    use crate::hir::HirItemKind;

    for item in &analysis.hir().items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = analysis.interner().resolve(import.path);
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !analysis.resolver().namespace_has_file_interface(binding) {
                continue;
            }
            let module_name = analysis.interner().resolve(binding).replace('-', "_");
            if modules.contains_key(&module_name) {
                continue;
            }
            let provider = match analysis.provider(import_path) {
                None => {
                    return Err(CodegenError {
                        message: format!(
                            "cannot resolve provider import `{import_path}` for Rust module emission: \
                             no analyzed provider unit is carried for this import"
                        ),
                        args: vec![
                            DiagnosticArg::new("issue", "provider_import_resolution_failed"),
                            DiagnosticArg::new("import_path", import_path),
                        ],
                    });
                }
                Some(crate::codegen::input::CodegenProvider::Failed { message }) => {
                    return Err(CodegenError {
                        message: format!("provider module `{module_name}` {message}"),
                        args: vec![
                            DiagnosticArg::new("issue", "provider_module_analysis_failed"),
                            DiagnosticArg::new("module", module_name.clone()),
                        ],
                    });
                }
                Some(crate::codegen::input::CodegenProvider::Unit(provider)) => provider,
            };
            if provider
                .diagnostics()
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error)
            {
                return Err(CodegenError {
                    message: format!("provider module `{module_name}` has analysis errors"),
                    args: vec![
                        DiagnosticArg::new("issue", "provider_module_analysis_errors"),
                        DiagnosticArg::new("module", module_name.clone()),
                    ],
                });
            }
            // Nested imports become sibling Rust modules, because provider calls use
            // crate-qualified paths. Only completed keys are memoized; termination
            // depends on finite, acyclic carriage rather than a cycle check in this walk.
            map_provider_modules(&*provider, emitted_tensor_policy_providers, host_worker_count, modules)?;
            emit_provider_module_code(
                &*provider,
                &module_name,
                emitted_tensor_policy_providers,
                host_worker_count,
                modules,
            )?;
        }
    }

    Ok(())
}

/// Emit one provider in module mode with imported namespace and shape/policy facts.
/// Only new policy keys are selected for emission; the set may grow even if later
/// emission fails, so callers abort rather than retry this assembly with that state.
/// This path supplies an empty library registry and no explicit effect/display
/// override, leaving those aspects to the leaf's module-generation defaults.
#[cfg(feature = "hir-rust")]
fn emit_provider_module_code(
    provider: &dyn crate::codegen::input::CodegenAnalysis,
    module_name: &str,
    emitted_tensor_policy_providers: &mut handroll::FxHashSet<String>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
    modules: &mut std::collections::BTreeMap<String, (String, std::collections::BTreeSet<String>)>,
) -> Result<(), CodegenError> {
    let namespace_info = rust::build_file_import_namespaces(
        provider.hir(),
        provider.interner(),
        &rust::ResolverImportsBridge(provider.resolver()),
    );
    let callback_identities = imported_tensor_edge_policy_callback_identities(provider.resolver(), provider.interner());
    let mut policy_identity_codegen =
        rust::RustCodegen::new_with_types(provider.hir(), provider.interner(), provider.types());
    policy_identity_codegen.set_imported_namespace_type_paths(namespace_info.type_paths.clone());
    let mut provider_emit_rows = Vec::new();
    for provider_impl in &provider.tensor_edge_policies().provider_impls {
        let Some(key) = policy_identity_codegen.tensor_edge_policy_provider_key(
            provider_impl,
            provider.types(),
            Some(module_name),
        )?
        else {
            continue;
        };
        if emitted_tensor_policy_providers.insert(key) {
            provider_emit_rows.push(*provider_impl);
        }
    }
    let shape_obligations = rust::rust_shape_obligations(provider.shape_obligations());
    // Declaration-only `@ nondum` provider functions have nothing to emit.
    let provider_hir = provider
        .hir()
        .without_unavailable_declarations(provider.interner());
    let returned_borrow_origins = rust::rust_returned_borrow_origins(provider.provenance());
    let module_out = radix_hir_rust::generate_with_library_registry_test_selection_and_imports(
        radix_hir_rust::ModuleGenerationRequest {
            hir: &provider_hir,
            types: provider.types(),
            interner: provider.interner(),
            libraries: &radix_hir::LibraryRegistry::default(),
            test_selection: None,
            host_worker_count,
            function_facts: None,
            returned_borrow_origins: Some(&returned_borrow_origins),
            shape_obligations: Some(&shape_obligations),
            tensor_edge_policies: Some(provider.tensor_edge_policies()),
            tensor_edge_policy_provider_impls_to_emit: Some(&provider_emit_rows),
            tensor_edge_policy_callback_identities: &callback_identities,
            module_mode: true,
            package_borrow_plan: None,
            cli_program: None,
            imported_function_params: None,
            imported_namespace_info: Some(namespace_info),
            gpu_builtins: &[],
            field_name_policy: radix_hir_rust::RustFieldNamePolicy::default(),
            static_route_table: None,
            display_tokens: None,
            console_sinks: rust_console_sinks(provider, provider.hir()),
        },
    )?;
    // The provider's emitted signatures (not its Faber declarations)
    // decide importer call-site unwrapping: `ad`-verb functions emit
    // `Result` even without a declared `⇥` channel.
    let failable_exports = radix_hir_rust::provider_failable_export_names(provider.hir(), provider.interner());
    modules.insert(module_name.to_owned(), (module_out.code, failable_exports));
    Ok(())
}

/// Emit Rust product source for an analyzed CLI program and its matching HIR.
///
/// `hir`, `types`, `interner`, and `cli_program` must come from the same successful
/// analysis/CLI qualification. Display tokens are copied to the emitter. This path
/// converts the CLI model and drops unavailable declarations, but does not assemble
/// carried provider modules or install the full analyzed-dispatch side tables.
/// Returns source only; building the CLI executable is a product-layer operation.
///
/// # Errors
///
/// Returns `CodegenError` if `hir-rust` is disabled, HIR contains recovery nodes,
/// shared bits/ledger/leaf or Rust-specific type checks reject the input, or the
/// Rust CLI emitter cannot render its contract. This entry explicitly checks
/// bits and ledgers plus Rust-specific representation gaps; it does not invoke the
/// combined ranged-value gate used by the Go, TypeScript, and Python CLI adapters.
pub fn generate_rust_cli(
    #[cfg_attr(not(feature = "hir-rust"), allow(unused_variables))] hir: &HirModule,
    #[cfg_attr(not(feature = "hir-rust"), allow(unused_variables))] types: &TypeTable,
    #[cfg_attr(not(feature = "hir-rust"), allow(unused_variables))] interner: &Interner,
    #[cfg_attr(not(feature = "hir-rust"), allow(unused_variables))] cli_program: &crate::cli::CliProgram,
    #[cfg_attr(not(feature = "hir-rust"), allow(unused_variables))]
    display_tokens: &radix_codegen_shared::names::DisplayTokens,
    #[allow(unused_variables)] host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::RustOutput, CodegenError> {
    #[cfg(not(feature = "hir-rust"))]
    {
        return Err(unavailable_target_error(Target::HirRust));
    }
    #[cfg(feature = "hir-rust")]
    {
        let target = Target::HirRust;
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_bits_type(types, target)?;
        radix_codegen_shared::reject_pages_type(types, target)?;
        radix_codegen_shared::reject_non_native_int_type(types, target)?;
        radix_codegen_shared::reject_complex_type(types, target)?;
        radix_codegen_shared::reject_param_float_type(types, target)?;
        radix_codegen_shared::reject_param_decimal_type(types, target)?;
        radix_codegen_shared::reject_ledger_type(types, target)?;
        reject_leaf_routes_in_hir(hir, interner, target)?;
        reject_rust_unsupported_types(types)?;
        let hir = hir.without_unavailable_declarations(interner);
        let hir = &*hir;
        let ir = cli_ir::to_cli_ir(cli_program);
        let mut codegen = rust::RustCodegen::new_with_types(hir, interner, types);
        codegen.set_display_tokens(display_tokens.clone());
        if let Some(count) = host_worker_count {
            codegen.set_host_worker_count(count);
        }
        let output = codegen.generate_cli(hir, types, &ir)?;
        Ok(crate::RustOutput { code: output.code })
    }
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
/// Returns `CodegenError` when `hir-go` is disabled, shared unlowered-type or leaf
/// checks fail, the Go adapter rejects recovery HIR or unbounded integers, or its
/// CLI emitter rejects the program shape.
pub fn generate_go_cli(
    #[cfg_attr(not(feature = "hir-go"), allow(unused_variables))] hir: &HirModule,
    #[cfg_attr(not(feature = "hir-go"), allow(unused_variables))] types: &TypeTable,
    #[cfg_attr(not(feature = "hir-go"), allow(unused_variables))] interner: &Interner,
    #[cfg_attr(not(feature = "hir-go"), allow(unused_variables))] cli_program: &crate::cli::CliProgram,
    #[cfg_attr(not(feature = "hir-go"), allow(unused_variables))]
    display_tokens: radix_codegen_shared::names::DisplayTokens,
    #[allow(unused_variables)] host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::GoOutput, CodegenError> {
    #[cfg(feature = "hir-go")]
    {
        radix_codegen_shared::reject_unlowered_value_types(types, Target::HirGo)?;
        reject_leaf_routes_in_hir(hir, interner, Target::HirGo)?;
        let hir = hir.without_unavailable_declarations(interner);
        let mut output = go::generate_go_cli(&hir, types, interner, cli_program, display_tokens)?;
        let count = host_worker_count
            .or_else(|| go::module_has_lane_launch(&hir).then_some(crate::driver::HostWorkerCount::RuntimeDefault));
        if let Some(count) = count {
            output.code = go::with_host_worker_count(output.code, count);
        }
        Ok(output)
    }
    #[cfg(not(feature = "hir-go"))]
    {
        Err(unavailable_target_error(Target::HirGo))
    }
}

/// Emit TypeScript product source for an analyzed single-command or subcommand CLI.
///
/// HIR, semantic types, interner, and CLI model must be from the same successfully
/// analyzed/qualified program. The CLI model is converted to the neutral emitter
/// form and unavailable declarations are removed. Unlike analyzed dispatch, this
/// entry does not install imported facts. Locale-selected display tokens are set
/// explicitly by the caller. It returns source only and does not invoke the target runtime.
///
/// # Errors
///
/// Returns `CodegenError` if `hir-ts` is disabled, recovery HIR or shared
/// type/leaf checks reject the input, or emission rejects an unsupported construct.
/// CLI support rejects unsupported option/operand types, expression-valued defaults,
/// mounted commands, and exit expressions outside the fixed/binding/field forms.
pub fn generate_ts_cli(
    #[cfg_attr(not(feature = "hir-ts"), allow(unused_variables))] hir: &HirModule,
    #[cfg_attr(not(feature = "hir-ts"), allow(unused_variables))] types: &TypeTable,
    #[cfg_attr(not(feature = "hir-ts"), allow(unused_variables))] interner: &Interner,
    #[cfg_attr(not(feature = "hir-ts"), allow(unused_variables))] cli_program: &crate::cli::CliProgram,
    #[allow(unused_variables)] display_tokens: &radix_codegen_shared::names::DisplayTokens,
    #[allow(unused_variables)] host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::TypeScriptOutput, CodegenError> {
    #[cfg(feature = "hir-ts")]
    {
        radix_codegen_shared::reject_reduction_binder_conversion(hir, Target::HirTypeScript)?;
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_unlowered_value_types(types, Target::HirTypeScript)?;
        reject_leaf_routes_in_hir(hir, interner, Target::HirTypeScript)?;
        let ir = cli_ir::to_cli_ir(cli_program);
        let hir = hir.without_unavailable_declarations(interner);
        let mut generator = ts::TsCodegen::new(&hir, types, interner);
        generator.set_display_tokens(display_tokens.clone());
        if let Some(count) = host_worker_count {
            generator.set_host_worker_count(count);
        }
        let output = generator.generate_cli(&hir, types, interner, &ir)?;
        Ok(crate::TypeScriptOutput { code: output.code })
    }
    #[cfg(not(feature = "hir-ts"))]
    {
        Err(unavailable_target_error(Target::HirTypeScript))
    }
}

/// Emit Python product source for an analyzed single-command or subcommand CLI.
///
/// HIR, semantic types, interner, policy facts, and CLI model must be from the same successfully
/// analyzed/qualified program. The CLI model is converted to the neutral emitter
/// form and unavailable declarations are removed. Unlike analyzed dispatch, this
/// entry does not install imported facts. Locale-selected display tokens are set
/// explicitly by the caller. It returns source only and does not invoke the target runtime.
///
/// # Errors
///
/// Returns `CodegenError` if `hir-python` is disabled, recovery HIR or shared
/// type/leaf checks reject the input, or emission rejects an unsupported construct.
/// CLI support rejects unsupported option/operand types, expression-valued defaults,
/// mounted commands, and exit expressions outside the fixed/binding/field forms.
pub fn generate_python_cli(
    #[cfg_attr(not(feature = "hir-python"), allow(unused_variables))] hir: &HirModule,
    #[cfg_attr(not(feature = "hir-python"), allow(unused_variables))] types: &TypeTable,
    #[cfg_attr(not(feature = "hir-python"), allow(unused_variables))] interner: &Interner,
    #[allow(unused_variables)] cli_program: &crate::cli::CliProgram,
    #[cfg_attr(not(feature = "hir-python"), allow(unused_variables))]
    tensor_edge_policies: &radix_hir::TensorEdgePolicyTable,
    #[allow(unused_variables)] host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> Result<crate::PythonOutput, CodegenError> {
    #[cfg(feature = "hir-python")]
    {
        radix_codegen_shared::reject_reduction_binder_conversion(hir, Target::HirPython)?;
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_unlowered_value_types(types, Target::HirPython)?;
        reject_leaf_routes_in_hir(hir, interner, Target::HirPython)?;
        let ir = cli_ir::to_cli_ir(cli_program);
        let hir = hir.without_unavailable_declarations(interner);
        let mut generator = python::PythonCodegen::new(&hir, types, interner);
        generator.set_word_routes(&tensor_edge_policies.word_routes);
        if let Some(count) = host_worker_count {
            generator.set_host_worker_count(count);
        }
        let output = generator.generate_cli(&hir, types, interner, &ir)?;
        Ok(crate::PythonOutput { code: output.code })
    }
    #[cfg(not(feature = "hir-python"))]
    {
        Err(unavailable_target_error(Target::HirPython))
    }
}

/// Emit Swift product source for an analyzed single-command or subcommand CLI.
///
/// HIR, semantic types, interner, policy facts, and CLI model must be from the same successfully
/// analyzed/qualified program. The CLI model is converted to the neutral emitter
/// form; unavailable declarations are removed. It returns source only and does not
/// invoke the target runtime.
///
/// # Errors
///
/// Returns `CodegenError` if `hir-swift` is disabled, shared type/leaf checks
/// reject the input, or emission rejects a surface beyond the Swift narrow slice.
pub fn generate_swift_cli(
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))] hir: &HirModule,
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))] types: &TypeTable,
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))] interner: &Interner,
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))] cli_program: &crate::cli::CliProgram,
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))]
    tensor_edge_policies: &radix_hir::TensorEdgePolicyTable,
    #[cfg_attr(not(feature = "hir-swift"), allow(unused_variables))]
    display_tokens: &radix_codegen_shared::names::DisplayTokens,
) -> Result<crate::SwiftOutput, CodegenError> {
    #[cfg(feature = "hir-swift")]
    {
        radix_codegen_shared::reject_reduction_binder_conversion(hir, Target::HirSwift)?;
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_unlowered_value_types(types, Target::HirSwift)?;
        reject_leaf_routes_in_hir(hir, interner, Target::HirSwift)?;
        let ir = cli_ir::to_cli_ir(cli_program);
        let hir = hir.without_unavailable_declarations(interner);
        let mut generator = swift::SwiftCodegen::new(&hir, types, interner);
        generator.set_display_tokens(display_tokens.clone());
        generator.set_word_routes(&tensor_edge_policies.word_routes);
        let output = generator.generate_cli(&hir, types, interner, &ir)?;
        Ok(crate::SwiftOutput { code: output.code })
    }
    #[cfg(not(feature = "hir-swift"))]
    {
        Err(unavailable_target_error(Target::HirSwift))
    }
}

/// Reject unsupported native leaf routes across an analyzed module and its providers.
///
/// Collects local `ad` routes, imported handler routes from the resolver, and routes
/// in recursively carried provider analyses. All symbols must use their own unit's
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
    let mut routes = Vec::new();
    collect_analysis_ad_routes(analysis, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf(&routes, target)
}

/// Traverse carried analyses without reopening imports; failed carriage is handled
/// by emission rather than converted into a leaf-policy result here. Keep this walk
/// independent of source assembly: a policy rejection must not require rendering a
/// provider or interpreting its symbols with the consumer's interner. Shared provider
/// subgraphs contribute routes only once.
fn collect_analysis_ad_routes(analysis: &dyn CodegenAnalysis, routes: &mut Vec<String>) {
    fn collect(
        analysis: &dyn CodegenAnalysis,
        routes: &mut Vec<String>,
        visited: &mut std::collections::HashSet<*const HirModule>,
    ) {
        if !visited.insert(std::ptr::from_ref(analysis.hir())) {
            return;
        }
        collect_module_ad_routes(analysis.hir(), analysis.interner(), analysis.resolver(), routes);
        for key in analysis.provider_keys() {
            if let Some(CodegenProvider::Unit(unit)) = analysis.provider(&key) {
                collect(&*unit, routes, visited);
            }
        }
    }

    collect(analysis, routes, &mut std::collections::HashSet::new());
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

/// CLI entry points have explicit parts, so this narrower guard sees local HIR only.
fn reject_leaf_routes_in_hir(hir: &HirModule, interner: &Interner, target: Target) -> Result<(), CodegenError> {
    let mut routes = Vec::new();
    radix_codegen_shared::collect_ad_routes(hir, interner, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf(&routes, target)
}

/// Reject Rust storage/representation gaps across the entire supplied type arena.
/// This is deliberately not a reachability check: an unsupported interned type
/// suffices even when a particular function does not use it.
#[cfg(feature = "hir-rust")]
fn reject_rust_unsupported_types(types: &TypeTable) -> Result<(), CodegenError> {
    // The binding-probe and CLI entries reach here without `generate_output`.
    radix_codegen_shared::reject_unbounded_integer(types, Target::HirRust)?;
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        // Bare f16/bf16 values use exact f32 carriers; half-width policy cells
        // still need a native-width representation for their store boundary.
        if let Type::PolicyFloat(_, width) = types.get(ty)
            && matches!(width, NumericWidth::F16 | NumericWidth::BF16)
        {
            let issue = match width {
                NumericWidth::F16 => "rust_target_fractus_f16_unsupported",
                _ => "rust_target_fractus_bf16_unsupported",
            };
            return Err(not_yet(
                format!(
                    "Rust target does not support {} until a half-float runtime representation exists",
                    width.faber_marker()
                ),
                issue,
            ));
        }
    }
    Ok(())
}

/// Splice provider modules after the generated entry's inner-attribute preamble.
/// Accepts the emitter's LF-separated text with single-line `#![...]` attributes,
/// leading line comments, and blank lines; this is not a general Rust parser.
/// Prepending modules would move inner attributes after items, which Rust rejects.
/// The final offset is clamped because the last scanned line may lack a newline.
fn insert_modules_after_leading_crate_attributes(entry: &str, modules: &str) -> String {
    let mut insert_at = 0usize;
    let mut scanned = 0usize;
    for line in entry.lines() {
        let trimmed = line.trim();
        scanned += line.len() + 1;
        if trimmed.is_empty() || trimmed.starts_with("//") {
            insert_at = scanned;
            continue;
        }
        if trimmed.starts_with("#![") {
            insert_at = scanned;
            continue;
        }
        break;
    }
    let insert_at = insert_at.min(entry.len());
    let mut assembled = String::with_capacity(entry.len() + modules.len());
    assembled.push_str(&entry[..insert_at]);
    assembled.push_str(modules);
    assembled.push_str(&entry[insert_at..]);
    assembled
}
