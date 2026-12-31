//! Library-only façade for module compilation, package assembly, and compiler services.
//!
//! This crate re-exports [`radix_module`] and [`radix_program`]; it implements no compiler
//! phases and introduces no wrapper types. Start at [`module`] for one source unit,
//! [`program`] for discovery and package graphs, [`cli`] for annotation-derived command
//! metadata, or [`services`] for typed tooling requests. The `faber` product owns command
//! grammar, diagnostic presentation, and build/run orchestration.
//!
//! Module compilation takes source, session policy, and explicit import contracts, returning
//! analyzed facts or output with diagnostics. Keep HIR, type arenas, interners, and semantic
//! side tables from the same analysis together. Raw HIR is not proof of successful analysis.
//! Failed compilation returns diagnostics without output; warnings can accompany output, so
//! use [`CompileResult::success`] rather than testing whether diagnostics are empty.
//!
//! This file has no initialization, printing, or process exit. Re-exported operations retain
//! their owners' effects: path discovery reads files, artifact builders can write files, and
//! configured verification can launch tools. Cargo features govern which names are exposed;
//! neither an exposed module nor a [`Target`] variant proves a supported executable route.
//! Consult [`services::target_capabilities_for_surface`] for command-specific support.

/// Single-source driver, phase models, and emission APIs from [`radix_module`].
///
/// Use [`analyze_source`](crate::module::analyze_source) to obtain an analyzed module without
/// emitting output, or `driver::compile` to analyze and emit with explicit import contracts.
/// Empty contracts stay empty: the driver does not discover imports from a diagnostic name.
/// An analyzed module keeps its HIR, arenas, resolver, presentation, and semantic facts together
/// for HIR emission or validated MIR lowering; do not mix tables from separate analyses.
///
/// [`Compiler::compile_str`](crate::Compiler::compile_str) uses the empty-contract path.
/// [`Compiler::compile`](crate::Compiler::compile) reads a file and uses the discovery helpers
/// in [`crate::program`]. Both return diagnostics instead of output on compilation errors.
pub mod module {
    /// Metal Shading Language source and optional GPU reflection carrier from [`radix_module`].
    #[cfg(feature = "mir-metal")]
    pub use radix_module::MetalTextOutput;
    /// Device-feature lowering and AIR APIs owned by `radix_module::air`.
    /// Their presence does not establish support for a particular device execution route.
    #[cfg(feature = "device")]
    pub use radix_module::air;
    /// Analysis entry point, coherent analyzed carrier, and explicit request/import inputs
    /// owned by [`radix_module::driver`]. Analysis errors return diagnostics, not a usable unit.
    pub use radix_module::driver::{
        AnalyzeRequest, AnalyzedModule, ModuleCompileRequest, ModuleImportContract, TargetBindings,
        analyze_source,
    };
    /// MIR models, validation, lowering, and feature-selected consumers in `radix_module::mir`.
    /// Execution-shaped MIR follows analyzed HIR, not the raw HIR inspection route.
    #[cfg(feature = "mir-core")]
    pub use radix_module::mir;
    /// Compiler entry/result types and output carriers from [`radix_module`], configuration
    /// and warning policy from [`radix_module::driver`], and diagnostic catalog lookup from
    /// [`radix_module::diagnostics`]. An absent output denotes failure; warnings alone need
    /// not fail compilation unless warning policy promotes them to errors.
    pub use radix_module::{
        CapLevel, CompileResult, Compiler, Config, DeviceMode, Diagnostic, DiagnosticLevel,
        DiagnosticPolicy, DiagnosticRule, DiagnosticSelector, Edition, FaberOutput, GoOutput,
        Output, ProviderDiagnosticSummary, PythonOutput, RustOutput, Session, SwiftOutput, Target,
        TypeScriptOutput, apply_diagnostic_policy, cap_provider_diagnostics,
        future_incompat_dependency_note, is_known_diagnostic_code, is_known_diagnostic_selector,
    };
    /// Cranelift object/JIT selection, JIT image ownership, and runtime symbol bindings from
    /// [`radix_module`]. A JIT output must remain alive while its compiled program runs.
    #[cfg(feature = "mir-clif")]
    pub use radix_module::{
        ClifEngine, ClifHostOps, ClifJitOutput, ClifRuntimeTable, install_clif_host_ops,
        install_clif_runtime, installed_clif_host_ops, installed_clif_runtime,
    };
    /// Phase and contract namespaces owned or re-exported by [`radix_module`].
    ///
    /// `lexer`, `parser`, and `syntax` cover source input; `semantic` owns analysis; `hir` and
    /// `codegen` expose source-structured models and emission. The remaining namespaces carry
    /// ABI, verification, import-interface, intrinsic, locale, kernel, provenance, runtime,
    /// diagnostic, and CLI-descriptor contracts. Follow each namespace to its owning API;
    /// importing these models does not run their phases or validate caller-constructed data.
    /// Module driver, analysis, and (when `hir-faber` is enabled) checked Faber re-emission.
    pub mod driver {
        #[cfg(feature = "hir-faber")]
        pub use radix_format as faber_format;
        #[cfg(feature = "hir-faber")]
        pub use radix_format::{
            FaberReemitResult, emit_from_analyzed, reemit_faber, reemit_faber_test_section,
        };
        pub use radix_module::driver::*;
    }
    pub use radix_module::{
        abi, builtins, cli_descriptor, codegen, diagnostics, file_interface, hir, intrinsics,
        kernel, lexer, live_tuus_cursor, locale, parser, runtime_contract, semantic, syntax,
    };
}

/// Annotation-derived CLI IR for compiled Faber programs, from [`radix_module::cli`].
///
/// Analysis reads parsed syntax and its matching interner to normalize `@ cli` / `@ imperium`
/// declarations into command, option, operand, and exit metadata. It can retain partial IR
/// alongside semantic errors, so a present program is not proof of successful validation.
/// This is neither the `faber` command grammar nor a runtime argv parser: backend glue consumes
/// the normalized metadata after the driver's checks.
pub mod cli {
    /// CLI analysis functions and normalized data model owned by [`radix_module::cli`].
    pub use radix_module::cli::*;
}

/// Path-aware module preparation and whole-package APIs over the single-module compiler.
///
/// Discovery helpers in [`radix_module::program`] assemble import contracts before driver
/// analysis. [`radix_program`] owns package discovery, source loading, import graphs, analysis,
/// and artifact assembly; it does not introduce another parser or typechecker. Parsed package
/// files are input, not analyzed units. Cross-module composition must link/remap local IDs and
/// carry their matching type/symbol arenas and semantic side tables.
///
/// Path and locale discovery can read files; artifact builders can write them, and the library
/// home setter changes process-wide state. Each builder specifies its diagnostics and write
/// behavior. Feature-gated modules expose possible routes, not blanket package support: use
/// `artifact_plan` and the relevant product seams to establish the requested route.
pub mod program {
    /// Browser-product compute asset generation.
    pub use radix_browser_compute::browser_compute;
    /// Browser application Wasm import validation and glue generation.
    pub use radix_browser_compute::wasm_glue;
    /// Module discovery/preparation, path-aware analysis/compilation, and library/locale lookup
    /// owned by [`radix_module::program`]. Supply source matching the path's import context.
    ///
    /// Preparation returns a session and import inputs, not proof of semantic success. The
    /// name-based preparation and analysis helpers discover only when the name is an existing
    /// file; other names keep empty contracts. Preparation/analysis errors carry diagnostics;
    /// compilation returns a compile result with no output on failure. The analysis helpers
    /// retain provider units but currently leave prepared package-import identities unattached
    /// to the returned analyzed module. Setting the configured library home to `None` clears
    /// the process-wide override. `explicit_locale_pack` returns `Ok(None)` for an absent or
    /// blank selection and a diagnostic for a failed nonempty one.
    pub use radix_module::program::{
        PreparedProgramModule, analyze_prepared_program_name, analyze_prepared_program_path,
        compile_prepared_program_path, configured_library_home_is_managed,
        configured_library_home_setting, explicit_locale_pack, find_package_root, library_home,
        norma_fallback_library_home_setting, package_identity_facts_for_path,
        prepare_program_module, prepare_program_module_for_name, set_configured_library_home,
        set_managed_library_home, set_norma_fallback_library_home,
    };
    /// The same compiler entry point and result type as [`crate::module`], owned by
    /// [`radix_module`]; re-exporting them here does not change their path/string behavior.
    pub use radix_module::{CompileResult, Compiler};
    /// Package MIR linking, arena remapping, validation, image, and runner APIs in
    /// `radix_program_mir`. Individual consumers remain gated by their own features and
    /// capabilities; exposing this namespace alone is not permission to execute an image.
    #[cfg(any(feature = "mir-fmir", feature = "mir-clif", feature = "device"))]
    pub use radix_program_mir as mir;
    /// Package compilation dispatch, output carriers, and CLIF package emission.
    pub mod emit {
        pub use radix_program::emit::*;
        #[cfg(feature = "mir-clif")]
        pub use radix_program_mir::emit::{
            TimedClifCompile, compile_file_clif, compile_package_clif,
            compile_package_clif_with_arguments,
            compile_package_clif_with_arguments_and_host_mir_cache,
            compile_package_clif_with_timing,
        };
    }
    /// Package analysis, incremental frontend-skip, and comptime-read capture APIs.
    pub mod analyze {
        pub use radix_program::analyze::*;
        pub use radix_program_cache::analyze_frontend_skip::*;
    }
    /// Package inputs and graph/metadata/dispatch namespaces owned by [`radix_program`].
    /// `PackageFile` keeps parsed source with its interner, reader context, and bindings;
    /// `LibraryImportBinding` identifies a resolved source import, not an emitted artifact.
    /// `PYTHON_ENTRY_FILE` reserves the Python entry filename even without Python emission.
    /// Follow `analyze` for coherent analyzed packages, `artifact_plan` for route admission,
    /// `emit` for product callbacks, and the other namespaces for discovery and graph policy.
    pub use radix_program::{
        LibraryImportBinding, PYTHON_ENTRY_FILE, PackageFile, artifact_plan, discovery,
        file_interface, frontmatter, import_graph, library, lockfile, manifest, member_path,
        modules, paths, qualify, route_table, source_files, test_list, test_plan, test_sections,
        test_source_filter,
    };
    /// Analyzed-HIR package writing and device-fragment metadata/sidecar assembly in
    /// `radix_program::fhir` and `radix_program::nucleum`; serialized data is not an execution
    /// proof.
    #[cfg(feature = "hir-fhir")]
    pub use radix_program::{fhir, nucleum};
    /// Package-integrated IR cache invalidation, lazy reload, and dual/standalone HIR export.
    pub use radix_program_cache::ir_cache;
}

/// Typed tooling services returning values, diagnostic collections, or inspection text.
///
/// [`radix_module::services`] owns command request models, checks, inspections,
/// output extraction, and target metadata; [`radix_module::program`] supplies CLI input policy.
/// Callers choose how to present results and whether to exit. Inspection success proves only
/// the requested phase: HIR inspection lowers after collect/resolve but does not fully typecheck.
/// Likewise, permissive checking is not admission to backend emission.
///
/// These are not uniformly pure operations. Path-aware services can discover imports and read
/// locale packs, and CLI input helpers can read stdin. Failures are returned rather than printed or
/// converted to process exit; inspect each result's success flag and diagnostics/error payload.
pub mod services {
    /// CLI input/path/source compilation and package-mode detection from [`radix_module::program`].
    ///
    /// Empty input or `-` selects stdin; path input reads a single source file and discovers its
    /// import contracts. In-memory source keeps the module's empty import contract. Package-mode
    /// compilation is refused with diagnostics directing the caller to the product workflow.
    /// The optional library-bindings resolver is caller-supplied policy, not a compiler-owned
    /// package-store lookup. All compile helpers return output/diagnostics, without process exit.
    pub use radix_module::program::{
        LibraryBindingsResolver, compile_cli_input, compile_cli_input_with_host_workers,
        compile_cli_input_with_library_bindings, compile_cli_input_with_locale_pack,
        compile_cli_input_with_locale_pack_explicit, compile_cli_path,
        compile_cli_path_with_host_workers, compile_cli_path_with_locale_pack, compile_cli_source,
        compile_cli_source_with_locale_pack, resolve_package_mode, should_treat_as_package,
    };
    /// Validated prepared AIR documents, including the unavailable fallback.
    pub use radix_services::air_validation;
    /// Requests, result carriers, and service functions owned by [`radix_services`].
    ///
    /// Check/verify results carry diagnostics; inspections can return phase-local payloads and
    /// separate error strings. Migration helpers return edited source rather than writing it.
    /// Locale-note normalization and declaration queries do not choose a new reader locale.
    /// `build_output_path` derives a path without creating it. `output_code` consumes an output:
    /// text outputs yield source, EVM yields hex deployment bytes, and Cranelift object/JIT
    /// outputs yield an empty string, not a binary serialization or an error.
    ///
    /// Target discovery includes unavailable targets. Capability rows account for compiled-in
    /// features and the selected command surface; the unsuffixed query uses the developer-command
    /// surface. Do not infer build, run, or package support from discovery order or file
    /// extensions.
    pub use radix_services::{
        BuildCommand, CheckCommand, CheckDiagnosticsResult, CheckedDocumentInspection,
        CheckedTestSectionInspection, DiagnosticMode, EmitCommand, MigrateOptions, MigrateResult,
        MigrationEntry, MigrationPassFn, MigrationSectionContext, MigrationSelection,
        MigrationTier, REGISTERED_MIGRATIONS, SourceInspection, TargetCapabilities,
        TargetCommandSurface, build_output_path, check_diagnostics_for_source,
        check_diagnostics_for_source_with_config, check_diagnostics_for_source_with_locale_pack,
        check_diagnostics_for_source_without_discovery, cli_ir_inspection_for_source,
        cli_ir_inspection_for_source_with_config, discoverable_targets,
        full_parse_inspection_for_source_with_config, hir_inspection_for_source,
        hir_inspection_for_source_with_config, hir_inspection_json,
        inspect_diagnostics_for_source_with_config,
        inspect_diagnostics_for_source_without_discovery, lex_inspection_for_source,
        lex_inspection_for_source_with_config, lookup_migration, migrate_source,
        migrations_for_edition, normalize_locale002_notes, output_code,
        parse_inspection_for_source, parse_inspection_for_source_with_config,
        registered_migrations, single_unit_fhir_retired, source_declares_locale, splice_text_edits,
        target_capabilities, target_capabilities_for_surface, target_extension, target_leaves,
        target_leaves_label, target_name,
    };
    /// Schema-1 LIR document emission and stamped `--cache` refresh, available with `lir`.
    #[cfg(feature = "lir")]
    pub use radix_services::{
        PORTABLE_LIR_LAYOUT_VERSION, PortableLirError, PortableLirOutput, PortableLirProfile,
        PortableLirProgramOutput, emit_portable_lir_document,
        emit_portable_lir_document_with_diagnostics, emit_portable_lir_document_with_format,
        emit_portable_lir_program_with_diagnostics, emit_wasm32_lir_program_with_diagnostics,
        lower_validated_mir_to_lir_document, lower_validated_mir_to_lir_document_with_format,
        lower_validated_mir_to_lir_document_with_options,
        lower_validated_mir_to_lir_program_with_options, lower_wasm32_lir_program_with_options,
        portable_lir_freshness_stamp, portable_lir_freshness_stamp_for_profile,
        refresh_portable_lir_cache, take_lir_section_cache_hits,
    };
    /// Analyzed-source AIR inspection plus schema-1 document emission / `--cache`
    /// refresh, available with `device`. Never executes the program.
    #[cfg(feature = "device")]
    pub use radix_services::{
        PortableAirOutput, StandaloneAirEmission, air_output_for_source,
        air_output_for_source_with_config, emit_portable_air_document,
        emit_portable_air_document_with_evidence, emit_standalone_air_document,
        emit_standalone_air_library_document, portable_air_freshness_stamp,
        refresh_portable_air_cache,
    };
    /// Portable S-expression HIR document emission, cache refresh, verification,
    /// and debug payload services from [`radix_services`], available
    /// with `hir-fhir`.
    #[cfg(feature = "hir-fhir")]
    pub use radix_services::{
        PortableHirOutput, PortableHirVerifyFailure, PreparedPortableHirArtifact,
        PreparedPortableHirBfabDocument, PreparedPortableHirPackageDocument,
        PreparedPortableHirPackageWithWireDigests, adapt_decoded_hir_host_floats,
        adapt_portable_hir_document_host_floats, debug_portable_hir_payload,
        emit_executable_canonical_hir_document, emit_executable_format2_hir_document,
        emit_executable_hir_document, emit_portable_hir_document,
        emit_portable_hir_document_with_host_float_widen, encode_canonical_hir_package_document,
        encode_portable_hir_package_document, encode_portable_hir_package_document_compact,
        encode_portable_hir_package_document_with_omitted_providers,
        encode_portable_hir_package_document_with_omitted_providers_compact,
        prepare_canonical_hir_package_bfab, prepare_canonical_hir_package_document,
        prepare_executable_hir_artifact, prepare_portable_hir_package_artifact,
        prepare_portable_hir_package_artifact_with_content_hash,
        prepare_portable_hir_package_artifact_with_omitted_providers,
        prepare_portable_hir_package_bfab, prepare_portable_hir_package_document,
        prepare_portable_hir_package_document_compact,
        prepare_portable_hir_package_document_with_omitted_providers,
        prepare_portable_hir_package_document_with_omitted_providers_compact,
        prepare_portable_hir_package_document_with_wire_digests, refresh_portable_hir_cache,
        try_emit_executable_canonical_hir_document, try_emit_executable_format2_hir_document,
        try_emit_executable_hir_document, try_prepare_executable_hir_artifact,
        verify_portable_hir_cache,
    };
    /// Analyzed-source MIR inspection and output reflection serialization from
    /// [`radix_services`], available with `mir-core`. MIR inspection returns text or
    /// error strings after analysis/lowering; reflection returns `Ok(None)` when the output
    /// has no reflection data and an error if serialization fails. Neither executes the program.
    #[cfg(feature = "mir-core")]
    pub use radix_services::{
        mir_output_for_source, mir_output_for_source_with_arena, mir_output_for_source_with_config,
        output_reflection_json,
    };
}

/// Compiler-owned ABI tables, fingerprints, and renderers from [`radix_module::abi`].
pub use radix_module::abi;
/// Analyzed-HIR dispatch, emitter contracts, and feature-selected leaves from
/// [`radix_module::codegen`]; this is the same namespace as [`module::codegen`].
pub use radix_module::codegen;
/// Diagnostic transport, phase conversion, catalog lookup, and rendering from
/// [`radix_module::diagnostics`]. Rendering policy remains a caller choice.
pub use radix_module::diagnostics;
/// Source-structured nodes, presentation, lowering, traversal, and feature-selected artifacts
/// from [`radix_module::hir`]. A HIR value alone does not certify successful typechecking.
pub use radix_module::hir;
/// Tokenization and symbol/interner APIs re-exported by [`radix_module::lexer`].
/// Symbols must be interpreted with the interner that allocated them.
pub use radix_module::lexer;
/// Reader/message locale packs and their loading APIs from [`radix_module::locale`].
pub use radix_module::locale;
/// Root conveniences for the compiler, result/output, session policy, target identity, and
/// diagnostic type/catalog lookup owned by [`radix_module`]. These are the same items exposed
/// through [`module`], not a second compilation path or distinct set of type identities.
pub use radix_module::{
    CompileResult, Compiler, Config, Diagnostic, Edition, Output, Session, Target,
    is_known_diagnostic_code,
};

#[cfg(feature = "kir")]
/// Typed device-kernel IR, target facts, builders and validation.
pub use radix_kir as kir;

#[cfg(all(test, any(feature = "mir-clif", feature = "mir-fmir")))]
mod package_mir_facade_test;

#[cfg(test)]
mod browser_compute_facade_test;
