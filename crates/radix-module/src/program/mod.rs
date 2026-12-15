//! Module-level entry points for path compilation and import discovery.
//!
//! The module driver and source emitters need import preparation without a
//! dependency back to the package graph. This layer therefore owns the shared
//! path helpers and syntax-level name/visibility inventories; `radix-program`
//! owns package graph analysis, linking, and artifact assembly.
//!
//! Preparation couples a session with its `ModuleImportContract`, including
//! namespace tiers, portable interfaces, and inferred binding names. Keep those
//! inputs together when calling driver analysis. Preparation also returns
//! package identities and carried provider analyses; those are not proof that
//! the consumer passed analysis, and provider entries can record failures. The
//! prepared session retains the originating session's memo scope.
//!
//! Path helpers may read sources, manifests, and locale packs and report
//! load/compile failures; the pure AST queries in `default_import` and
//! `export_surface` do not perform I/O. The
//! module driver owns authoritative consumer diagnostics and analyzed snapshots;
//! successful discovery alone is not permission to emit a partially parsed unit.

/// Path/source compilation, import-contract preparation, and package-mode policy.
pub mod compile;
/// Provider-region naming for inferred, unaliased imports.
pub mod default_import;
/// Syntax-level declaration/export inventories with effective visibility tiers.
pub mod export_surface;
/// Portable interface extraction from fully analyzed provider units.
pub mod interface_snapshot;
/// Shared preparation and compilation APIs; contracts are owned by `compile`.
pub use compile::{
    LibraryBindingsResolver, PreparedProgramModule, analyze_prepared_program_name,
    analyze_prepared_program_name_forced_source, analyze_prepared_program_path,
    analyze_prepared_program_path_forced_source, compile_cli_input, compile_cli_input_with_host_workers,
    compile_cli_input_with_library_bindings, compile_cli_input_with_locale_pack,
    compile_cli_input_with_locale_pack_explicit, compile_cli_path, compile_cli_path_with_host_workers,
    compile_cli_path_with_locale_pack, compile_cli_source, compile_cli_source_with_locale_pack,
    compile_prepared_program_path, explicit_locale_pack, package_identity_facts_for_path, prepare_program_module,
    prepare_program_module_for_name, provider_unit_for_peeled_target, provider_unit_for_target, resolve_package_mode,
    should_treat_as_package,
};

/// In-memory inferred-name queries and rewriting from `default_import`.
pub use default_import::{apply_default_import_names, import_takes_default_name, program_region_name};
/// Declaration and importable-name maps from `export_surface`.
pub use export_surface::{program_declaration_surface, program_export_surface};

/// Library-home settings and package-root discovery owned by `crate::import_resolve`.
pub use crate::import_resolve::{
    configured_library_home_is_managed, configured_library_home_setting, find_package_root,
    find_package_root_with_session, library_home, norma_fallback_library_home_setting, set_configured_library_home,
    set_managed_library_home, set_norma_fallback_library_home,
};
