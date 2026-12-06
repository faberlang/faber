//! Product-side loading, graph adaptation, and execution of analyzed-HIR package artifacts.
//!
//! `load_package_fhir` reads an envelope and delegates decoding, integrity checks, and coherent
//! per-module arena reconstruction to `radix::module::hir::package::load_package`. The format
//! belongs to `radix-hir-fhir`; package writing belongs to `radix::program::fhir`. Loading does
//! not lex, parse, resolve, or typecheck the original module sources. Device metadata collection
//! does recompute effect summaries from the loaded HIR; loading is not a new source analysis.
//!
//! Adaptation consumes those loaded modules and their explicit local-link table to construct
//! an `AnalyzedProgram`. `artifact_dir` anchors synthetic paths, not a source discovery walk or
//! a filesystem containment check. Unit-local IDs and their arenas stay together; linking and
//! remapping belong to `radix-program`. The adapter checks declared library names but neither
//! locates nor verifies library contents, dependency versions, or package authenticity.
//!
//! Read/decode, frontmatter, dependency, and route-table failures return diagnostics, not partial
//! packages. Graph reconstruction needs no source files, but duplicate-route diagnostics may
//! try best-effort reads at synthetic module paths for context. Execution delegates to package
//! MIR preparation and the runner with Faber's seams and the supplied host; host effects and
//! runtime failures are possible, and external library preparation remains downstream policy.
#![allow(dead_code)] // Binary build/run and lib tests exercise different surfaces.

use radix::module::diagnostics::Diagnostic;
#[cfg(feature = "interpreter")]
use radix::module::driver::Config;
use radix::module::hir::package::{LoadedHirModule, LoadedHirPackage, load_package};
use radix::module::lexer::Span;
use radix::module::semantic::passes::visibility_annotation::VisibilityTier;
use radix::module::syntax::Visibility;
use radix::program::LibraryImportBinding;
use radix::program::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleGraph, ModuleId};
use radix::program::discovery::PackageSpec;
use radix::program::library::LibraryResolver;
use radix::program::library::ResolvedLibraryModule;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

/// Read a `.fhirpkg` envelope and reconstruct its analyzed modules without source access.
///
/// The compiler loader accepts the current `MessagePack` package format, rejects legacy postcard
/// envelopes, validates package/unit versions, module/link tables, source hashes, and unit
/// integrity, then rebuilds each module's matching HIR, type, symbol, and analysis state. Source
/// hashes are compared between carried records, not recomputed from source files; they do not
/// authenticate an artifact. Device metadata is recollected from HIR with empty canonical-MIR
/// bodies, not loaded from a sidecar. This wrapper reads only `path` and does not adapt the graph.
/// Entry-frontmatter text and declared dependency availability are not checked by this loader.
///
/// # Errors
/// Returns a file-associated package diagnostic on read failure. Decode, integrity, and unit
/// reconstruction failures carry issue `fhir_package_invalid` and the loader's error text.
pub(crate) fn load_package_fhir(path: &Path) -> Result<LoadedHirPackage, Vec<Diagnostic>> {
    let bytes = fs::read(path).map_err(|error| {
        vec![fhir_diag(
            path,
            format!("could not read FHIR package: {error}"),
        )]
    })?;
    load_package(&bytes).map_err(|error| {
        vec![fhir_issue_diag(
            path,
            "fhir_package_invalid",
            error.to_string(),
        )]
    })
}

// ---------------------------------------------------------------------------
// Loaded-package adapter
// ---------------------------------------------------------------------------

/// Consume a validated loaded package and rebuild the package-analysis graph in memory.
///
/// Callers should use the compiler loader and must supply unique module paths, distinct module
/// identities, and valid local links. This adapter does not enforce those preconditions: missing
/// local-link targets are skipped. `artifact_dir` is joined with carried paths for node identity,
/// entry, diagnostics, and placeholder library paths; it need not exist and is not canonicalized.
/// Callers supply trusted package-relative path spellings: joining does not reject absolute paths
/// or parent traversal. Module-local semantic IDs are not merged or reallocated here.
///
/// Local namespace exports come from each target's carried export-name list, all marked
/// `Public`; original per-name visibility tiers are not reconstructed. Library imports receive
/// private visibility and default spans. File interfaces, templates, and accumulated diagnostics
/// start empty, and the resolver has no configured library home, lock, or declared dependencies.
/// Envelope identity and recollected package device metadata are not copied into the graph;
/// per-module analysis facts remain attached to each node. Dependency rows are used only for
/// name membership. The route table includes local handlers only. No library is read, installed,
/// or proved available by this operation.
///
/// The marked entry is the sole root when present; otherwise all nodes become roots in map
/// order and `entry` is `None`. That fallback supports manually constructed input; the compiler
/// loader requires exactly one entry. Downstream qualification, linking, and emission still apply.
/// Duplicate-route diagnostic rendering may attempt source reads at the synthetic paths;
/// missing files do not prevent it from returning the route error.
///
/// # Errors
/// Returns `fhir_frontmatter_invalid` for invalid carried entry-frontmatter TOML,
/// `fhir_dependency_unresolved` for an import with no declared library name, or diagnostics
/// from local route-table construction. No partial `AnalyzedProgram` is returned.
pub(crate) fn loaded_package_to_analyzed(
    loaded: LoadedHirPackage,
    artifact_dir: &Path,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let package_root = artifact_dir.to_path_buf();
    let spec = PackageSpec {
        package_root: package_root.clone(),
        source_root: package_root.clone(),
        entry: package_root.join(&loaded.entry_path),
        templates: BTreeMap::new(),
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    };

    let entry_frontmatter = loaded
        .entry_frontmatter
        .as_deref()
        .map(|text| {
            toml::from_str::<toml::Table>(text)
                .map(radix::module::driver::FileFrontmatter::from_table)
                .map_err(|error| {
                    vec![
                        crate::package_diagnostic_error(format!(
                            "invalid FHIR package entry frontmatter: {error}"
                        ))
                        .with_arg("issue", "fhir_frontmatter_invalid"),
                    ]
                })
        })
        .transpose()?;

    let units_by_module_path = loaded
        .modules
        .iter()
        .enumerate()
        .map(|(index, module)| (module.relative_path.clone(), index))
        .collect::<BTreeMap<_, _>>();

    validate_declared_dependencies(&loaded, &package_root)?;

    // Precompute namespace_exports per module while every module is still
    // borrowable (the loop below consumes `loaded.modules` by value).
    let namespace_exports_all = loaded
        .modules
        .iter()
        .map(|module| namespace_exports_for_loaded(module, &loaded.modules, &units_by_module_path))
        .collect::<Vec<_>>();

    // Establish all target identities before consuming modules so forward links need no lookup
    // through source files. Each unit retains its own semantic arenas until package linking.
    let path_to_id = loaded
        .modules
        .iter()
        .map(|module| {
            (
                package_root.join(&module.relative_path),
                ModuleId::for_spec(&spec, module.module_segments.clone()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut imports = ModuleGraph::default();
    let mut nodes = BTreeMap::new();
    let mut entry = None;
    for (index, module) in loaded.modules.into_iter().enumerate() {
        let path = package_root.join(&module.relative_path);
        let module_id = ModuleId::for_spec(&spec, module.module_segments.clone());
        let expanded_library_imports = module
            .library_imports
            .iter()
            .map(|import| LibraryImportBinding {
                binding: import.binding.clone(),
                selective: false,
                visibility: Visibility::Private,
                import_span: Span::default(),
                module: ResolvedLibraryModule::new(
                    import.package.clone(),
                    import.module.clone(),
                    package_root.join("libs").join(&import.package),
                ),
            })
            .collect::<Vec<_>>();
        for link in &module.local_links {
            let target_path = package_root.join(&link.target);
            if let Some(to) = path_to_id.get(&target_path) {
                imports.insert_local(module_id.clone(), link.binding.clone(), to.clone());
            }
        }
        for import in &expanded_library_imports {
            imports.insert_library(module_id.clone(), import.clone());
        }
        if module.is_entry {
            entry = Some(module_id.clone());
        }
        nodes.insert(
            module_id,
            AnalyzedProgramNode {
                path,
                module_segments: module.module_segments,
                is_entry: module.is_entry,
                analysis: module.unit,
                file_interface: radix::module::file_interface::FileInterface::new(),
                export_names: module.export_names,
                namespace_exports: namespace_exports_all[index].clone(),
                portable_hir_import_digests: None,
                expanded_library_imports,
                locale_pack: None,
            },
        );
    }
    let roots = entry
        .clone()
        .map_or_else(|| nodes.keys().cloned().collect(), |id| vec![id]);

    // Route ownership comes only from the loaded local analyses. Library handlers cannot be
    // merged here because the adapter has not acquired or analyzed external library contents.
    let routes = radix::program::route_table::local_route_table(
        nodes
            .values()
            .map(|node| (node.path.as_path(), &node.analysis)),
        None,
    )?;
    Ok(AnalyzedProgram {
        spec,
        entry,
        roots,
        nodes,
        imports,
        entry_frontmatter,
        diagnostics: Vec::new(),
        library_resolver: LibraryResolver::with_optional_home(None),
        routes,
        device_mode: Default::default(),
        keep_authored_constants: false,
        locale_pack: None,
        carried_links: None,
    })
}

/// Require every library import's package name to occur in the envelope's dependency table.
///
/// This is a name-membership check, not version/coordinate matching, closure verification, or
/// library resolution. The first missing name returns `fhir_dependency_unresolved` with the
/// importing module's synthetic path and a `package` argument, before downstream codegen.
fn validate_declared_dependencies(
    loaded: &LoadedHirPackage,
    package_root: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let declared_packages = loaded
        .dependencies
        .iter()
        .map(|dependency| dependency.name.as_str())
        .collect::<BTreeSet<_>>();
    for module in &loaded.modules {
        for import in &module.library_imports {
            if !declared_packages.contains(import.package.as_str()) {
                return Err(vec![fhir_issue_diag(
                    &package_root.join(&module.relative_path),
                    "fhir_dependency_unresolved",
                    format!(
                        "FHIR package import `{}` references library `{}` with no declared dependency record",
                        import.binding, import.package
                    ),
                )
                .with_arg("package", import.package.clone())]);
            }
        }
    }
    Ok(())
}

/// Build the explicit local-import lookup used by loaded-package assembly and MIR linking.
///
/// Both outer unit paths and inner target paths are joined to the same `artifact_dir` used for
/// adaptation; neither is canonicalized or checked on disk. Every module gets an entry, even
/// if its inner binding map is empty. The validated loader is expected to have rejected duplicate
/// paths/bindings and missing targets; this projection itself performs no validation. Repeated
/// keys in manually constructed input overwrite earlier entries. Build this lookup before
/// `loaded_package_to_analyzed` consumes the modules, using exactly the same path anchor.
pub(crate) fn loaded_links_by_unit_path(
    loaded: &LoadedHirPackage,
    artifact_dir: &Path,
) -> BTreeMap<PathBuf, BTreeMap<String, PathBuf>> {
    let mut by_unit = BTreeMap::new();
    for module in &loaded.modules {
        let mut links = BTreeMap::new();
        for link in &module.local_links {
            links.insert(link.binding.clone(), artifact_dir.join(&link.target));
        }
        by_unit.insert(artifact_dir.join(&module.relative_path), links);
    }
    by_unit
}

/// Rebuild local namespace-export maps from target export-name lists, not source resolution.
///
/// `by_path` must index the accompanying `modules` slice; an out-of-range index would panic.
/// Missing targets are omitted, and a target with no exported names yields an empty inner map.
/// All carried names receive `Public` because the envelope does not carry visibility tiers.
fn namespace_exports_for_loaded(
    module: &LoadedHirModule,
    modules: &[LoadedHirModule],
    by_path: &BTreeMap<String, usize>,
) -> BTreeMap<String, BTreeMap<String, VisibilityTier>> {
    let mut exports = BTreeMap::new();
    for link in &module.local_links {
        if let Some(&index) = by_path.get(&link.target) {
            // The FHIR-loaded package carries export names without tiers;
            // every name is marked publica (artifact round-trips do not
            // re-run import resolution).
            exports.insert(
                link.binding.clone(),
                modules[index]
                    .export_names
                    .iter()
                    .map(|name| (name.clone(), VisibilityTier::Public))
                    .collect(),
            );
        }
    }
    exports
}

#[cfg(feature = "interpreter")]
/// Adapt and execute a loaded analyzed-HIR package through the package MIR runner route.
///
/// `loaded` must satisfy the adapter's validated-loader preconditions. Use the same
/// `artifact_dir` for graph and link identities; no original local source tree is required.
/// The compiler prepares/qualifies the package, links and lowers to validated MIR, constructs
/// an in-memory FMIR package image, and runs it with device kernels refused. This wrapper does
/// not write an image or invoke a generated-language toolchain. `config` governs downstream
/// preparation; loaded HIR is not reparsed with its reader locale. The host supplies arguments
/// before entry execution and receives program effects. Preparation may resolve external
/// libraries under downstream policy; device selection/admission is not performed on this route.
///
/// # Errors
/// Propagates adaptation, host-argument, package preparation/link/lowering, image construction,
/// and execution diagnostics. Effects already performed by `host` are not rolled back on error.
pub(crate) fn run_loaded_package_fhir<H: radix::module::mir::Host + ?Sized>(
    config: &Config,
    loaded: LoadedHirPackage,
    artifact_dir: &Path,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    // Preserve the explicit link lookup before adaptation consumes the envelope's modules.
    let links = loaded_links_by_unit_path(&loaded, artifact_dir);
    let package = loaded_package_to_analyzed(loaded, artifact_dir)?;
    radix::program::mir::run_package_mir_from_loaded(
        config,
        package,
        &links,
        &super::mir::faber_mir_seams(),
        host,
    )
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Attach the artifact or synthetic module path to a product package error.
fn fhir_diag(path: &Path, message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_file(path.display().to_string())
}

/// Add a machine-readable issue without replacing the loader's explanatory message.
fn fhir_issue_diag(path: &Path, issue: &'static str, message: impl Into<String>) -> Diagnostic {
    fhir_diag(path, message).with_arg("issue", issue)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(feature = "interpreter", test))]
#[path = "fhir_test.rs"]
mod tests;
