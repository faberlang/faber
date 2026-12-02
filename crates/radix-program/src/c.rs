//! Package-wide coordination of independent HIR-to-C translation units.
//!
//! `build_package_c` discovers and analyzes sources through `analyze`; the graph
//! entry point instead borrows an existing `AnalyzedProgram`. Each node's HIR,
//! interner, type arena, resolver signatures, and display tokens must describe the
//! same analysis. This module resolves local namespace calls into importer-local
//! signature facts and exporter symbol names; `radix_module::codegen::c` owns C
//! syntax and subset rejection. No HIR or type IDs are merged between units.
//!
//! The selected node emits `main`; other nodes use the leaf's module-only mode.
//! Only functions found through namespace-call candidates are marked for external
//! linkage. Separate translation units keep private names and helpers local, while
//! cross-unit calls use agreed C symbols and external prototypes. If any unit
//! allocates, every unit is re-emitted with the same hidden arena parameter ABI.
//!
//! Existing analysis errors, conflicting exported symbols, filename aliases,
//! and leaf rejections stop before output writes. Successful emission creates the
//! caller's output directory, overwrites the planned `.c` files, then removes
//! unmatched `.c` entries directly in that directory. The directory must be
//! dedicated to this package. Missing-entry and filesystem failures can occur
//! after writes; there is no rollback or synchronization with concurrent builds.
//! Diagnostics are returned, not printed. The product's C build orchestration
//! owns runtime-header delivery, C compilation, linking, and execution.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_module::codegen::c::{
    CCodegen, CImportedFunction, CImportedParam, namespace_function_uses, sanitize_export_name,
};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;

use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId, analyze_package};
use crate::artifact_plan::plan_or_reject;

/// Destination policy for source emission, not C compiler or linker options.
///
/// Paths are used as supplied; relative destinations are relative to process CWD.
#[derive(Debug, Clone)]
pub struct CPackageOptions {
    /// Dedicated directory for this package's generated translation units.
    /// Created if absent. Existing planned files are overwritten and unmatched
    /// immediate entries ending in `.c` are removed, regardless of their origin.
    /// The caller must prevent unrelated files and concurrent writes here.
    pub output_dir: PathBuf,
    /// Optional target-neutral worker policy applied by the C emitter to the entry program.
    pub host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
}

impl CPackageOptions {
    /// Retain `output_dir` without normalization, validation, or filesystem access.
    ///
    /// Directory creation and destructive cleanup occur only during a build.
    #[must_use]
    pub fn new(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            host_worker_count: None,
        }
    }

    /// Apply a target-neutral worker policy to the emitted entry program.
    #[must_use]
    pub fn with_host_worker_count(mut self, count: radix_codegen_shared::HostWorkerCount) -> Self {
        self.host_worker_count = Some(count);
        self
    }
}

/// One generated C source file paired with its originating analyzed module.
///
/// Records paths only: it neither retains the source text nor owns file cleanup.
#[derive(Debug, Clone)]
pub struct CPackageUnit {
    /// Source path copied from the analyzed node, not the generated C path.
    pub unit_path: PathBuf,
    /// Ordered logical module segments copied from analysis; empty means the
    /// source-root module, independently of whether this is the entry node.
    pub module_segments: Vec<String>,
    /// Whether this node was selected to emit `main` rather than a library unit.
    /// This follows the node's `is_entry` flag, not a fresh scan of its HIR.
    pub is_entry: bool,
    /// Written `.c` path under the requested output directory; not canonicalized.
    pub path: PathBuf,
}

/// Written translation-unit set for the product to compile and link together.
///
/// Success proves source emission and the cleanup pass returned without a
/// reported error, not that a host compiler accepts the files. Cleanup skips
/// unreadable directory entries. Runtime includes must be supplied by the consumer.
/// Dropping or cloning this record does not remove or copy files.
#[derive(Debug, Clone)]
pub struct CPackageBuild {
    /// Output directory exactly as supplied in the build options.
    pub output_dir: PathBuf,
    /// One translation unit per graph node in `ModuleId` order, not dependency
    /// or analysis execution order. Successful builds have at least an entry.
    pub units: Vec<CPackageUnit>,
    /// The selected entry's written translation unit (`main.c`), also in `units`.
    pub entry_path: PathBuf,
    /// Non-error package diagnostics, in their original order, for the product
    /// to report. Empty means none were retained. The path-based builder applies
    /// warning policy; the graph-based builder preserves the caller's policy.
    pub diagnostics: Vec<Diagnostic>,
}

/// Analyze `input`, apply warning policy, and write the package's C source set.
///
/// Supply a discoverable package path and a `config` selecting `Target::HirC`
/// with the intended reader and warning policy. This wrapper does not override
/// the configured analysis target. `seams` supplies product-owned manifest,
/// locale, and library resolution policy. Analysis reads sources and metadata;
/// output writes and cleanup follow `build_package_c_from_graph`.
///
/// # Errors
///
/// Returns discovery/loading/analysis diagnostics, including errors promoted by
/// warning policy, or the planning/emission/filesystem failures documented by
/// `build_package_c_from_graph`. No partial build record is returned; output
/// files may already have changed on a write-stage failure.
pub fn build_package_c(
    config: &Config,
    input: &Path,
    options: &CPackageOptions,
    seams: &crate::analyze::AnalysisSeams,
) -> Result<CPackageBuild, Vec<Diagnostic>> {
    let mut package = analyze_package(config, input, seams)?;
    // Analysis alone has not applied compile-boundary warning policy. Promote
    // denied warnings before planning so they cannot produce output files;
    // surviving diagnostics travel with the build for the product to report.
    let effective_policy =
        crate::manifest::resolve_package_diagnostic_policy(&config.diagnostic_policy, input)
            .map_err(|diag| vec![*diag])?;
    radix_module::apply_diagnostic_policy(&mut package.diagnostics, &effective_policy);
    build_package_c_from_graph(&package, options)
}

/// Emit and write C units from a coherent, C-qualified analyzed package graph.
///
/// The caller must preserve each node's HIR, interner, types, resolver, and
/// display facts together and apply any desired warning policy beforehand.
/// Error-bearing package diagnostics are rejected unchanged. This route calls
/// the C leaf directly, not the module driver's shared qualification gates.
/// All graph nodes are emitted in identity order, irrespective of `roots` or
/// import reachability. Exactly one node must have `is_entry`; `package.entry`
/// is not consulted. Filename collision checks reject multiple flagged entries.
///
/// Namespace signatures are read from each importer's resolver, where their
/// types have already been remapped into that importer's arena. Local providers
/// must be present with the module segments recorded by their file interfaces.
/// Reached unsupported imported signatures are rejected by the leaf; this does
/// not provide general library-package linking.
///
/// All emission passes finish in memory before directory creation. The builder
/// then writes planned files and removes unmatched immediate `.c` entries from
/// `options.output_dir`. Use a dedicated directory and serialize access. I/O is
/// not transactional: failure may leave a partially replaced or cleaned set.
/// Cleanup skips individual directory-entry read errors, but reports failure to
/// open the directory or remove a stale entry. The graph is borrowed without
/// mutation; diagnostics are never rendered here.
///
/// # Errors
///
/// Returns package errors, planner refusal, missing local export homes,
/// cross-unit export-symbol or filename collisions, and leaf codegen errors.
/// Also returns directory creation, file write, missing-entry, and stale-file
/// cleanup diagnostics. A missing entry is diagnosed after unit writes, not in
/// the in-memory planning pass. No partial `CPackageBuild` is returned.
///
/// # Panics
///
/// Incoherent symbol or type IDs can panic in resolver, interner, or leaf arena
/// lookups. A caller-constructed graph must uphold the analyzed-state contract.
pub fn build_package_c_from_graph(
    package: &AnalyzedProgram,
    options: &CPackageOptions,
) -> Result<CPackageBuild, Vec<Diagnostic>> {
    if package
        .diagnostics
        .iter()
        .any(radix_module::Diagnostic::is_error)
    {
        return Err(package.diagnostics.clone());
    }
    plan_or_reject(package, radix_module::codegen::Target::HirC)
        .map_err(|diagnostic| vec![diagnostic])?;
    let plans = unit_plans(package)?;
    reject_unit_file_collisions(package, &plans)?;

    // Package-wide arena decision: translation units must agree on the arena
    // parameter, so every unit emits once and re-emits when any allocates.
    let mut emitted = BTreeMap::new();
    let mut allocates = false;
    for (id, plan) in &plans {
        let (code, unit_allocates) =
            emit_unit(&package.nodes[id], plan, false, options.host_worker_count)?;
        allocates |= unit_allocates;
        emitted.insert(id.clone(), code);
    }
    if allocates {
        for (id, plan) in &plans {
            let (code, _) = emit_unit(&package.nodes[id], plan, true, options.host_worker_count)?;
            emitted.insert(id.clone(), code);
        }
    }

    write_unit_set(package, options, &plans, &emitted)
}

/// What one unit's emission needs: its C file name, the exports other units
/// call, and the namespace facts its call sites resolved to.
struct UnitPlan {
    /// Basename only; collision validation runs before any emission or writes.
    file: String,
    /// Node selection copied from analysis, not inferred from call reachability.
    is_entry: bool,
    /// Exported function spellings other units import (external linkage).
    exports: FxHashSet<String>,
    /// Namespace function facts keyed by importer-local binding and member
    /// symbol. Signature type IDs also belong to this importer, not the exporter.
    facts: FxHashMap<(radix_module::hir::DefId, radix_module::lexer::Symbol), CImportedFunction>,
    /// Import bindings whose member reads refuse by name.
    module_bindings: FxHashSet<radix_module::hir::DefId>,
}

/// Identity-ordered plans; keys are taken directly from the enclosing graph.
type Plans = BTreeMap<ModuleId, UnitPlan>;

/// The interned namespace symbol a shadowed binding spells, when the binding
/// is a HIR-local (a parameter or local) whose name is an import alias:
/// the recovery the typechecker performs with `binding_names`, done here
/// from the HIR's own name catalog so the C lane resolves the call the way
/// semantic already did.
fn namespace_symbol_by_spelling(
    unit: &AnalyzedProgramNode,
    binding: radix_module::hir::DefId,
) -> Option<radix_module::lexer::Symbol> {
    let catalog =
        radix_codegen_shared::names::NameCatalog::new(&unit.analysis.hir, &unit.analysis.interner);
    let spelling = catalog.resolve_def(binding).ok()?;
    unit.analysis.interner.lookup(spelling)
}

/// Resolve every unit's namespace call uses through that unit's resolver:
/// each fact names the exporting unit's C symbol, and each exporter learns
/// which of its functions define with external linkage.
///
/// Candidate uses are bare-path method calls, not all member reads or exports.
/// The resolver supplies canonical signatures already in the importer's type
/// arena. Ordinary value receivers are left to leaf method dispatch. Missing
/// local providers and conflicting C symbols return one diagnostic immediately;
/// unsupported call signatures are recorded for the leaf to reject at a use.
fn unit_plans(package: &AnalyzedProgram) -> Result<Plans, Vec<Diagnostic>> {
    // Export names per exporting unit, accumulated while the importers are
    // read; joined onto the exporter's own plan afterwards.
    let mut exporter_exports: BTreeMap<ModuleId, FxHashSet<String>> = BTreeMap::new();
    // C symbol → exporting unit key, so a collision refuses before any file
    // is written.
    let mut symbol_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut plans: Plans = BTreeMap::new();
    for (id, unit) in &package.nodes {
        let mut plan = UnitPlan {
            file: unit_file_name(unit),
            is_entry: unit.is_entry,
            exports: FxHashSet::default(),
            facts: FxHashMap::default(),
            module_bindings: FxHashSet::default(),
        };
        for (binding, member) in namespace_function_uses(&unit.analysis.hir) {
            // The binding is the import itself when the resolver knows it;
            // a parameter or local that shadows the import alias is a
            // HIR-local binding, recovered by its source spelling exactly as
            // the typechecker recovers it (`path_namespace_name`), so the
            // call keeps the namespace resolution semantic gave it.
            let resolved = unit.analysis.resolver.get_symbol(binding);
            if let Some(symbol) = resolved
                && symbol.kind != radix_module::semantic::SymbolKind::Module
            {
                continue;
            }
            let Some(namespace) = resolved
                .map(|symbol| symbol.name)
                .or_else(|| namespace_symbol_by_spelling(unit, binding))
            else {
                continue;
            };
            let Some(signature) = unit
                .analysis
                .resolver
                .namespace_file_function_canonical(namespace, member)
            else {
                // A member that is not a function export (constant, class, …)
                // refuses where it is read, not here. A shadowed binding is
                // a value first: a member its namesake interface does not
                // export is the value's own method call, which emission
                // types from the receiver instead of a namespace signature.
                if resolved.is_some() {
                    plan.module_bindings.insert(binding);
                }
                continue;
            };
            // Only local providers have a linkable home in this unit set. A
            // non-local identity gets a fallback member refusal, not a guessed
            // signature; the leaf can also reject its import declaration first.
            let identity = unit
                .analysis
                .resolver
                .namespace_file_identity(namespace)
                .filter(|identity| identity.provider == "package");
            let Some(identity) = identity else {
                plan.module_bindings.insert(binding);
                continue;
            };
            let Some(exporter_id) = package
                .nodes
                .keys()
                .find(|candidate| package.nodes[*candidate].module_segments == identity.module_path)
                .cloned()
            else {
                return Err(vec![
                    crate::package_diagnostic_error(format!(
                        "the interface for `{}` names no unit of this package",
                        identity.module_path.join("/")
                    ))
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_c_export_home_missing"),
                ]);
            };
            let export_name = unit.analysis.interner.resolve(member).to_owned();
            let c_name = sanitize_export_name(&export_name);
            let exporter_key = module_key_of(&package.nodes[&exporter_id]);
            if let Some(owner) = symbol_owners.get(&c_name)
                && owner != &exporter_key
            {
                return Err(vec![crate::package_diagnostic_error(format!(
                    "the exported function `{export_name}` spells the C symbol `{c_name}` in two units ({owner} and {exporter_key})"
                ))
                .with_file(package.nodes[&exporter_id].path.display().to_string())
                .with_arg("issue", "package_c_export_collision")
                .with_arg("symbol", c_name)]);
            }
            symbol_owners.insert(c_name.clone(), exporter_key);
            let unsupported_reason = if signature.is_async {
                Some("imported async function")
            } else if signature.is_generator {
                Some("imported generator function")
            } else if !signature.type_params.is_empty() {
                Some("imported generic function")
            } else {
                None
            };
            plan.facts.insert(
                (binding, member),
                CImportedFunction {
                    c_name,
                    params: signature
                        .params
                        .iter()
                        .map(|param| CImportedParam {
                            ty: param.ty,
                            mode: param.mode,
                            optional: param.optional,
                        })
                        .collect(),
                    ret: Some(signature.ret),
                    err: signature.err,
                    is_static: signature.is_static,
                    unsupported_reason,
                },
            );
            exporter_exports
                .entry(exporter_id)
                .or_default()
                .insert(export_name);
        }
        plans.insert(id.clone(), plan);
    }
    for (id, exports) in exporter_exports {
        if let Some(plan) = plans.get_mut(&id) {
            plan.exports = exports;
        }
    }
    Ok(plans)
}

/// Emit one unit with matching importer-local facts and the package arena choice.
///
/// Returns provisional source and allocation discovery; `arena = false` output
/// must be discarded if any unit allocates. All leaf passes use fresh contexts.
/// Leaf failures become a single located codegen diagnostic without partial text.
fn emit_unit(
    unit: &AnalyzedProgramNode,
    plan: &UnitPlan,
    arena: bool,
    host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> Result<(String, bool), Vec<Diagnostic>> {
    let mut emitter = CCodegen::new(&unit.analysis.hir, &unit.analysis.interner);
    emitter.set_display_tokens(unit.analysis.display_tokens.clone());
    emitter.set_discard_binding_exprs(
        unit.analysis
            .presentation
            .bindings
            .discards
            .iter()
            .map(|binding| binding.expr_id),
    );
    emitter.set_static_functions(
        radix_module::semantic::passes::callable_discipline::settled_static_defs(
            &unit.analysis.hir,
            &unit.analysis.callable_discipline,
        ),
    );
    emitter.set_static_closures(
        radix_module::semantic::passes::callable_discipline::settled_static_closures(
            &unit.analysis.callable_discipline,
        ),
    );
    // Every unit of the set is package emission, entry or not, so the
    // export-surface annotations are ignorable across the whole package —
    // including an entry unit that installs no facts of its own.
    emitter.set_package_emission();
    if !plan.is_entry {
        emitter.set_module_only(true);
    }
    if !plan.exports.is_empty() {
        emitter.set_exported_functions(plan.exports.clone());
    }
    if !plan.facts.is_empty() {
        emitter.set_imported_functions(plan.facts.clone());
    }
    if !plan.module_bindings.is_empty() {
        emitter.set_module_bindings(plan.module_bindings.clone());
    }
    let output = emitter
        .generate_package_unit(&unit.analysis.hir, &unit.analysis.types, arena)
        .map_err(|error| vec![codegen_diagnostic(error, &unit.path)])?;
    let code = match host_worker_count {
        Some(count) => radix_module::codegen::c::with_host_worker_count(output.code, count),
        None => output.code,
    };
    Ok((code, output.allocates))
}

/// Write the fully emitted set, then prune unowned `.c` entries in its directory.
///
/// `plans` and `emitted` come from the same graph; every emitted ID has a node
/// and plan. Entry existence is checked only after writes. The first I/O error
/// stops processing with no rollback; successful diagnostics retain only the
/// graph's non-errors. No host compiler or linker runs here.
fn write_unit_set(
    package: &AnalyzedProgram,
    options: &CPackageOptions,
    plans: &Plans,
    emitted: &BTreeMap<ModuleId, String>,
) -> Result<CPackageBuild, Vec<Diagnostic>> {
    std::fs::create_dir_all(&options.output_dir).map_err(|error| {
        vec![crate::package_diagnostic_error(format!(
            "cannot create package C output dir {}: {error}",
            options.output_dir.display()
        ))]
    })?;
    let mut units = Vec::with_capacity(emitted.len());
    let mut entry_path = None;
    for (id, code) in emitted {
        let Some(plan) = plans.get(id) else {
            continue;
        };
        let unit = &package.nodes[id];
        let path = options.output_dir.join(&plan.file);
        std::fs::write(&path, code).map_err(|error| {
            vec![crate::package_diagnostic_error(format!(
                "cannot write package C unit {}: {error}",
                path.display()
            ))]
        })?;
        if plan.is_entry {
            entry_path = Some(path.clone());
        }
        units.push(CPackageUnit {
            unit_path: unit.path.clone(),
            module_segments: unit.module_segments.clone(),
            is_entry: plan.is_entry,
            path,
        });
    }
    let entry_path = entry_path.ok_or_else(|| {
        vec![
            crate::package_diagnostic_error("package C build requires exactly one entry unit")
                .with_file(package.spec.entry.display().to_string())
                .with_arg("issue", "package_c_entry_missing"),
        ]
    })?;
    remove_stale_units(&options.output_dir, &units)?;
    Ok(CPackageBuild {
        output_dir: options.output_dir.clone(),
        units,
        entry_path,
        diagnostics: package
            .diagnostics
            .iter()
            .filter(|diagnostic| !diagnostic.is_error())
            .cloned()
            .collect(),
    })
}

/// Two units whose module keys spell one C file name refuse by name: the
/// second write would silently replace the first unit's translation unit
/// (`src/a_b.fab` and `src/a/b.fab` both key `a_b`), and the link would
/// consume a unit set the package does not describe.
fn reject_unit_file_collisions(
    package: &AnalyzedProgram,
    plans: &Plans,
) -> Result<(), Vec<Diagnostic>> {
    let mut owners: BTreeMap<String, &Path> = BTreeMap::new();
    for (id, plan) in plans {
        let unit_path = &package.nodes[id].path;
        // Generated file names are ASCII, but host filesystems differ on case
        // sensitivity. Refuse names that would alias on a case-insensitive host.
        let collision_key = plan.file.to_ascii_lowercase();
        if let Some(first) = owners.get(&collision_key) {
            return Err(vec![
                crate::package_diagnostic_error(format!(
                    "the units {} and {} both write the C unit {}",
                    first.display(),
                    unit_path.display(),
                    plan.file
                ))
                .with_file(unit_path.display().to_string())
                .with_arg("issue", "package_c_unit_file_collision")
                .with_arg("unit_file", plan.file.clone())
                .with_arg("other_unit", first.display().to_string()),
            ]);
        }
        owners.insert(collision_key, unit_path);
    }
    Ok(())
}

/// Remove unmatched immediate entries ending in `.c` to retire renamed units.
///
/// Ownership is inferred only from the current basenames, not recorded history:
/// unrelated `.c` entries are also removed. Other suffixes and nested contents
/// are not scanned. Directory-entry read errors are skipped; directory-open and
/// removal errors stop cleanup. Callers must reserve the whole output directory.
fn remove_stale_units(output_dir: &Path, units: &[CPackageUnit]) -> Result<(), Vec<Diagnostic>> {
    let owned: FxHashSet<&str> = units
        .iter()
        .filter_map(|unit| unit.path.file_name()?.to_str())
        .collect();
    let stale = std::fs::read_dir(output_dir)
        .map_err(|error| {
            vec![crate::package_diagnostic_error(format!(
                "cannot read package C output dir {}: {error}",
                output_dir.display()
            ))]
        })?
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.ends_with(".c") && !owned.contains(name.as_ref())
        })
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    for path in stale {
        std::fs::remove_file(&path).map_err(|error| {
            vec![crate::package_diagnostic_error(format!(
                "cannot remove stale package C unit {}: {error}",
                path.display()
            ))]
        })?;
    }
    Ok(())
}

/// The C file name of one unit: `main.c` for the entry, `<module>.c` for a
/// sibling (`util.c` from `src/util.fab`), `lib.c` for a non-entry root module.
fn unit_file_name(unit: &AnalyzedProgramNode) -> String {
    if unit.is_entry {
        "main.c".to_owned()
    } else {
        format!("{}.c", module_key_of(unit))
    }
}

/// Flatten logical segments with `_` and apply the shared ASCII module sanitizer.
/// Empty segments use `lib`. Lossy flattening requires the separate file collision
/// check; this key is not the package's structured `ModuleId`.
fn module_key_of(unit: &AnalyzedProgramNode) -> String {
    if unit.module_segments.is_empty() {
        "lib".to_owned()
    } else {
        radix_codegen_shared::ident::sanitize_rust_module_ident(&unit.module_segments.join("_"))
    }
}

/// Preserve leaf messages and named arguments in a file-located `CODEGEN001`.
/// This adapter adds codegen phase and path, but no source span or line context;
/// it does not render the message or invent a package-level issue.
fn codegen_diagnostic(error: CodegenError, path: &Path) -> Diagnostic {
    let mut diagnostic = Diagnostic::codegen_error(&error.message)
        .with_file(path.display().to_string())
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen);
    for arg in error.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value);
    }
    diagnostic
}
