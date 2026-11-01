//! Reusable package-to-C builder.
//!
//! Package C emission is compiler-owned like the Wasm builder: the builder
//! writes one C translation unit per package module under `target/faber/c`
//! and returns the unit set. Compiling the units and linking the binary is
//! the product's job (`faber build`), never this builder's.
//!
//! MODEL: every unit is emitted independently with the C leaf's package
//! facts. The entry unit carries `main`; the others are library units (no
//! entry). A namespace function import becomes a call to the exporting
//! unit's symbol, declared with an `extern` prototype; an exported function
//! defines with external linkage. Translation units stay independent — no
//! text concatenation — so text literals, private names and per-unit helpers
//! never collide, and two units may share a private function name.
//!
//! FAIL-CLOSED: a construct the C target cannot express across units refuses
//! by name at the use site (the leaf's `c_target_unsupported`), a member
//! that is not a plain function refuses where it is read, and two units
//! exporting the same C symbol refuse before anything is written.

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

/// Options for a package-to-C build.
#[derive(Debug, Clone)]
pub struct CPackageOptions {
    /// Directory that receives one `.c` translation unit per package unit.
    pub output_dir: PathBuf,
}

impl CPackageOptions {
    /// Options writing the unit set under `output_dir`.
    #[must_use]
    pub fn new(output_dir: PathBuf) -> Self {
        Self { output_dir }
    }
}

/// One written translation unit.
#[derive(Debug, Clone)]
pub struct CPackageUnit {
    /// The analyzed unit this translation unit was emitted from.
    pub unit_path: PathBuf,
    pub module_segments: Vec<String>,
    /// The package's entry unit: the only unit whose program has a `main`.
    pub is_entry: bool,
    /// The written `.c` file.
    pub path: PathBuf,
}

/// The package-to-C artifact: the unit set the product compiles and links.
#[derive(Debug, Clone)]
pub struct CPackageBuild {
    pub output_dir: PathBuf,
    /// One translation unit per package unit, in package analysis order.
    pub units: Vec<CPackageUnit>,
    /// The entry unit's translation unit (`main.c`).
    pub entry_path: PathBuf,
    /// Non-error diagnostics of the package analysis (warnings, notes) under
    /// the caller's warn policy: the product prints them on a successful
    /// build instead of dropping them.
    pub diagnostics: Vec<Diagnostic>,
}

/// Analyze the package at `input`, then build its C unit set.
/// # Errors
/// Returns the analysis, planning, or emission diagnostics.
pub fn build_package_c(
    config: &Config,
    input: &Path,
    options: &CPackageOptions,
    seams: &crate::analyze::AnalysisSeams,
) -> Result<CPackageBuild, Vec<Diagnostic>> {
    let mut package = analyze_package(config, input, seams)?;
    // The C lane answers the same warn policy every package lane answers at
    // its compile boundary (`finalize_package_compile_result`): a warning
    // the policy denies is an error before any unit is planned, and the
    // surviving warnings travel with the build for the product to print.
    radix_module::apply_warn_policy(&mut package.diagnostics, &config.warn_policy);
    build_package_c_from_graph(&package, options)
}

/// Build the package-to-C artifact from an already-analyzed package graph.
/// # Errors
/// Returns the planning or emission diagnostics.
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
        let (code, unit_allocates) = emit_unit(&package.nodes[id], plan, false)?;
        allocates |= unit_allocates;
        emitted.insert(id.clone(), (code, unit_allocates));
    }
    if allocates {
        for (id, plan) in &plans {
            let (code, _) = emit_unit(&package.nodes[id], plan, true)?;
            emitted.insert(id.clone(), (code, true));
        }
    }

    write_unit_set(package, options, &plans, &emitted)
}

/// What one unit's emission needs: its C file name, the exports other units
/// call, and the namespace facts its call sites resolved to.
struct UnitPlan {
    file: String,
    is_entry: bool,
    /// Exported function spellings other units import (external linkage).
    exports: FxHashSet<String>,
    /// Namespace function facts keyed by the importer-local binding and
    /// member symbol.
    facts: FxHashMap<(radix_module::hir::DefId, radix_module::lexer::Symbol), CImportedFunction>,
    /// Import bindings whose member reads refuse by name.
    module_bindings: FxHashSet<radix_module::hir::DefId>,
}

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
                // types from the receiver, so it refuses nowhere.
                if resolved.is_some() {
                    plan.module_bindings.insert(binding);
                }
                continue;
            };
            // The export's home module: package emission links only local
            // package modules; a library interface refuses at the read.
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

/// Emit one unit's translation unit with the package arena decision applied.
fn emit_unit(
    unit: &AnalyzedProgramNode,
    plan: &UnitPlan,
    arena: bool,
) -> Result<(String, bool), Vec<Diagnostic>> {
    let mut emitter = CCodegen::new(&unit.analysis.hir, &unit.analysis.interner);
    emitter.set_display_tokens(unit.analysis.display_tokens.clone());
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
    emitter
        .generate_package_unit(&unit.analysis.hir, &unit.analysis.types, arena)
        .map(|unit| (unit.code, unit.allocates))
        .map_err(|error| vec![codegen_diagnostic(error, &unit.path)])
}

/// Write the unit set, replacing any stale unit file a previous build owned.
fn write_unit_set(
    package: &AnalyzedProgram,
    options: &CPackageOptions,
    plans: &Plans,
    emitted: &BTreeMap<ModuleId, (String, bool)>,
) -> Result<CPackageBuild, Vec<Diagnostic>> {
    std::fs::create_dir_all(&options.output_dir).map_err(|error| {
        vec![crate::package_diagnostic_error(format!(
            "cannot create package C output dir {}: {error}",
            options.output_dir.display()
        ))]
    })?;
    let mut units = Vec::with_capacity(emitted.len());
    let mut entry_path = None;
    for (id, (code, _)) in emitted {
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

/// Delete `.c` files a previous build of this package wrote that the current
/// unit set no longer owns: a renamed module must not linger on the link
/// line.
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
        .filter_map(|entry| entry.ok())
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
/// sibling (`util.c` from `src/util.fab`), `lib.c` for a root-less unit.
fn unit_file_name(unit: &AnalyzedProgramNode) -> String {
    if unit.is_entry {
        "main.c".to_owned()
    } else {
        format!("{}.c", module_key_of(unit))
    }
}

/// The unit's C-safe module key, shared with the artifact plan's file names.
fn module_key_of(unit: &AnalyzedProgramNode) -> String {
    if unit.module_segments.is_empty() {
        "lib".to_owned()
    } else {
        radix_codegen_shared::ident::sanitize_rust_module_ident(&unit.module_segments.join("_"))
    }
}

/// The leaf's named rejection as a located codegen diagnostic.
fn codegen_diagnostic(error: CodegenError, path: &Path) -> Diagnostic {
    let mut diagnostic = Diagnostic::codegen_error(&error.message)
        .with_file(path.display().to_string())
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen);
    for arg in error.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value);
    }
    diagnostic
}
