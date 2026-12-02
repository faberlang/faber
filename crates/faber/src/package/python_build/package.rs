//! Assemble a successfully analyzed package as an entry and separate Python modules.
//!
//! `faber_emission_seams` installs this callback in `radix::program::emit`. Input nodes must
//! retain their own coherent HIR, type arena, interner, resolver, and function/provider facts;
//! an `AnalyzedProgram` assembled by hand is not proof of those invariants. The callback emits
//! every local node, not just the entry's reachable closure. The entry becomes primary Python
//! output; sibling `(relative path, source)` pairs travel in `PackageModuleEmission::modules`.
//! `python_build` writes that set, while the compiler's single-stream route refuses siblings.
//!
//! Files and imports derive from analyzed module identity through the same Python naming rules,
//! rather than from authored import-path text. Sanitized filename collisions, including the
//! reserved entry and shared-error filenames, are refused before emission. A non-entry module
//! with empty identity is also refused because the output root has no importable module name.
//! Multi-node graphs use a shared `FaberError` class when needed so cross-module handlers agree
//! on exception identity. Node-map order determines emission order, not dependency order.
//!
//! Missing entry, naming refusals, preflight rejection, and backend errors retain prior
//! diagnostics but return neither primary output nor siblings. Existing diagnostic severities
//! are not rechecked here; the surrounding compiler applies warning policy and suppresses
//! error-bearing output. This module generates text in memory: no files, tools, diagnostic
//! printing, Python syntax checking, or program execution. Per-unit source generation remains
//! in the Python code generator; publication and stale-file cleanup belong to the parent writer.

use std::path::Path;

use radix::module::codegen::Codegen as _;
use radix::module::codegen::python::{
    FailableFacts, PythonCodegen, SHARED_ERROR_FILE, SHARED_ERROR_MODULE, package_module_file,
    python_module_spelling, sanitize_python_identifier,
};
use radix::module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix::module::driver::AnalyzedModule;
use radix::program::PYTHON_ENTRY_FILE;
use radix::program::analyze::{AnalyzedProgram, AnalyzedProgramNode};
use radix::program::artifact_plan::ModuleId;
use radix::program::emit::PackageModuleEmission;

use super::PYTHON_TARGET;
use crate::package_diagnostic_error;

/// Assemble all local nodes as importable Python source, preserving package diagnostics.
///
/// The caller supplies successful analysis with coherent per-unit arenas and import identities;
/// `input` only anchors package-wide errors. A missing entry selection is refused, as is
/// an entry ID absent from `nodes`. No graph traversal restricts which nodes are emitted.
/// Success returns the entry as primary output and non-entry files in node-map order, with a
/// shared-error module prepended only if used. An empty sibling list is valid for one node.
///
/// Collision checks accumulate all conflicts and return before root-module checks; if those
/// pass, root-module checks accumulate all refusals. Codegen then stops at the first failing node.
/// Every refusal has no output and an empty module list, even if earlier nodes emitted
/// successfully. The result retains diagnostics rather than printing them; the outer dispatcher,
/// not this callback, enforces warning/error policy.
pub(crate) fn generate_package_python_emission(
    package: &AnalyzedProgram,
    input: &Path,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
) -> PackageModuleEmission {
    let mut diagnostics = package.diagnostics.clone();

    let Some(entry_id) = package.entry.clone() else {
        diagnostics.push(
            package_diagnostic_error("package has no entry unit for Python assembly")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_python_entry_missing")
                .with_arg("target", "python"),
        );
        return failure(diagnostics);
    };

    if !package.nodes.contains_key(&entry_id) {
        diagnostics.push(
            package_diagnostic_error("package entry unit is absent from the analyzed nodes")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_python_entry_missing")
                .with_arg("target", "python"),
        );
        return failure(diagnostics);
    }

    let collisions = python_module_file_collisions(package, &entry_id);
    if !collisions.is_empty() {
        diagnostics.extend(collisions);
        return failure(diagnostics);
    }
    let unwritable = reject_source_root_modules(package, &entry_id);
    if !unwritable.is_empty() {
        diagnostics.extend(unwritable);
        return failure(diagnostics);
    }

    // A package with siblings shares one `FaberError` identity: every unit
    // imports the class from the shared module instead of defining its own,
    // so a failure raised in one module is caught by a handler in another.
    // A single-unit package keeps the per-module class (there is no other
    // module to share with, and the single-stream emit path folds only the
    // entry).
    let shared_error = (package.nodes.len() > 1)
        .then(|| SHARED_ERROR_FILE.to_owned())
        .map(|file| (SHARED_ERROR_MODULE.to_owned(), file));
    let mut entry_code = None;
    let mut sibling_files: Vec<(String, String)> = Vec::new();
    let mut needs_shared_error = false;
    for (id, unit) in &package.nodes {
        if let Err(error) = preflight_python_unit(unit) {
            let mut diag = package_diagnostic_error(error.message)
                .with_file(unit.path.display().to_string())
                .with_phase(DiagnosticPhase::Codegen);
            for arg in error.args {
                diag = diag.with_arg(arg.name, arg.value);
            }
            diagnostics.push(diag);
            return failure(diagnostics);
        }
        let (code, used_shared_error) = match generate_python_unit(
            unit,
            shared_error.as_ref().map(|(module, _)| module.as_str()),
            if *id == entry_id {
                host_worker_count
            } else {
                None
            },
        ) {
            Ok(output) => output,
            Err(error) => {
                let mut diag = package_diagnostic_error(error.message)
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_python_codegen_failed")
                    .with_arg("target", "python");
                for arg in error.args {
                    diag = diag.with_arg(arg.name, arg.value);
                }
                diagnostics.push(diag);
                return failure(diagnostics);
            }
        };
        needs_shared_error |= used_shared_error;
        if *id == entry_id {
            entry_code = Some(code);
        } else {
            // The unit's analyzed identity is the file name: segments nested
            // as directories, each sanitized as a Python identifier so the
            // stem matches the dotted spelling its importers use.
            let file = package_module_file(&unit.module_segments, &unit.path);
            sibling_files.push((file, code));
        }
    }
    let Some(entry_code) = entry_code else {
        diagnostics.push(
            package_diagnostic_error("entry unit produced no Python output")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_python_codegen_failed")
                .with_arg("target", "python"),
        );
        return failure(diagnostics);
    };
    if let Some((_, file)) = shared_error
        && needs_shared_error
    {
        sibling_files.insert(
            0,
            (file, radix::module::codegen::python::shared_error_source()),
        );
    }

    PackageModuleEmission {
        compile_result: radix::module::CompileResult {
            output: Some(radix::module::Output::Python(radix::module::PythonOutput {
                code: entry_code,
            })),
            diagnostics,
        },
        modules: sibling_files,
    }
}

/// Failed assembly: retain diagnostics in order, but expose no entry or partially emitted files.
fn failure(diagnostics: Vec<Diagnostic>) -> PackageModuleEmission {
    PackageModuleEmission {
        compile_result: radix::module::CompileResult {
            output: None,
            diagnostics,
        },
        modules: Vec::new(),
    }
}

/// Refuse colliding module names by name: the sanitized identity decides a
/// unit's file, so two units that claim one file — or a sibling that claims
/// the entry's [`PYTHON_ENTRY_FILE`] — would overwrite each other on disk
/// (the writer emits modules first and the entry last) and be
/// indistinguishable to `import`. The entry claims its file first; every
/// later claimant is refused with both claimants named. For multi-node graphs the shared-error
/// filename is reserved even if no emitted unit ultimately uses that runtime module. This
/// checks exact filename equality, not case-folded filesystem equivalence or Python import
/// resolution between directory modules and ordinary modules.
fn python_module_file_collisions(
    package: &AnalyzedProgram,
    entry_id: &ModuleId,
) -> Vec<Diagnostic> {
    let mut owners: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut collisions = Vec::new();
    if let Some(entry) = package.nodes.get(entry_id) {
        owners.insert(
            PYTHON_ENTRY_FILE.to_owned(),
            format!("the entry {}", entry.path.display()),
        );
    }
    if package.nodes.len() > 1 {
        // The shared `FaberError` module the assembly may write claims its
        // file like any sibling, so a unit spelled `_faber_error.fab` is
        // refused instead of trading places with the runtime module.
        owners.insert(
            SHARED_ERROR_FILE.to_owned(),
            "the shared FaberError module".to_owned(),
        );
    }
    for (id, unit) in &package.nodes {
        if id == entry_id {
            continue;
        }
        let file = package_module_file(&unit.module_segments, &unit.path);
        let name = python_module_display_name(&file);
        if let Some(prior) = owners.get(&file) {
            collisions.push(
                package_diagnostic_error(format!(
                    "Python package assembly: module `{name}` ({}) writes `{file}`, \
                     already claimed by {prior}; rename one of the units so every module \
                     keeps its own file",
                    unit.path.display()
                ))
                .with_file(unit.path.display().to_string())
                .with_arg("issue", "package_python_module_collision")
                .with_arg("module", name)
                .with_arg("file", file)
                .with_arg("prior", prior.clone())
                .with_arg("target", "python"),
            );
            continue;
        }
        owners.insert(file, format!("module `{name}` ({})", unit.path.display()));
    }
    collisions
}

/// Refuse a non-entry unit at the source root (`mod.fab`/`main.fab` beside
/// a nested entry): its identity is empty — the package root itself — and
/// Python has no importable name for the directory the entry runs from, so
/// the unit would be written as a root `__init__.py` no import line can
/// reach. Renaming the file (`lib.fab`) gives the unit a spellable module.
fn reject_source_root_modules(package: &AnalyzedProgram, entry_id: &ModuleId) -> Vec<Diagnostic> {
    let mut refusals = Vec::new();
    for (id, unit) in &package.nodes {
        if id == entry_id || !unit.module_segments.is_empty() {
            continue;
        }
        refusals.push(
            // target: Python's package root `__init__` is not an importable module name
            crate::package_impossible(format!(
                "Python package assembly: source-root module `{}` has no importable \
                 Python module name (the unit would write the package root's `__init__.py`); \
                 rename the file (for example `lib.fab`) so importers can spell it",
                unit.path.display()
            ))
            .with_file(unit.path.display().to_string())
            .with_arg("issue", "package_python_root_module_unsupported")
            .with_arg("module", "__init__")
            .with_arg("target", "python"),
        );
    }
    refusals
}

/// Derive a diagnostic module label from the proposed filename, not Python import resolution.
///
/// This conversion drops a trailing `.py` and replaces directory separators with dots; a string
/// without that suffix returns empty. It does not special-case a nested `__init__.py`: its
/// display name retains the `.__init__` component.
fn python_module_display_name(file: &str) -> String {
    file.strip_suffix(".py")
        .map_or_else(String::new, |stem| stem.replace('/', "."))
}

/// Apply the shared preflight the single-file driver applies before backend
/// dispatch (`generate_from_analyzed_with_options`) to one package unit: the
/// target-unsupported type gates and the native-leaf gate, which walks this
/// unit's own `ad` routes, the routes its imports serve, and the carried
/// provider units. A unit the single-file compile refuses is refused here
/// with the same named issue instead of reaching backend emission. This explicitly runs the
/// listed type and leaf gates, not the whole single-file dispatcher; it relies on successful
/// package analysis for the remaining semantic invariants.
fn preflight_python_unit(
    unit: &AnalyzedProgramNode,
) -> Result<(), radix_codegen_shared::CodegenError> {
    let analysis: &AnalyzedModule = &unit.analysis;
    radix_codegen_shared::reject_bits_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_words_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_pages_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_non_native_int_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_complex_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_param_float_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_param_decimal_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_ledger_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_ranged_int_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_ranged_float_type(&analysis.types, PYTHON_TARGET)?;
    radix_codegen_shared::reject_ranged_list_type(&analysis.types, PYTHON_TARGET)?;
    radix::module::codegen::reject_unsupported_leaves(analysis, PYTHON_TARGET)
}

/// Emit one analyzed unit with its own arenas and imported-definition spellings.
///
/// `None` keeps the emitter's local error class; `Some` names the shared module to import if
/// failure support is used. The boolean reports actual shared-error use, not merely that a
/// module name was supplied. Unavailable declarations are removed from the emission view
/// without changing the stored analysis. CLI-bearing units use CLI generation and its extra
/// value-type gate; other units use ordinary generation. Backend errors propagate unchanged.
fn generate_python_unit(
    unit: &AnalyzedProgramNode,
    shared_error_module: Option<&str>,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
) -> Result<(String, bool), radix_codegen_shared::CodegenError> {
    let analysis: &AnalyzedModule = &unit.analysis;
    let hir = analysis
        .hir
        .without_unavailable_declarations(&analysis.interner);
    let hir = &*hir;
    let mut r#gen = PythonCodegen::new(hir, &analysis.types, &analysis.interner);
    r#gen.set_display_tokens(analysis.display_tokens.clone());
    r#gen.set_failable_facts(&failable_facts(analysis));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies.ordo_order.comparisons);
    r#gen.set_word_routes(&analysis.tensor_edge_policies.word_routes);
    r#gen.set_package_import_modules(sibling_import_modules(analysis));
    if let Some(count) = host_worker_count {
        r#gen.set_host_worker_count(count);
    }
    if let Some(module) = shared_error_module {
        r#gen.set_shared_error_module(Some(module.to_owned()));
    }
    register_python_imports(&mut r#gen, analysis);
    let output = match &analysis.cli_program {
        // The entry carries the package's CLI surface: the single-file path
        // would emit through `generate_python_cli`, so assembly emits the
        // same CLI support (argument classes, parser, entry binding) here.
        Some(program) => {
            radix_codegen_shared::reject_unlowered_value_types(&analysis.types, PYTHON_TARGET)?;
            let ir = radix::module::codegen::cli_ir::to_cli_ir(program);
            r#gen.generate_cli(hir, &analysis.types, &analysis.interner, &ir)?
        }
        None => r#gen.generate(hir, &analysis.types, &analysis.interner)?,
    };
    let used_shared_error = r#gen.shared_faber_error_used();
    Ok((output.code, used_shared_error))
}

/// The shared failable-fact surface, built from the unit's analyzed function
/// facts (the same conversion the dispatch boundary performs for every
/// analyzed emit). Definition and type IDs keep their unit-local identity; this is not a
/// cross-module remapping pass. No `err_ty` entry means no analyzed alternate-exit type for
/// that definition; it is not filled with an inferred backend default.
fn failable_facts(analysis: &AnalyzedModule) -> FailableFacts {
    let facts = &analysis.function_facts;
    FailableFacts {
        failable: facts.failable_defs(),
        err_tys: facts
            .iter()
            .filter_map(|(def_id, fact)| fact.err_ty.map(|err_ty| (def_id, err_ty)))
            .collect(),
        async_defs: facts.async_defs(),
    }
}

/// Sibling-import spellings for one unit: raw import path → the dotted Python
/// module of the target unit's analyzed identity.
///
/// The analyzed package identities map each import's *binding* (the namespace
/// name its references spell, or the raw path for a selective import, which
/// binds no namespace) to the target file's module segments. Walking the
/// unit's imports with the same key recovers the target identity, so the
/// emitted `import` line names the module file the assembly writes — even
/// when the path itself cannot (`../other`, a frontmatter group, or segments
/// that need Python identifier sanitization). Imports the analysis did not
/// resolve to a sibling (libraries, target natives) keep the textual
/// transform. A missing identity table returns an empty override map. Empty segment vectors are
/// skipped rather than mapped to `__init__`; later inserts for a raw path replace earlier entries.
fn sibling_import_modules(analysis: &AnalyzedModule) -> std::collections::BTreeMap<String, String> {
    let mut modules = std::collections::BTreeMap::new();
    let Some(identities) = analysis.package_import_identities.as_ref() else {
        return modules;
    };
    for item in &analysis.hir.items {
        let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let path = analysis.interner.resolve(import.path).to_owned();
        // A selective import binds no namespace, so the identity table keys it
        // by its raw path; a namespace import keys by the binding its items
        // spell (the alias when one was spelled, the declared module name
        // otherwise) — the same key the analysis builds.
        let keys = if import.selective {
            vec![path.clone()]
        } else {
            import
                .items
                .iter()
                .map(|item| {
                    analysis
                        .interner
                        .resolve(item.alias.unwrap_or(item.name))
                        .to_owned()
                })
                .collect()
        };
        for key in keys {
            let Some(segments) = identities.imports.get(&key) else {
                continue;
            };
            if segments.is_empty() {
                continue;
            }
            modules.insert(path.clone(), python_module_spelling(segments));
        }
    }
    modules
}

/// Register the per-module spellings of the unit's imported definitions.
///
/// The per-unit name catalog only knows local declarations, so references
/// into sibling modules (`decl.mk`, a `decl.Mensura` annotation) resolve
/// through registrations instead: the namespace binding's own definition
/// spells the binding, and the file interface's type exports keep their
/// member spelling qualified through the binding (`shapes.Circle`) — both
/// the standalone module file and any consumer resolve the member through
/// the binding (the module attribute on its own file). This mirrors the Go
/// registration at the same boundary. All definition IDs, symbols, and library membership
/// checks must refer to this same analysis. The spelled-import walk skips explicit target
/// imports; library-registry definitions keep their existing emitter route. Explicit qualified
/// or selective registrations take precedence over the bindingless file-interface fallback.
fn register_python_imports(r#gen: &mut PythonCodegen<'_>, analysis: &AnalyzedModule) {
    let resolver = &analysis.resolver;
    let interner = &analysis.interner;
    let libraries = &analysis.libraries;
    // Sanitized spellings: the import line and the emitting module both
    // spell identifiers through `sanitize_python_identifier` (a binding or
    // member named `enumerate` emits `enumerate_`), so a registration under
    // the raw source spelling would point every reference at a name no
    // module defines.
    let spelling = |symbol| sanitize_python_identifier(interner.resolve(symbol));
    // Defs a spelled import already registered with a qualified spelling; the
    // bindingless walk below must not clobber them with the bare member name.
    let mut registered: std::collections::HashSet<radix::module::hir::DefId> =
        std::collections::HashSet::new();
    // The namespace binding each imported type export is reached through, so a
    // variant of an imported enum spells qualified like its parent.
    let mut enum_bindings = std::collections::HashMap::new();
    for item in &analysis.hir.items {
        let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !resolver.namespace_has_file_interface(binding) {
                continue;
            }
            // The namespace binding's definition: `Path(decl)` members and
            // field reads emit through it.
            r#gen.register_imported_def(import_item.def_id, spelling(binding));
            for export in resolver.imported_file_type_exports(binding) {
                if libraries.items.contains_key(&export.def_id) {
                    continue;
                }
                let canonical = resolver.imported_export_canonical_name(binding, export.member);
                r#gen.register_imported_def(
                    export.def_id,
                    format!("{}.{}", spelling(binding), spelling(canonical)),
                );
                registered.insert(export.def_id);
                enum_bindings.insert(export.def_id, binding);
            }
        }
        // A selective import binds no namespace: its interface is keyed by
        // the import path, and a type member binds through the item's own
        // binding — the alias when one was spelled, the member name
        // otherwise. That binding is what the emitted `from … import`
        // line defines, so the registration must spell it (a renamed
        // nominal keeps its alias instead of the provider's member name).
        if import.selective {
            for import_item in &import.items {
                if !resolver.namespace_has_file_interface(import.path) {
                    continue;
                }
                let binding = import_item.alias.unwrap_or(import_item.name);
                if resolver
                    .namespace_file_type(import.path, import_item.name)
                    .is_none()
                {
                    continue;
                }
                let Some(export) = resolver
                    .imported_file_type_exports(import.path)
                    .into_iter()
                    .find(|export| export.member == import_item.name)
                else {
                    continue;
                };
                if libraries.items.contains_key(&export.def_id) {
                    continue;
                }
                r#gen.register_imported_def(export.def_id, spelling(binding));
                registered.insert(export.def_id);
            }
        }
    }
    for (enum_def, _, variants) in resolver.imported_file_enums() {
        let Some(binding) = enum_bindings.get(&enum_def) else {
            continue;
        };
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
            r#gen.register_imported_variant(
                variant.def_id,
                format!("{}.{}", spelling(*binding), spelling(variant.name)),
                fields,
            );
        }
    }
    // Transitive library leaves (no consumer HIR binding) keep their
    // library-registry spelling: the bindingless walk skips them so a file
    // interface cannot shadow `libraries`.
    for namespace in resolver.file_interface_namespaces() {
        for export in resolver.imported_file_type_exports(namespace) {
            if libraries.items.contains_key(&export.def_id) {
                continue;
            }
            if registered.contains(&export.def_id) {
                continue;
            }
            let canonical = resolver.imported_export_canonical_name(namespace, export.member);
            r#gen.register_imported_def(export.def_id, spelling(canonical));
        }
    }
}
