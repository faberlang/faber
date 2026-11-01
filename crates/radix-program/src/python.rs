//! Assemble analyzed package modules as Python source files, without writing or executing them.
//!
//! `emit.rs` checks route availability before calling this assembler. Each node supplies coherent
//! analyzed HIR, types, symbols, function effects, display tokens, and tensor-order facts to the
//! Python emitter. The entry becomes the main output string; non-entry `(relative filename, code)`
//! pairs travel in `PackageCompileResult::python_modules` for the product writer.
//!
//! Sibling filenames and import overrides both derive from analyzed module segments, not textual
//! import paths, so aliases, frontmatter groups, and parent-directory imports agree with the written
//! layout. Empty non-entry identities become `__init__.py`; empty identities are not installed as
//! import overrides. Target-native and unresolved imports retain the emitter's own spelling policy.
//!
//! Assembly requires an entry and rejects Python filename collisions, including claims on the fixed
//! entry filename, before generating any module. A missing entry or emission failure returns
//! diagnostics without partial output. Existing package diagnostics are copied into the result;
//! consumers still own the diagnostic admission check. No filesystem I/O or target tools run here.

use std::path::Path;

use radix_hir_python::PythonCodegen;

use radix_module::codegen::Codegen as _;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::AnalyzedModule;

use crate::PYTHON_ENTRY_FILE;
use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode};
use crate::artifact_plan::ModuleId;
use crate::emit::{PackageCompileResult, compile_failure};
use crate::package_diagnostic_error;

/// Assemble a Python package: every unit as a standalone `.py` module with
/// its analyzed imports, plus the entry module the writer runs.
///
/// The graph and per-unit import identities must already be installed by package analysis. Sibling
/// files follow node-map order and use slash-separated relative paths. `input` is only a diagnostic
/// anchor. Missing or inconsistent entry identity, collisions, and the first codegen error return a
/// failure with no output; a successful assembly does not write the returned files.
pub(crate) fn compile_package_python(
    package: &AnalyzedProgram,
    input: &Path,
) -> PackageCompileResult {
    let mut diagnostics = package.diagnostics.clone();

    let Some(entry_id) = package.entry.clone() else {
        diagnostics.push(
            package_diagnostic_error("package has no entry unit for Python assembly")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_python_entry_missing")
                .with_arg("target", "python"),
        );
        return compile_failure(diagnostics);
    };

    let collisions = python_module_file_collisions(package, &entry_id);
    if !collisions.is_empty() {
        diagnostics.extend(collisions);
        return compile_failure(diagnostics);
    }

    let mut entry_code = None;
    let mut sibling_files: Vec<(String, String)> = Vec::new();
    for (id, unit) in &package.nodes {
        let code = match generate_python_unit(unit) {
            Ok(code) => code,
            Err(error) => {
                let mut diag = package_diagnostic_error(error.message)
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_python_codegen_failed")
                    .with_arg("target", "python");
                for arg in error.args {
                    diag = diag.with_arg(arg.name, arg.value);
                }
                diagnostics.push(diag);
                return compile_failure(diagnostics);
            }
        };
        if *id == entry_id {
            entry_code = Some(code);
        } else {
            // The unit's analyzed identity is the file name: segments nested
            // as directories, each sanitized as a Python identifier so the
            // stem matches the dotted spelling its importers use.
            let file = python_module_file(&unit.module_segments);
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
        return compile_failure(diagnostics);
    };

    PackageCompileResult {
        compile_result: radix_module::CompileResult {
            output: Some(radix_module::Output::Python(radix_module::PythonOutput {
                code: entry_code,
            })),
            diagnostics,
        },
        #[cfg(feature = "hir-go")]
        go_modules: Vec::new(),
        #[cfg(feature = "hir-python")]
        python_modules: sibling_files,
    }
}

/// Refuse colliding module names by name: the sanitized identity decides a
/// unit's file, so two units that claim one file — or a sibling that claims
/// the entry's [`PYTHON_ENTRY_FILE`] — would overwrite each other on disk
/// (the writer emits modules first and the entry last) and be
/// indistinguishable to `import`. The entry claims its file first; every
/// later claimant is refused with both claimants named.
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
    for (id, unit) in &package.nodes {
        if id == entry_id {
            continue;
        }
        let file = python_module_file(&unit.module_segments);
        let name = python_module_display_name(&unit.module_segments);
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

/// The name a unit's identity is refused by: the dotted spelling its
/// importers use, or `__init__` for a source-root `mod.fab` unit.
///
/// Derived from the file the unit would write — the same spelling law that
/// names it — so the refused name is always the module the collision is
/// about: `main.py` refuses as `main`, the source root's `__init__.py` as
/// `__init__`. Segments are identifier-sanitized file stems, so the
/// directory-to-dot restore is lossless.
fn python_module_display_name(segments: &[String]) -> String {
    python_module_file(segments)
        .strip_suffix(".py")
        .map_or_else(String::new, |stem| stem.replace('/', "."))
}

/// The emitted file name of a unit's identity: the dotted module spelling
/// nested as directories (`["sub", "thing"]` → `sub/thing.py`). A unit whose
/// identity is the source root itself (`mod.fab` beside the entry) becomes
/// the directory's `__init__.py`.
fn python_module_file(segments: &[String]) -> String {
    if segments.is_empty() {
        "__init__.py".to_owned()
    } else {
        format!(
            "{}.py",
            radix_hir_python::python_module_spelling(segments).replace('.', "/")
        )
    }
}

/// Emit one coherent analyzed unit, carrying the same side tables used by single-module dispatch.
///
/// Imported names must be registered before emission because the local name catalog cannot derive
/// sibling definition spellings. Emitter errors propagate without a placeholder source module.
fn generate_python_unit(
    unit: &AnalyzedProgramNode,
) -> Result<String, radix_module::codegen::CodegenError> {
    let analysis: &AnalyzedModule = &unit.analysis;
    let mut r#gen = PythonCodegen::new(&analysis.hir, &analysis.types, &analysis.interner);
    r#gen.set_display_tokens(analysis.display_tokens.clone());
    r#gen.set_failable_facts(&failable_facts(analysis));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies.ordo_order.comparisons);
    r#gen.set_package_import_modules(sibling_import_modules(analysis));
    register_python_imports(&mut r#gen, analysis);
    let output = r#gen.generate(&analysis.hir, &analysis.types, &analysis.interner)?;
    Ok(output.code)
}

/// The shared failable-fact surface, built from the unit's analyzed function
/// facts (the same conversion the dispatch boundary performs for every
/// analyzed emit).
fn failable_facts(analysis: &AnalyzedModule) -> radix_hir_python::FailableFacts {
    let facts = &analysis.function_facts;
    radix_hir_python::FailableFacts {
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
        let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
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
            modules.insert(
                path.clone(),
                radix_hir_python::python_module_spelling(segments),
            );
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
/// registration at the same boundary.
fn register_python_imports(r#gen: &mut PythonCodegen<'_>, analysis: &AnalyzedModule) {
    let resolver = &analysis.resolver;
    let interner = &analysis.interner;
    let libraries = &analysis.libraries;
    // Defs a spelled import already registered with a qualified spelling; the
    // bindingless walk below must not clobber them with the bare member name.
    let mut registered: std::collections::HashSet<radix_module::hir::DefId> =
        std::collections::HashSet::new();
    for item in &analysis.hir.items {
        let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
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
            r#gen.register_imported_def(import_item.def_id, interner.resolve(binding).to_owned());
            for export in resolver.imported_file_type_exports(binding) {
                if libraries.items.contains_key(&export.def_id) {
                    continue;
                }
                let canonical = resolver.imported_export_canonical_name(binding, export.member);
                r#gen.register_imported_def(
                    export.def_id,
                    format!(
                        "{}.{}",
                        interner.resolve(binding),
                        interner.resolve(canonical)
                    ),
                );
                registered.insert(export.def_id);
            }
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
            r#gen.register_imported_def(export.def_id, interner.resolve(canonical).to_owned());
        }
    }
}
