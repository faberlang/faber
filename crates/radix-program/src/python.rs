//! Compiler-owned Python package assembly.
//!
//! Mirrors the Wasm lane's posture: the compiler assembles the package itself,
//! with no product toolchain seam. Every unit is emitted through the shared
//! HIR→Python codegen as a standalone module — per-module `.py` emission with
//! imports derived from analyzed identity, exactly as `decl.rs
//! generate_import` spells them — and the collection travels in
//! [`PackageCompileResult::python_modules`] (the Go `go_modules` analog).
//!
//! The generic package build lane writes a single output, so
//! `compile_package` folds the collection into the entry stream through the
//! pure [`merge_package_modules`] (the TypeScript fold, adapted to Python's
//! namespace-import shape): sibling bodies join the entry stream
//! dependencies-first, sibling import lines are dropped, and each sibling's
//! top-level names are bound into a namespace object under the name its
//! importers spell, so qualified references (`geometry.area`, `decl.mk`)
//! keep working. A product multi-file writer later can consume
//! `python_modules` plus the entry code from `compile_package_result`
//! directly.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use radix_hir_python::PythonCodegen;

use radix_module::codegen::Codegen as _;
use radix_module::driver::AnalyzedModule;

use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode};
use crate::emit::{PackageCompileResult, compile_failure};
use crate::package_diagnostic_error;

/// Assemble a Python package: every unit as a standalone `.py` module with
/// its analyzed imports, plus the entry stream the fold runs.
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

    let mut entry_code = None;
    let mut sibling_files: Vec<(String, String, String)> = Vec::new();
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
            // The Python module spelling the package's imports write: the
            // unit's path segments, dotted. The file name nests the same
            // segments as directories, as the artifact plan lays out.
            let module = unit.module_segments.join(".");
            let file = if unit.module_segments.is_empty() {
                "__init__.py".to_owned()
            } else {
                format!("{}.py", unit.module_segments.join("/"))
            };
            sibling_files.push((file, module, code));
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

    let internal_specifiers = internal_import_specifiers(package);
    let bindings = internal_import_bindings(package, &internal_specifiers);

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
        python_modules: sibling_files
            .iter()
            .map(|(file, _, code)| (file.clone(), code.clone()))
            .collect(),
        #[cfg(feature = "hir-python")]
        python_bindings: bindings,
    }
}

/// Emit one analyzed unit as a standalone Python module.
fn generate_python_unit(
    unit: &AnalyzedProgramNode,
) -> Result<String, radix_module::codegen::CodegenError> {
    let analysis: &AnalyzedModule = &unit.analysis;
    let mut r#gen = PythonCodegen::new(&analysis.hir, &analysis.types, &analysis.interner);
    r#gen.set_display_tokens(analysis.display_tokens.clone());
    r#gen.set_failable_facts(&failable_facts(analysis));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies.ordo_order.comparisons);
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

/// Register the merged-stream spellings of the unit's imported definitions.
///
/// The per-unit name catalog only knows local declarations, so references
/// into sibling modules (`decl.mk`, a `decl.Mensura` annotation) resolve
/// through registrations instead: the namespace binding's own definition
/// spells the binding, and the file interface's type exports keep their
/// member spelling qualified through the binding (`shapes.Circle`) — both
/// the standalone module file and the merged stream resolve the member
/// through the binding (the module attribute on its own file, the namespace
/// object the merge writes). This mirrors the Go registration at the same
/// boundary.
fn register_python_imports(r#gen: &mut PythonCodegen<'_>, analysis: &AnalyzedModule) {
    let resolver = &analysis.resolver;
    let interner = &analysis.interner;
    let libraries = &analysis.libraries;
    // Defs a spelled import already registered with a qualified spelling; the
    // bindingless walk below must not clobber them with the bare member name.
    let mut registered: HashSet<radix_module::hir::DefId> = HashSet::new();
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

/// Python module spellings in the package that name a sibling unit (`./` or
/// `../` relative import paths, normalized the way the import emitter spells
/// them). The fold drops those import lines.
fn internal_import_specifiers(package: &AnalyzedProgram) -> BTreeSet<String> {
    let mut specifiers = BTreeSet::new();
    for unit in package.nodes.values() {
        for item in &unit.analysis.hir.items {
            let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let path = unit.analysis.interner.resolve(import.path);
            if path.starts_with("./") || path.starts_with("../") {
                specifiers.insert(normalize_python_module(path));
            }
        }
    }
    specifiers
}

/// `(local binding, merged-stream name)` pairs the fold writes after the
/// sibling bodies: namespace aliases (`geometry = planum`) and selective
/// member aliases (`make = mk`) for imports that name a sibling.
fn internal_import_bindings(
    package: &AnalyzedProgram,
    internal_specifiers: &BTreeSet<String>,
) -> Vec<(String, String)> {
    let mut bindings = Vec::new();
    for unit in package.nodes.values() {
        for item in &unit.analysis.hir.items {
            let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let module = normalize_python_module(unit.analysis.interner.resolve(import.path));
            if !internal_specifiers.contains(&module) {
                continue;
            }
            let canon = module.rsplit('.').next().unwrap_or(&module).to_owned();
            if import.selective {
                for member in &import.items {
                    let local = member.alias.as_ref().unwrap_or(&member.name);
                    bindings.push((
                        unit.analysis.interner.resolve(*local).to_owned(),
                        unit.analysis.interner.resolve(member.name).to_owned(),
                    ));
                }
            } else if !import.items.is_empty() {
                // A namespace import: the binding is the item's local name
                // (the declared module name when none was spelled, D7.7).
                let item = &import.items[0];
                let binding = item.alias.as_ref().unwrap_or(&item.name);
                let binding = unit.analysis.interner.resolve(*binding).to_owned();
                if binding != canon {
                    bindings.push((binding, canon));
                }
            }
        }
    }
    bindings.sort();
    bindings.dedup();
    bindings
}

/// Normalize a relative import path to the Python module spelling the import
/// emitter writes (`./planum` becomes `planum`).
fn normalize_python_module(path: &str) -> String {
    let trimmed = path
        .trim_start_matches("./")
        .trim_start_matches('/')
        .trim_end_matches(".fab")
        .trim_end_matches(".py");
    trimmed.replace(['/', '\\'], ".")
}
