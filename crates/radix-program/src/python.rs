//! Compiler-owned Python package assembly.
//!
//! Mirrors the Wasm lane's posture: the compiler assembles the package itself,
//! with no product toolchain seam. Every unit is emitted through the shared
//! HIR→Python codegen as a standalone module — per-module `.py` emission with
//! imports derived from analyzed identity — and the collection travels in
//! [`PackageCompileResult::python_modules`] (the Go `go_modules` analog).
//!
//! Filenames and imports share one law: both derive from the analyzed module
//! identity of the unit. A sibling at `src/sub/thing.fab` is written as
//! `sub/thing.py`, and every importer's `import` line spells the same segments
//! dotted (`import sub.thing as thing`) through the package-import override
//! installed on the codegen — never the textual import path, which cannot
//! express `../` escapes, frontmatter groups, or identifier sanitization. The
//! product writer (`faber build -t python`) consumes the collection and the
//! entry directly; there is no single-stream fold. Because identifier
//! sanitization can map two identities to one file (`main_.fab` and the
//! entry both spell `main`), assembly refuses colliding module names by
//! name instead of letting the writer overwrite one with the other.

use std::path::Path;

use radix_hir_python::PythonCodegen;

use radix_module::codegen::Codegen as _;
use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix_module::driver::AnalyzedModule;

use crate::PYTHON_ENTRY_FILE;
use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode};
use crate::artifact_plan::ModuleId;
use crate::emit::{PackageCompileResult, compile_failure};
use crate::package_diagnostic_error;

/// Assemble a Python package: every unit as a standalone `.py` module with
/// its analyzed imports, plus the entry module the writer runs.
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
    let unwritable = reject_source_root_modules(package, &entry_id);
    if !unwritable.is_empty() {
        diagnostics.extend(unwritable);
        return compile_failure(diagnostics);
    }

    // A package with siblings shares one `FaberError` identity: every unit
    // imports the class from the shared module instead of defining its own,
    // so a failure raised in one module is caught by a handler in another.
    // A single-unit package keeps the per-module class (there is no other
    // module to share with, and the single-stream emit path folds only the
    // entry).
    let shared_error = (package.nodes.len() > 1)
        .then(|| radix_hir_python::SHARED_ERROR_FILE.to_owned())
        .map(|file| (radix_hir_python::SHARED_ERROR_MODULE.to_owned(), file));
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
            return compile_failure(diagnostics);
        }
        let (code, used_shared_error) = match generate_python_unit(
            unit,
            shared_error.as_ref().map(|(module, _)| module.as_str()),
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
                return compile_failure(diagnostics);
            }
        };
        needs_shared_error |= used_shared_error;
        if *id == entry_id {
            entry_code = Some(code);
        } else {
            // The unit's analyzed identity is the file name: segments nested
            // as directories, each sanitized as a Python identifier so the
            // stem matches the dotted spelling its importers use.
            let file = python_module_file(unit);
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
    if let Some((_, file)) = shared_error
        && needs_shared_error
    {
        sibling_files.insert(0, (file, radix_hir_python::SHARED_ERROR_SOURCE.to_owned()));
    }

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
    if package.nodes.len() > 1 {
        // The shared `FaberError` module the assembly may write claims its
        // file like any sibling, so a unit spelled `_faber_error.fab` is
        // refused instead of trading places with the runtime module.
        owners.insert(
            radix_hir_python::SHARED_ERROR_FILE.to_owned(),
            "the shared FaberError module".to_owned(),
        );
    }
    for (id, unit) in &package.nodes {
        if id == entry_id {
            continue;
        }
        let file = python_module_file(unit);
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
            package_diagnostic_error(format!(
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

/// The name a unit's identity is refused by: the dotted spelling its
/// importers use, or `__init__` for a source-root `mod.fab` unit.
///
/// Derived from the file the unit would write — the same spelling law that
/// names it — so the refused name is always the module the collision is
/// about: `main.py` refuses as `main`, the source root's `__init__.py` as
/// `__init__`. Segments are identifier-sanitized file stems, so the
/// directory-to-dot restore is lossless.
fn python_module_display_name(file: &str) -> String {
    file.strip_suffix(".py")
        .map_or_else(String::new, |stem| stem.replace('/', "."))
}

/// The emitted file name of a unit's identity: the dotted module spelling
/// nested as directories (`["sub", "thing"]` → `sub/thing.py`). A unit whose
/// source is a directory module — `mod.fab`/`main.fab`, the stem-popping
/// names — becomes its directory's `__init__.py` (`sub/mod.fab` →
/// `sub/__init__.py`), the file `import sub` resolves; spelling it `sub.py`
/// would shadow the `sub` package directory its flat siblings need.
pub(crate) fn python_module_file(unit: &AnalyzedProgramNode) -> String {
    let segments = &unit.module_segments;
    if is_directory_module_source(unit) {
        return format!(
            "{}/__init__.py",
            radix_hir_python::python_module_spelling(segments).replace('.', "/")
        );
    }
    if segments.is_empty() {
        "__init__.py".to_owned()
    } else {
        format!(
            "{}.py",
            radix_hir_python::python_module_spelling(segments).replace('.', "/")
        )
    }
}

/// Whether the unit's source file is one of the stem-popping directory-module
/// names (`mod.fab`, `main.fab`) — the same pair [`crate::modules`]
/// recognizes when it derives the analyzed identity. Such a unit is its
/// directory's module, so it writes the directory's `__init__.py`.
fn is_directory_module_source(unit: &AnalyzedProgramNode) -> bool {
    !unit.module_segments.is_empty()
        && matches!(
            unit.path.file_name().and_then(|name| name.to_str()),
            Some("mod.fab" | "main.fab")
        )
}

/// Apply the shared preflight the single-file driver applies before backend
/// dispatch (`generate_from_analyzed_with_options`) to one package unit: the
/// target-unsupported type gates and the native-leaf gate, which walks this
/// unit's own `ad` routes, the routes its imports serve, and the carried
/// provider units. A unit the single-file compile refuses is refused here
/// with the same named issue instead of reaching backend emission.
fn preflight_python_unit(
    unit: &AnalyzedProgramNode,
) -> Result<(), radix_codegen_shared::CodegenError> {
    let target = radix_module::codegen::Target::HirPython;
    let analysis: &AnalyzedModule = &unit.analysis;
    radix_codegen_shared::reject_bits_type(&analysis.types, target)?;
    radix_codegen_shared::reject_ledger_type(&analysis.types, target)?;
    radix_codegen_shared::reject_ranged_int_type(&analysis.types, target)?;
    radix_codegen_shared::reject_ranged_list_type(&analysis.types, target)?;
    crate::leaf_gate::reject_unsupported_leaves(unit, target)
}

/// Emit one analyzed unit as a standalone Python module. The second return
/// reports whether the unit imported `FaberError` through the shared module.
fn generate_python_unit(
    unit: &AnalyzedProgramNode,
    shared_error_module: Option<&str>,
) -> Result<(String, bool), radix_codegen_shared::CodegenError> {
    let target = radix_module::codegen::Target::HirPython;
    let analysis: &AnalyzedModule = &unit.analysis;
    let hir = analysis
        .hir
        .without_unavailable_declarations(&analysis.interner);
    let hir = &*hir;
    let mut r#gen = PythonCodegen::new(hir, &analysis.types, &analysis.interner);
    r#gen.set_display_tokens(analysis.display_tokens.clone());
    r#gen.set_failable_facts(&failable_facts(analysis));
    r#gen.set_ordo_order_rows(&analysis.tensor_edge_policies.ordo_order.comparisons);
    r#gen.set_package_import_modules(sibling_import_modules(analysis));
    if let Some(module) = shared_error_module {
        r#gen.set_shared_error_module(Some(module.to_owned()));
    }
    register_python_imports(&mut r#gen, analysis);
    let output = match &analysis.cli_program {
        // The entry carries the package's CLI surface: the single-file path
        // would emit through `generate_python_cli`, so assembly emits the
        // same CLI support (argument classes, parser, entry binding) here.
        Some(program) => {
            radix_codegen_shared::reject_unlowered_value_types(&analysis.types, target)?;
            let ir = radix_module::codegen::cli_ir::to_cli_ir(program);
            r#gen.generate_cli(hir, &analysis.types, &analysis.interner, &ir)?
        }
        None => r#gen.generate(hir, &analysis.types, &analysis.interner)?,
    };
    let used_shared_error = r#gen.shared_faber_error_used();
    Ok((output.code, used_shared_error))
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
/// transform.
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
    // Sanitized spellings: the import line and the emitting module both
    // spell identifiers through `sanitize_python_identifier` (a binding or
    // member named `enumerate` emits `enumerate_`), so a registration under
    // the raw source spelling would point every reference at a name no
    // module defines.
    let spelling = |symbol| radix_hir_python::sanitize_python_identifier(interner.resolve(symbol));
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
