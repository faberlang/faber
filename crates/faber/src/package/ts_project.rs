//! In-memory TypeScript ES-module file plans for the Node project builder.
//!
//! Local emission consumes an `AnalyzedProgram`, keeping each node's HIR, interner, type arena,
//! and semantic side tables together through shared codegen dispatch. The entry uses application
//! mode and siblings library mode. Paths preserve the local source tree relative to its common
//! directory; dependency-first DFS determines emission order, with cycles cut by a visited set.
//! Provider emission separately uses the package resolver and a configured analysis cache,
//! producing root-level dash-joined file names and skipping native-lowered Norma modules.
//!
//! The result contains text and paths, not written or typechecked JavaScript. Missing entry or
//! emission failure returns diagnostics without a partial file plan. Existing package diagnostics
//! are not copied into these results: callers must admit the analyzed package before emission.
//! Provider lookup may read library sources; neither route writes the project or launches tools.
//! `ts_build` combines the
//! plans and owns disk output and host-tool execution; `ts_package` owns the separate folded
//! single-stream emission route.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use radix::module::Output;
use radix::module::codegen::Target;
use radix::program::analyze::{AnalyzedProgram, ModuleId};

/// The TypeScript backend's target identity.
pub(crate) const TS_TARGET: Target = Target::HirTypeScript;

/// One generated file of the Node project: a path relative to `src/` and its
/// TypeScript text.
pub(crate) struct TsProjectFile {
    /// Destination under the generated `src/` directory, including the `.ts` extension.
    /// Writers trust this path; it must be relative and must not escape that directory.
    pub path: PathBuf,
    /// Emitted ES-module source; not yet checked by the host TypeScript compiler.
    pub code: String,
}

/// Local-module file plan with an entry path identifying one member of `files`.
///
/// Provider files are appended separately by the builder. The plan does not check output-name
/// collisions against provider files or compiler-generated declarations.
pub(crate) struct TsProjectFiles {
    /// Entry unit's `.ts` path relative to `src/`, emitted in application mode.
    pub entry: PathBuf,
    /// Every local unit, entry included, in DFS postorder (not a topological order for cycles).
    pub files: Vec<TsProjectFile>,
}

/// Emit every analyzed local unit as a separate ES module without writing files.
///
/// Requires a package with an entry and coherent per-node analyzed state. Relative layout is
/// preserved from the common unit root, allowing the emitter's `.js` imports to address the
/// corresponding compiled files. The entry uses application mode; other units use library
/// mode with their last module segment (or source stem) as the namespace name. Unreachable
/// local nodes are included after entry-reachable nodes, in stable map traversal order.
/// Source paths must share a usable lexical directory prefix. Paths are not canonicalized or
/// checked for safe output destinations; the strip-prefix fallback retains the original path.
///
/// # Errors
/// Returns one diagnostic when the package has no entry, dispatch fails, or dispatch returns
/// a non-TypeScript output. Emission stops at the first failure and returns no partial plan.
pub(crate) fn generate_ts_project_files(
    package: &AnalyzedProgram,
) -> Result<TsProjectFiles, Vec<radix::module::diagnostics::Diagnostic>> {
    let Some(entry) = package.entry_node() else {
        return Err(vec![
            crate::package_diagnostic_error("package has no entry unit for TypeScript assembly")
                .with_arg("issue", "package_ts_entry_missing"),
        ]);
    };
    let latin = radix::module::locale::latin_locale_pack();
    let surface = radix::module::locale::KeywordSurface::new(&latin);
    // Derive paths from one common root rather than flattening stems: sibling imports retain
    // their relative meaning even when distinct directories contain the same file name.
    let root = common_unit_root(package);

    let mut order: Vec<ModuleId> = Vec::new();
    let mut visited: BTreeSet<ModuleId> = BTreeSet::new();
    if let Some(id) = &package.entry {
        visit(package, id, &mut visited, &mut order);
    }
    for id in package.nodes.keys() {
        visit(package, id, &mut visited, &mut order);
    }

    let mut files = Vec::new();
    for id in order {
        let Some(unit) = package.nodes.get(&id) else {
            continue;
        };
        let is_entry = unit.path == entry.path;
        let stem = unit
            .path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("main")
            .to_owned();
        let module_name = unit.module_segments.last().cloned().unwrap_or(stem);
        // Only the entry owns application startup. Siblings must expose declarations without
        // introducing a second application entry into the generated Node project.
        let mode = if is_entry {
            radix::module::codegen::OutputMode::Application
        } else {
            radix::module::codegen::OutputMode::Library
        };
        let code = match radix::module::codegen::generate_from_analyzed_with_options(
            TS_TARGET,
            &unit.analysis,
            &surface,
            mode,
            Some(&module_name),
        ) {
            Ok(Output::TypeScript(output)) => output.code,
            Ok(_) => {
                return Err(vec![
                    crate::package_diagnostic_error(
                        "TypeScript package codegen returned a non-TypeScript output",
                    )
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_ts_codegen_failed"),
                ]);
            }
            Err(err) => {
                let mut diag = crate::package_diagnostic_error(err.message)
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_ts_codegen_failed");
                for arg in err.args {
                    diag = diag.with_arg(arg.name, arg.value);
                }
                return Err(vec![diag]);
            }
        };
        let relative = unit
            .path
            .strip_prefix(&root)
            .unwrap_or(&unit.path)
            .with_extension("ts");
        files.push(TsProjectFile {
            path: relative,
            code,
        });
    }
    let entry_path = entry
        .path
        .strip_prefix(&root)
        .unwrap_or(&entry.path)
        .with_extension("ts");
    Ok(TsProjectFiles {
        entry: entry_path,
        files,
    })
}

/// The deepest directory that holds every unit of the package, so relative
/// imports between units keep their meaning in the generated tree.
///
/// This is a lexical component-prefix calculation over parent paths, not canonicalization.
/// An empty package yields an empty path; ordinary generation already requires an entry.
fn common_unit_root(package: &AnalyzedProgram) -> PathBuf {
    let mut root: Option<PathBuf> = None;
    for unit in package.nodes.values() {
        let dir = unit
            .path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        root = Some(match root {
            None => dir,
            Some(current) => current
                .components()
                .zip(dir.components())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a)
                .collect(),
        });
    }
    root.unwrap_or_default()
}

/// Emit every provider module the package reaches (`norma:*` and locked
/// libraries) as its own library-mode ES module `<provider>-<module>.ts` at
/// the project's `src/` root, matching the specifiers the importing units
/// emit (`./norma-console.js`). Single-segment `norma:math`, `norma:time`, and `norma:json`
/// imports are excluded from this file plan rather than emitted as provider modules.
///
/// Uses `config` to initialize the product library cache and each expanded import's package
/// resolver identity to obtain analyzed state. Deduplicates by provider plus full module path
/// in first-encounter order. Only imports already listed in each node's expanded imports are
/// visited here; this function does not recursively discover additional imports itself.
/// Returns an empty vector when all imports are skipped or no provider modules are present.
/// Does not write files, detect dash-name collisions, or run `tsc`.
///
/// # Errors
/// Returns the first library analysis/resolution or emission diagnostic, with no partial list.
pub(crate) fn generate_ts_library_files(
    package: &AnalyzedProgram,
    config: &radix::module::driver::Config,
) -> Result<Vec<TsProjectFile>, Vec<radix::module::diagnostics::Diagnostic>> {
    let latin = radix::module::locale::latin_locale_pack();
    let surface = radix::module::locale::KeywordSurface::new(&latin);
    let mut cache = super::library_cache_with_config(config);
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut files = Vec::new();
    for unit in package.nodes.values() {
        for import in &unit.expanded_library_imports {
            let package_name = import.module.package.as_str();
            let segments = &import.module.module_path;
            if package_name == "norma"
                && segments.len() == 1
                && matches!(segments[0].as_str(), "math" | "time" | "json")
            {
                continue;
            }
            // Provider plus full module path, not the dash-joined name, is the deduplication key.
            // Different identities that flatten to the same destination are not rejected here.
            if !seen.insert((package_name.to_owned(), segments.join("/"))) {
                continue;
            }
            let stem = format!("{package_name}-{}", segments.join("-"));
            let module_name = segments.last().cloned().unwrap_or_else(|| stem.clone());
            let code = radix::program::library::with_library_cached_analysis_mut(
                import,
                &package.library_resolver,
                &mut cache,
                |analysis, _| match radix::module::codegen::generate_from_analyzed_with_options(
                    TS_TARGET,
                    &*analysis,
                    &surface,
                    radix::module::codegen::OutputMode::Library,
                    Some(&module_name),
                )? {
                    Output::TypeScript(output) => Ok(output.code),
                    _ => Err(radix::module::codegen::CodegenError {
                        message: "TypeScript library codegen returned a non-TypeScript output"
                            .to_owned(),
                        args: Vec::new(),
                    }),
                },
            )
            .map_err(|diag| vec![diag])?;
            files.push(TsProjectFile {
                path: PathBuf::from(format!("{stem}.ts")),
                code,
            });
        }
    }
    Ok(files)
}

/// Append an import-graph DFS postorder using package-scoped module identities.
///
/// Mark before recursion to terminate cycles; this guarantees termination, not cycle rejection
/// or a true dependency ordering within a cycle. The caller owns `visited` and `order` so
/// disconnected graph components can share one traversal. Missing IDs may be appended and are
/// skipped by consumers that look up actual nodes.
pub(super) fn visit(
    package: &AnalyzedProgram,
    id: &ModuleId,
    visited: &mut BTreeSet<ModuleId>,
    order: &mut Vec<ModuleId>,
) {
    if !visited.insert(id.clone()) {
        return;
    }
    for successor in package.imports.local_successors(id) {
        visit(package, successor, visited, order);
    }
    order.push(id.clone());
}
