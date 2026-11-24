//! In-memory TypeScript ES-module file plans for the Node project builder.
//!
//! Local emission consumes an `AnalyzedProgram`, passing each node's coherent HIR, interner,
//! type arena, and semantic side tables to shared codegen dispatch. The entry uses application
//! mode and siblings library mode. Lexical paths relative to a common source directory retain
//! the local import layout. DFS postorder puts dependencies first for acyclic imports; a visited
//! set cuts cycles without validating them. Every local node participates, not just reachable ones.
//!
//! Provider emission separately consults the graph's expanded imports and library resolver,
//! with a product analysis cache initialized from the caller's config. It emits flat dash-joined
//! paths and skips two single-segment Norma imports. Provider files live at the generated source
//! root even when local files are nested; this module does not rewrite the imports in those files.
//! Both plans trust source identities and path/name conventions; they do not reject destination
//! collisions or validate containment.
//!
//! Results contain text and paths, not files or host-checked JavaScript. Missing entry or an
//! emission failure returns diagnostics without a partial plan. Existing package diagnostics are
//! not copied: callers must admit the analyzed package before emission. Provider resolution may
//! read sources, but neither route writes output or launches tools. `ts_build` combines the plans
//! and owns disk output and execution; `ts_package` owns folded single-stream emission instead.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use radix::module::Output;
use radix::module::codegen::Target;
use radix::program::analyze::{AnalyzedProgram, ModuleId};

/// Target identity requested by both TypeScript package emission routes.
///
/// Naming the target does not enable its backend; shared dispatch checks feature availability
/// and rejects unsupported analyzed input before returning source.
pub(crate) const TS_TARGET: Target = Target::HirTypeScript;

/// One generated ES-module source and its intended destination relative to `src/`.
///
/// This carrier does not enforce path safety or destination uniqueness; producers and the writer
/// must agree on those conventions before a plan is persisted.
pub(crate) struct TsProjectFile {
    /// Destination under the generated `src/` directory, including the `.ts` extension.
    /// Writers trust this path; it must be relative and must not escape that directory.
    pub path: PathBuf,
    /// Emitted ES-module source; not yet checked by the host TypeScript compiler.
    pub code: String,
}

/// Local-module file plan with an entry path identifying one member of `files`.
///
/// Provider files are appended separately by the builder, after the local files. The plan does
/// not check output-name collisions against provider files or compiler-generated declarations,
/// and dropping it has no filesystem effects.
pub(crate) struct TsProjectFiles {
    /// Entry unit's `.ts` path relative to `src/`, emitted in application mode.
    pub entry: PathBuf,
    /// Local units, entry included, in DFS postorder (not a topological order for cycles).
    /// The builder subsequently appends provider files without changing `entry`.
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
/// Shared dispatch borrows the analysis without mutating its arenas. Its keyword surface comes
/// from the Latin pack for intrinsic emission, independently of each source's reader locale.
///
/// # Errors
/// Returns one diagnostic when the package has no entry, dispatch fails, or dispatch returns
/// a non-TypeScript output. Emission stops at the first failure and returns no partial plan.
/// Existing graph edges to absent nodes are skipped by the traversal consumer, not diagnosed;
/// callers must supply the complete analyzed graph rather than using this as graph validation.
pub(crate) fn generate_ts_project_files(
    package: &AnalyzedProgram,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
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
        let is_entry = package.entry.as_ref() == Some(&id);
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
        let worker_count =
            if is_entry || radix::module::codegen::ts::module_has_lane_launch(&unit.analysis.hir) {
                host_worker_count
            } else {
                None
            };
        // The CLI-aware entry carries `@ cli` parsing, help and exits; the
        // ordinary analyzed route would emit its args local uninitialized.
        let cli_entry = if is_entry {
            unit.analysis.cli_program.as_ref()
        } else {
            None
        };
        let code = if let Some(program) = cli_entry {
            match radix::module::codegen::generate_ts_cli(
                &unit.analysis.hir,
                &unit.analysis.types,
                &unit.analysis.interner,
                program,
                &unit.analysis.display_tokens,
                worker_count,
            ) {
                Ok(output) => output.code,
                Err(err) => {
                    let mut diag = crate::package_diagnostic_error(err.message)
                        .with_file(unit.path.display().to_string())
                        .with_arg("issue", "package_ts_codegen_failed");
                    for arg in err.args {
                        diag = diag.with_arg(arg.name, arg.value);
                    }
                    return Err(vec![diag]);
                }
            }
        } else {
            match radix::module::codegen::generate_from_analyzed_with_worker_count(
                TS_TARGET,
                &unit.analysis,
                &surface,
                mode,
                Some(&module_name),
                worker_count,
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

/// Emit provider modules listed in the package's expanded imports as library-mode ES modules.
///
/// Destinations use `<provider>-<dash-joined-module-path>.ts` at the generated `src/` root; for
/// example, `norma:console` yields `norma-console.ts`. This plan supplies files, not import
/// rewriting. Single-segment `norma:math` imports are included because the package emission keeps
/// their namespace imports; `norma:time` and `norma:json` are excluded.
///
/// Uses `config` to initialize the product library cache and each expanded import's package
/// resolver identity to obtain analyzed state. Deduplicates by provider plus full module path
/// in first-encounter order. Only imports already listed in each node's expanded imports are
/// visited here; this function does not recursively discover additional imports itself.
/// Returns an empty vector when all imports are skipped or no provider modules are present.
/// The config must be appropriate for analyzing those imports; it is not recovered from the
/// entry's analysis here. Does not write files, detect dash-name collisions, or run `tsc`.
/// Provider paths are rooted at `src/`, unlike the directory-preserving local-module paths.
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
            // This exclusion is keyed by provider and full path, not by the leaf name alone.
            // A similarly named module from another provider still needs its library file.
            // `norma:math` is carried: its functions are analyzed Faber, not native JS, so a
            // package build emits the provider module its namespace binding names.
            if package_name == "norma"
                && segments.len() == 1
                && matches!(segments[0].as_str(), "time" | "json")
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
            // Keep resolver identity until analysis is borrowed; the flattened filename is
            // only a destination and must never be used to resolve a library definition.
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
