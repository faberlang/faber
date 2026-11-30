//! Fold analyzed local TypeScript modules into one compiler output stream.
//!
//! The package emission seam supplies an `AnalyzedProgram`; each node's HIR, arenas, and
//! semantic tables must belong to the same successful analysis. This adapter emits every local
//! node in application mode, augments bare uses of namespace exports, and wraps module exports.
//! It passes entry text, dependency-first sibling text, and relative import spellings to the
//! shared `merge_package_modules` seam, which owns collision rejection and final assembly.
//! Unlike `ts_project`, sibling emission here uses application mode and textual export wrapping,
//! not the leaf's library mode. That wrapping is not a source-visibility check. Graph discovery,
//! semantic analysis, and target availability are established upstream or by shared dispatch, not
//! inferred from the presence of TypeScript text.
//!
//! Existing package diagnostics are preserved. Missing entry, dispatch failure, wrong output
//! family, and merge collisions append diagnostics and return no output, never a partial stream.
//! Cycles terminate during ordering but are not rejected here. This route neither emits separate
//! provider files nor installs a runtime, writes files, invokes formatters/`tsc`, or executes code.
//! `ts_project` and `ts_build` own the separate multi-file Node build route.

use std::collections::BTreeSet;
use std::path::Path;

use radix::module::CompileResult;
use radix::module::Output;
use radix::program::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};

use super::module_order::visit;
use super::product::{augment_namespace_imports, top_level_ts_decl_names, wrap_module_exports};
use super::ts_project::TS_TARGET;

/// Preserve accumulated diagnostics while ensuring a failed assembly has no usable output.
fn failure(diagnostics: Vec<radix::module::diagnostics::Diagnostic>) -> CompileResult {
    CompileResult {
        output: None,
        diagnostics,
    }
}

/// Emit and merge all local nodes, returning TypeScript text or diagnostics with no output.
///
/// The caller supplies a successfully analyzed package, including coherent per-node arenas
/// and namespace-export facts; this adapter does not recheck existing diagnostic severities.
/// `input` is used only to anchor package-wide errors. The entry must exist in the package and
/// produce code. All nodes, including ones not reachable from the entry, participate.
///
/// Failures are carried in `CompileResult`: existing diagnostics remain in order, the first
/// generation/assembly failure is appended, and `output` is `None`. A successful merge retains
/// existing diagnostics and does not prove host TypeScript acceptance. No provider-source
/// collection accompanies the folded output: retaining an external import does not establish
/// that a runtime or library satisfying it has been installed. The module namespace name uses
/// the last analyzed module segment, or `main` when no segment exists; it is not sanitized here.
/// The text adapters require the generated declaration layout they recognize, not arbitrary TS.
pub(crate) fn generate_package_ts_result(
    package: &AnalyzedProgram,
    input: &Path,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
) -> CompileResult {
    let mut diagnostics = package.diagnostics.clone();

    let Some(entry) = package.entry_node() else {
        diagnostics.push(
            crate::package_diagnostic_error("package has no entry unit for TypeScript assembly")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_ts_entry_missing"),
        );
        return failure(diagnostics);
    };

    // Source has already been read and analyzed in its reader locale. The shared dispatch
    // still needs an output surface for intrinsic spellings; this route supplies Latin.
    // This is not a second reader-locale selection or a translation of the emitted program.
    let latin = radix::module::locale::latin_locale_pack();
    let surface = radix::module::locale::KeywordSurface::new(&latin);

    let mut generated: Vec<(&AnalyzedProgramNode, String)> = Vec::new();
    for unit in package.nodes.values() {
        let is_entry = unit.path == entry.path;
        // A merged sibling that emits a lane launch names the generated
        // worker budget, so it needs the configured count too. A sibling
        // without one carries no declaration, so the fold cannot redeclare it.
        let worker_count =
            if is_entry || radix::module::codegen::ts::module_has_lane_launch(&unit.analysis.hir) {
                host_worker_count
            } else {
                None
            };
        let raw = match radix::module::codegen::generate_from_analyzed_with_worker_count(
            TS_TARGET,
            &unit.analysis,
            &surface,
            radix::module::codegen::OutputMode::Application,
            None,
            worker_count,
        ) {
            Ok(Output::TypeScript(output)) => output.code,
            Ok(_) => {
                diagnostics.push(
                    crate::package_diagnostic_error(
                        "TypeScript package codegen returned a non-TypeScript output",
                    )
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_ts_codegen_failed"),
                );
                return failure(diagnostics);
            }
            Err(err) => {
                let mut diag = crate::package_diagnostic_error(err.message)
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "package_ts_codegen_failed");
                for arg in err.args {
                    diag = diag.with_arg(arg.name, arg.value);
                }
                diagnostics.push(diag);
                return failure(diagnostics);
            }
        };
        // Augmentation needs the unit's original namespace-export facts and local declaration
        // names. Add those imports before wrapping exports changes the top-level text shape.
        let local_names = top_level_ts_decl_names(unit);
        let code = augment_namespace_imports(&raw, &unit.namespace_exports, &local_names);
        let module_name = unit.module_segments.last().map_or("main", String::as_str);
        // This compatibility wrapper recognizes unindented generated declarations; it does not
        // consult authored visibility and must not be used to enforce an export access boundary.
        let code = wrap_module_exports(code, module_name);
        generated.push((unit, code));
    }

    let Some(entry_code) = generated
        .iter()
        .find(|(unit, _)| unit.path == entry.path)
        .map(|(_, code)| code.as_str())
    else {
        diagnostics.push(
            crate::package_diagnostic_error("entry unit produced no TypeScript output")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_ts_codegen_failed"),
        );
        return failure(diagnostics);
    };

    // Entry code is the merge head, not another sibling: including it in both positions
    // would duplicate declarations and executable entry code in the folded stream.
    let modules = ordered_module_units(package, &generated);
    let internal_specifiers = internal_import_specifiers(package);
    match radix::module::codegen::ts::merge_package_modules(
        entry_code,
        &modules,
        &internal_specifiers,
    ) {
        Ok(code) => CompileResult {
            output: Some(Output::TypeScript(radix::module::TypeScriptOutput { code })),
            diagnostics,
        },
        Err(err) => {
            diagnostics.push(
                crate::package_diagnostic_error(err.to_string())
                    .with_file(input.display().to_string())
                    .with_arg("issue", "package_ts_merge_collision")
                    .with_arg("target", "ts"),
            );
            failure(diagnostics)
        }
    }
}

/// Collect relative import spellings that the fold should remove from the combined stream.
///
/// Classification is syntactic (`./` or `../`), not a graph-membership check. The caller relies
/// on package analysis having resolved those imports as local units. Both the authored path
/// and that path with `.js` appended are included; external provider specifiers are retained.
/// The set is global to the fold and compared by spelling, not importer-relative identity.
/// No path normalization or extension detection is performed here.
fn internal_import_specifiers(package: &AnalyzedProgram) -> BTreeSet<String> {
    let mut specifiers = BTreeSet::new();
    for unit in package.nodes.values() {
        for item in &unit.analysis.hir.items {
            let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            let path = unit.analysis.interner.resolve(import.path);
            if path.starts_with("./") || path.starts_with("../") {
                specifiers.insert(path.to_owned());
                // The fold may see authored or emitted spellings. Keep both without trying
                // to resolve them against an individual importing module's directory.
                specifiers.insert(format!("{path}.js"));
            }
        }
    }
    specifiers
}

/// Non-entry `(file name, code)` pairs, dependencies first.
///
/// Post-order DFS over the local import graph: dependencies are pushed before
/// the unit that imports them. Starts at the package entry, then sweeps any
/// never-visited node in map order as a stable fallback. The entry unit is
/// omitted because it is the fold head. Cycles terminate through the visited set but are not
/// rejected here, so dependency-first order is guaranteed only for acyclic edges. Missing
/// graph nodes or generated entries are skipped rather than diagnosed by this helper. File
/// labels flatten module segments with underscores; they identify merge inputs, not disk paths.
/// The code lookup uses source paths rather than vector positions: the generated list's order
/// need not match traversal order. Labels and code are cloned for the merger's owned inputs.
/// This helper does not disambiguate labels: for example, `a_b` and `a::b` both yield `a_b.ts`.
fn ordered_module_units(
    package: &AnalyzedProgram,
    generated: &[(&AnalyzedProgramNode, String)],
) -> Vec<(String, String)> {
    let mut visited: BTreeSet<ModuleId> = BTreeSet::new();
    let mut order: Vec<ModuleId> = Vec::new();
    if let Some(entry) = &package.entry {
        visit(package, entry, &mut visited, &mut order);
    }
    for id in package.nodes.keys() {
        visit(package, id, &mut visited, &mut order);
    }

    let mut modules = Vec::new();
    for id in order {
        if package.entry.as_ref() == Some(&id) {
            continue;
        }
        let Some(unit) = package.nodes.get(&id) else {
            continue;
        };
        let Some((_, code)) = generated
            .iter()
            .find(|(candidate, _)| candidate.path == unit.path)
        else {
            continue;
        };
        let file_name = if unit.module_segments.is_empty() {
            "main.ts".to_owned()
        } else {
            format!("{}.ts", unit.module_segments.join("_"))
        };
        modules.push((file_name, code.clone()));
    }
    modules
}
