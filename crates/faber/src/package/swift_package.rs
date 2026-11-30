//! Fold analyzed local Swift modules into one compiler source stream.
//!
//! The package emission seam supplies an `AnalyzedProgram`; each node's HIR, arenas, and
//! semantic tables must belong to the same successful analysis. This adapter emits every local
//! node except the entry in package-member mode inside its namespace enum, then emits the entry
//! in application mode with the union of the members' runtime requirements as its helper seed.
//! Joined module segments name both the artifact file and the namespace, so two units whose
//! flattened names collide are refused rather than silently merged.
//!
//! Dependency-first traversal reuses the TypeScript project visit. Existing package diagnostics
//! are preserved. Missing entry, dispatch failure, wrong output family, and namespace collisions
//! append diagnostics and return no output, never a partial stream. Cycles terminate during
//! ordering but are not rejected here. This route writes no files, invokes `swiftc`, or executes
//! code; `host_run` owns compilation and execution of the folded stream.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use radix::module::CompileResult;
use radix::module::Output;
use radix::module::codegen::SwiftPackageMemberNeeds;
use radix::program::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};

use super::module_order::visit;

/// Preserve accumulated diagnostics while ensuring a failed assembly has no usable output.
fn failure(diagnostics: Vec<radix::module::diagnostics::Diagnostic>) -> CompileResult {
    CompileResult {
        output: None,
        diagnostics,
    }
}

/// Emit and fold all local nodes, returning one Swift source or diagnostics with no output.
///
/// The caller supplies a successfully analyzed package, including coherent per-node arenas.
/// `input` is used only to anchor package-wide errors. The entry must exist in the package and
/// produce code. All nodes, including ones not reachable from the entry, participate.
///
/// Failures are carried in `CompileResult`: existing diagnostics remain in order, the first
/// generation/assembly failure is appended, and `output` is `None`. A successful fold retains
/// existing diagnostics and does not prove host Swift acceptance. The namespace name uses the
/// last path segment's flattened module identity, capitalized for readability; a collision is a
/// package error because the fold cannot keep two same-named namespace enums distinct.
pub(crate) fn generate_package_swift_result(
    package: &AnalyzedProgram,
    input: &Path,
    _host_worker_count: Option<radix::module::driver::HostWorkerCount>,
) -> CompileResult {
    let mut diagnostics = package.diagnostics.clone();

    let Some(entry_id) = package.entry.as_ref() else {
        diagnostics.push(
            crate::package_diagnostic_error("package has no entry unit for Swift assembly")
                .with_file(input.display().to_string())
                .with_arg("issue", "package_swift_entry_missing"),
        );
        return failure(diagnostics);
    };
    let Some(entry) = package.nodes.get(entry_id) else {
        diagnostics.push(
            crate::package_diagnostic_error(
                "package entry unit is missing from the analyzed graph",
            )
            .with_file(input.display().to_string())
            .with_arg("issue", "package_swift_entry_missing"),
        );
        return failure(diagnostics);
    };

    let mut namespaces: BTreeMap<ModuleId, String> = BTreeMap::new();
    let mut owners: BTreeMap<String, &ModuleId> = BTreeMap::new();
    let entry_names: BTreeSet<&str> = entry
        .analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            use radix::hir::HirItemKind;
            let name = match &item.kind {
                HirItemKind::Function(value) if !value.field_walk_template => value.name,
                HirItemKind::Struct(value) => value.name,
                HirItemKind::Enum(value) => value.name,
                HirItemKind::Interface(value) => value.name,
                HirItemKind::TypeAlias(value) => value.name,
                HirItemKind::Constant(value) => value.name,
                _ => return None,
            };
            Some(entry.analysis.interner.resolve(name))
        })
        .collect();
    for (id, unit) in &package.nodes {
        if id == entry_id {
            continue;
        }
        let namespace = namespace_for(unit);
        if entry_names.contains(namespace.as_str()) {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "Swift package module {} maps to namespace `{namespace}` declared by the entry",
                    unit.path.display()
                ))
                .with_file(entry.path.display().to_string())
                .with_arg("issue", "package_swift_merge_collision")
                .with_arg("target", "swift")
                .with_arg("namespace", namespace),
            );
            return failure(diagnostics);
        }
        if let Some(prior) = owners.insert(namespace.clone(), id) {
            let prior_path = package.nodes.get(prior).map_or_else(
                || prior.segments.join("/"),
                |node| node.path.display().to_string(),
            );
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "Swift package modules {} and {} both map to namespace `{namespace}`; rename one module",
                    prior_path,
                    unit.path.display()
                ))
                .with_file(unit.path.display().to_string())
                .with_arg("issue", "package_swift_merge_collision")
                .with_arg("target", "swift")
                .with_arg("namespace", namespace),
            );
            return failure(diagnostics);
        }
        namespaces.insert(id.clone(), namespace);
    }

    let mut visited: BTreeSet<ModuleId> = BTreeSet::new();
    let mut order: Vec<ModuleId> = Vec::new();
    visit(package, entry_id, &mut visited, &mut order);
    for id in package.nodes.keys() {
        visit(package, id, &mut visited, &mut order);
    }

    let mut seed = SwiftPackageMemberNeeds::default();
    let mut pieces: Vec<String> = Vec::new();
    for id in order {
        if &id == entry_id {
            continue;
        }
        let Some(unit) = package.nodes.get(&id) else {
            continue;
        };
        let Some(namespace) = namespaces.get(&id) else {
            continue;
        };
        let aliases = alias_namespaces(package, &id, &namespaces);
        match radix::module::codegen::generate_swift_package_member_from_analyzed(
            &unit.analysis,
            &unit.analysis.hir,
            namespace,
            &aliases,
            &seed,
        ) {
            Ok(output) => {
                seed = output.needs;
                pieces.push(output.code);
            }
            Err(err) => {
                diagnostics.push(codegen_error_diagnostic(&unit.path, err));
                return failure(diagnostics);
            }
        }
    }

    let aliases = alias_namespaces(package, entry_id, &namespaces);
    match radix::module::codegen::generate_swift_package_entry_from_analyzed(
        &entry.analysis,
        &entry.analysis.hir,
        &aliases,
        &seed,
    ) {
        Ok(output) => {
            pieces.push(output.code);
            CompileResult {
                output: Some(Output::Swift(radix::module::SwiftOutput {
                    code: pieces.join("\n"),
                })),
                diagnostics,
            }
        }
        Err(err) => {
            diagnostics.push(codegen_error_diagnostic(&entry.path, err));
            failure(diagnostics)
        }
    }
}

/// Module identity flattened with `_`, matching the artifact planner's sibling file names.
///
/// The first scalar is uppercased so the package-member enum reads as a Swift type. An empty
/// segment list names the source-root module after its file stem instead of its parent path.
fn namespace_for(unit: &AnalyzedProgramNode) -> String {
    let base = if unit.module_segments.is_empty() {
        unit.path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("Module")
            .to_owned()
    } else {
        unit.module_segments.join("_")
    };
    let mut chars = base.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => "Module".to_owned(),
    }
}

/// Import binding → provider namespace for one unit's non-selective local imports.
///
/// Targets absent from `namespaces` (the entry or a dangling graph edge) are skipped. The
/// emitter's alias-route lookup keys by HIR import-binding identity, not by this map alone.
fn alias_namespaces(
    package: &AnalyzedProgram,
    from: &ModuleId,
    namespaces: &BTreeMap<ModuleId, String>,
) -> HashMap<String, String> {
    let mut aliases = HashMap::new();
    for (binding, target) in package.imports.local_edges(from) {
        if let Some(namespace) = namespaces.get(target) {
            aliases.insert(binding.clone(), namespace.clone());
        }
    }
    aliases
}

/// Preserve backend error facts while ensuring a package failure has an issue.
///
/// A backend constructor that names an issue keeps it, so a target-capability refusal stays
/// identifiable to the corpus judge; supply `package_swift_codegen_failed` only when the error
/// named none. The diagnostic also retains the source path.
fn codegen_error_diagnostic(
    path: &Path,
    err: radix::module::codegen::CodegenError,
) -> radix::module::diagnostics::Diagnostic {
    let named_issue = err.args.iter().any(|arg| arg.name == "issue");
    let mut diag =
        crate::package_diagnostic_error(err.message).with_file(path.display().to_string());
    for arg in err.args {
        diag = diag.with_arg(arg.name, arg.value);
    }
    if !named_issue {
        diag = diag.with_arg("issue", "package_swift_codegen_failed");
    }
    diag
}
