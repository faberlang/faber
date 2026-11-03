//! Check imported namespace calls in package kernels before HIR call rewriting.
//!
//! Single-module analysis diagnoses same-module host calls; linked imports also need the
//! callee's original declaration checked. Package linking supplies synthetic targets and source
//! identities, allowing this pass to consult local analyzed HIR or cached library analysis.
//! A plain host callee produces `SEM008` with issue `nucleum_host_call`, independently of the
//! later runner/device selection. Kernels and `nucleum_fragment` functions are not host callees.
//!
//! `driver.rs` invokes this after link discovery and before specialization or namespace rewriting,
//! while original caller-local import identities still address `PackageMirLinks::calls`. Coverage
//! is structural traversal of top-level kernel bodies, not entry reachability or a transitive
//! call-graph walk. Only field/method namespace calls recognized by `NamespaceCallCollector` are
//! checked: selective bare calls, indirect calls, and instance methods are not matched here.
//! Unresolved source identities, non-function targets, and unavailable library analyses are
//! skipped. Success is therefore not a complete device-call validation proof. `link.rs` owns call
//! target discovery/rewriting, while semantic analysis, lowering, and backend admission retain
//! their separate rejection checks.
//!
//! No HIR is mutated. Library lookup can fill the cache and read library sources; diagnostic
//! construction may read caller source for context, falling back to a span if unavailable.
//! Collected host-call diagnostics are returned together, not emitted or executed here.

use super::air_specialize::NamespaceCallCollector;
use super::{
    AnalyzedProgram, DefId, Diagnostic, HirItemKind, LibraryInterfaceCache, LibraryResolver,
    PackageMirLinks, library_cached_analysis,
};
use radix_module::hir::visit::HirVisitor;
use radix_module::hir::{HirFunction, HirModule};

/// Reject recognized imported namespace calls from package kernels to recoverable host functions.
///
/// Requires coherent analyzed nodes and the `PackageMirLinks` from the same graph, before HIR
/// namespace-call rewriting. Call keys use `(caller path, import DefId, member spelling)`;
/// paths must match the graph's spelling because this pass does no normalization. Each synthetic
/// target must map back to a unique `(source path, source DefId)` in `links.sources`, since a
/// numerical definition ID from one module cannot be used to inspect another module's HIR.
/// Local target names are resolved with their own node's interner; library targets use cached
/// analysis, which may read files and mutate `library_cache`. The cache configuration and resolver
/// must describe the same library interfaces used during linking.
///
/// Only top-level functions marked `is_kernel` with bodies are scanned, including kernels that
/// are never called. No standalone scan of fragment functions, methods, entry blocks, or parameter
/// defaults is performed. Body traversal follows the collector's recursive HIR walk, not runtime
/// control flow; each recognized call occurrence is checked without deduplicating its target.
/// Calls absent from the collector/link source map and failed library-analysis lookups are
/// ignored rather than diagnosed here; `Ok(())` means no host call was established within this
/// pass's coverage, not that every import was resolved or every reachable callee is device-safe.
///
/// # Errors
/// Returns all discovered host-call diagnostics, each at the importing unit's call span with
/// code `SEM008`, issue `nucleum_host_call`, `callee`, and reason `not_a_kernel`. The callee
/// argument is the original declaration's unqualified name, not its importing alias. No definition
/// span is attached, and library-analysis errors are not forwarded by this pass. Diagnostic
/// construction may read caller source to translate body-relative byte spans into source context.
///
/// # Panics
/// A symbol from the wrong interner can panic on resolution. The caller must supply coherent
/// analyses and link identities; this pass does not validate arena bounds.
pub(super) fn check_kernel_import_calls(
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    let mut errors = Vec::new();
    for unit in package.nodes.values() {
        for item in &unit.analysis.hir.items {
            let HirItemKind::Function(function) = &item.kind else {
                continue;
            };
            if !function.is_kernel {
                continue;
            }
            let Some(body) = &function.body else {
                continue;
            };
            // Run on the original namespace shape: rewriting turns its import path into a
            // synthetic definition and would hide the collector's import/member lookup key.
            let mut collector = NamespaceCallCollector {
                unit_path: &unit.path,
                interner: &unit.analysis.interner,
                links,
                calls: Vec::new(),
            };
            collector.visit_block(body);
            for call in collector.calls {
                // The caller sees a synthetic package identity, but device role belongs to the
                // original declaration. Reverse the source map before inspecting another arena.
                // Link allocation must make this inverse unique; find_map does not detect aliases.
                let Some((target_path, target_def)) =
                    links.sources.iter().find_map(|((path, def), synthetic)| {
                        (*synthetic == call.old_target).then(|| (path.clone(), *def))
                    })
                else {
                    continue;
                };
                // Package-owned bodies are authoritative even for self-imported library paths.
                // Do not retry the cache when a local declaration is absent or non-host: a second
                // analysis need not share that declaration's IDs. A cache failure supplies no role
                // evidence, so this pass leaves that call alone rather than guessing it is host.
                let callee =
                    if let Some(node) = package.node_by_path(&target_path).map(|(_, node)| node) {
                        host_function(&node.analysis.hir, target_def)
                            .map(|name| node.analysis.interner.resolve(name).to_owned())
                    } else if let Some(import) = links
                        .libraries
                        .iter()
                        .find(|library| library.path == target_path)
                        .map(|library| library.import.clone())
                        && let Ok(analysis) =
                            library_cached_analysis(&import, library_resolver, library_cache)
                    {
                        host_function(&analysis.hir, target_def)
                            .map(|name| analysis.interner.resolve(name).to_owned())
                    } else {
                        None
                    };
                if let Some(callee) = callee {
                    errors.push(host_call_diagnostic(&unit.path, call.call_span, &callee));
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Return the top-level declaration's name only when `def` denotes a plain host function.
/// `def` must use this HIR module's definition space, and a returned symbol belongs to its
/// companion interner. A function body is not required: device role comes from declaration flags.
/// `None` covers absent definitions, non-functions, kernels, and fragments; it does not prove an
/// unresolved call safe for a device. Methods inside nominal declarations are not searched.
fn host_function(hir: &HirModule, def: DefId) -> Option<radix_module::lexer::Symbol> {
    hir.items.iter().find_map(|item| {
        if item.def_id != def {
            return None;
        }
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        is_host(function).then_some(function.name)
    })
}

/// Classify a declaration as host only when both device-role flags are absent.
/// Fragments compose into device bodies without being launch kernels, so neither role is host.
/// The flags come from analyzed HIR; this predicate does not inspect or validate the function body.
fn is_host(function: &HirFunction) -> bool {
    !function.is_kernel && !function.nucleum_fragment
}

/// Reuse MIR-lowering diagnostic transport, then restore the semantic code and named arguments
/// used for same-module kernel-call rejection. The importing call is the primary location;
/// diagnostic transport may read its source for context. No cross-file definition span is supplied.
/// `span` must be a body-relative byte range for `path`, with shifted offsets that fit `u32`.
/// The adapter keeps the MIR diagnostic phase despite the semantic code; callers receive the
/// owned diagnostic without rendering it. `callee` is copied verbatim into message and argument.
fn host_call_diagnostic(
    path: &std::path::Path,
    span: radix_module::lexer::Span,
    callee: &str,
) -> Diagnostic {
    super::diag::mir_error_diag(
        path,
        radix_mir_lower::lower::MirError {
            message: format!("a kernel calls `{callee}`, which is not a kernel"),
            issue: "nucleum_host_call".to_owned(),
            span,
            definition_span: None,
        },
    )
    .with_code("SEM008")
    .with_arg("callee", callee)
    .with_arg("reason", "not_a_kernel")
}
