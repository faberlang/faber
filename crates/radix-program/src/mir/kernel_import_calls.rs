//! Check imported namespace calls in package kernels before HIR call rewriting.
//!
//! Single-module analysis diagnoses same-module host calls; linked imports also need the
//! callee's original declaration checked. Package linking supplies synthetic targets and source
//! identities, allowing this pass to consult local analyzed HIR or cached library analysis.
//! A plain host callee produces `SEM008` with issue `nucleum_host_call`, independently of the
//! later runner/device selection. Kernels and `nucleum_fragment` functions are not host callees.
//!
//! `driver` invokes this after link discovery and before specialization or namespace rewriting,
//! while the original call shapes still identify import bindings. Only top-level kernel bodies
//! and namespace calls recognized by `NamespaceCallCollector` are covered; unresolved source
//! identities, non-function targets, and unavailable library analyses are skipped. Success is
//! therefore not a complete device-call validation proof. Linking, semantic analysis, lowering,
//! and backend admission own their other rejection checks.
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
/// namespace-call rewriting. Synthetic source IDs must identify the same original definitions
/// used by the link table. Local target names are resolved with their own node's interner;
/// library targets use cached analysis, which may read files and mutate `library_cache`.
///
/// Only top-level functions marked `is_kernel` with bodies are scanned. Calls absent from the
/// collector/link source map and failed library-analysis lookups are ignored rather than diagnosed
/// here; `Ok(())` means no host call was established within this pass's coverage.
///
/// # Errors
/// Returns all discovered host-call diagnostics, each at the importing unit's call span with
/// code `SEM008`, issue `nucleum_host_call`, `callee`, and reason `not_a_kernel`. No definition
/// span is attached, and library-analysis errors are not forwarded by this pass. Diagnostic
/// construction may read caller source to translate body-relative spans into source context.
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
                let Some((target_path, target_def)) =
                    links.sources.iter().find_map(|((path, def), synthetic)| {
                        (*synthetic == call.old_target).then(|| (path.clone(), *def))
                    })
                else {
                    continue;
                };
                // Package-owned bodies are authoritative even for self-imported library paths.
                // A cache failure supplies no role evidence, so this pass leaves that call alone.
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
/// companion interner. `None` covers absent definitions, non-functions, kernels, and fragments;
/// it does not prove an unresolved call safe for a device.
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

/// Fragments compose into device bodies without being launch kernels, so neither role is host.
fn is_host(function: &HirFunction) -> bool {
    !function.is_kernel && !function.nucleum_fragment
}

/// Reuse MIR-lowering diagnostic transport, then restore the semantic code and named arguments
/// used for same-module kernel-call rejection. The importing call is the primary location;
/// diagnostic transport may read its source for context. No cross-file definition span is supplied.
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
