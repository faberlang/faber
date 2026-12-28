//! Requalify analyzed package modules for a consumer's target and device compilation policy.
//!
//! Analysis and FHIR loading provide coherent HIR, type/symbol arenas, resolver metadata, and
//! semantic side tables. `qualify_program` delegates each node to the module driver's
//! `qualify_for_target`: device-body mode compatibility and kernel legality are checked even for
//! preservation targets. Other checks, float folding, and local compile-time evaluation follow
//! the driver's target policy. Parsing, typechecking, and backend construct support live elsewhere.
//!
//! With this crate's `runner` feature, the first pass defers modules whose compile-time sites
//! reach imports. If every node qualifies, `evaluate_deferred_sites` visits local dependencies
//! first and evaluates deferred modules over linked MIR. Source-preserving targets skip that
//! second pass. Without `runner`, there is no package-wide evaluation pass; a successful return
//! must not be interpreted as proof that every compile-time body was evaluated.
//!
//! Diagnostics accumulate across modules and must stop emission. Qualification mutates in place,
//! without package-wide rollback; successful deferred module clones are installed immediately.
//! Linked evaluation may load library analysis, execute bounded compile-time MIR, and temporarily
//! replace the process panic hook through the module evaluator. This layer writes no artifacts,
//! launches no target tools, and never runs the program's entry. Contract-target admission is a
//! separate boundary, exposed here for execution and artifact consumers.

use std::collections::{BTreeMap, BTreeSet};

use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};
use handroll::{FxHashMap, FxHashSet};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    AnalyzedModule, Config, PackageFloatDemand, qualify_for_target_with_demand,
};
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_block_mut, walk_expr, walk_expr_mut,
};
use radix_module::hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirImportItem, HirItemKind,
};
use radix_module::lexer::Symbol;
use radix_module::semantic::RadixLane;
use radix_module::semantic::passes::{device_helper_specialize, helper_demand};
use radix_types::{CLOSURE_LIFT_DEF_ID_BASE, USER_DEF_ID_BASE};

/// Enforce annotated contract environments before a package executes or emits
/// an executable artifact. Source analysis, FHIR preservation and inspection
/// keep their existing target-neutral qualification path. The analyses must already have passed
/// semantic marker/profile checks. Unannotated modules accept any target; annotated modules accept
/// the EVM target and the Faber/FHIR preservation targets. This gate checks policy, not whether a
/// backend feature is available or whether the contract's body can be emitted.
///
/// # Errors
/// Returns one `PKG001` / `contract_target_mismatch` per rejecting unit, in node-map order,
/// preserving the selected class span and attributing it to that unit's path.
/// No program state is changed; an empty set of mismatches returns `Ok(())`.
pub(crate) fn require_contract_execution_targets(
    program: &AnalyzedProgram,
    target: radix_module::codegen::Target,
) -> Result<(), Vec<Diagnostic>> {
    let diagnostics: Vec<_> = program
        .nodes
        .values()
        .filter_map(|node| {
            radix_module::driver::require_contract_execution_target(&node.analysis, target)
                .err()
                .map(|diagnostic| (*diagnostic).with_file(node.path.display().to_string()))
        })
        .collect();
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

/// Apply the module driver's target and device-policy qualification to every package node.
///
/// Visits nodes in map order, applying `qualify_for_target` with each node's path and empty source
/// text. Thus diagnostics have no source excerpt even when the caller started from source files.
/// The module driver first checks imported device-body modes and current kernel legality. FHIR
/// then preserves the neutral form; other targets check target-native imports. Faber re-emission
/// preserves authored constants, while other targets fold eligible literal float expressions
/// unless `config.keep_authored_constants` is set, then request local compile-time evaluation.
/// That evaluator is a no-op when the module driver was built without its runner feature.
///
/// With the `runner` feature, imported sites are deferred during that first pass. Only if every
/// module qualifies does a second pass evaluate them, dependencies first, over the linked import
/// closure. Without that feature, the supplied configuration controls per-unit deferral and no
/// package-wide evaluation pass runs. Deferral applies to the whole module when any site reaches
/// an import, not only to that individual site. Callers must supply a consistent, already-analyzed
/// graph with local cycles rejected. This function does not rebuild export interfaces, refresh
/// route snapshots, or perform typechecking, and does not drain existing package diagnostics.
///
/// # Errors
///
/// Returns accumulated per-unit refusals or deferred-evaluation failures. Changes already applied
/// are not rolled back, so callers must discard or otherwise withhold the package from codegen on
/// `Err`. A package with no nodes succeeds. Success does not assert target feature availability or
/// backend construct support. Existing diagnostics must be checked independently by the caller.
/// Choose the per-unit cross-module numeric-generic policy for a package analysis or
/// qualification run targeting `target`.
#[must_use]
pub(crate) fn package_numeric_specialize_policy(
    target: radix_module::codegen::Target,
) -> radix_module::driver::CrossModuleNumericSpecializePolicy {
    if target.supports_cross_module_numeric_specialize() {
        radix_module::driver::CrossModuleNumericSpecializePolicy::DeferToPackage
    } else {
        radix_module::driver::CrossModuleNumericSpecializePolicy::RefuseAndKeepTemplates
    }
}

/// One device specialization clone synthesized during package qualification.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct QualifiedCloneRecord {
    /// Original host helper function name inside the provider module.
    pub orig_name: String,
    /// Synthesized device clone name (typically `<orig_name>__device`).
    pub clone_name: String,
    /// `true` when the original helper was demanded by an external device caller
    /// and exported on the provider's `file_interface` for cross-module retargeting.
    pub exported_for_importers: bool,
}

/// One cross-module device call rewrite applied inside a caller module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct QualifiedCallRewrite {
    /// Local import binding name or module path matched during retargeting.
    pub binding: String,
    /// Original exported function name on the provider.
    pub orig_export: String,
    /// Retargeted device clone export name on the provider.
    pub clone_export: String,
}

/// Compact summary of one qualification refusal diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct QualifiedRefusal {
    /// Optional diagnostic code (for example `"SEM008"`).
    pub code: Option<String>,
    /// Optional structured `reason` argument value.
    pub reason: Option<String>,
    /// Optional file path attributed to the refusal.
    pub file: Option<String>,
    /// Rendered diagnostic message text.
    pub message: String,
}

impl QualifiedRefusal {
    fn from_diagnostic(diagnostic: &Diagnostic) -> Self {
        let reason = diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "reason")
            .map(|arg| arg.value.clone());
        let file = (!diagnostic.file.is_empty()).then(|| diagnostic.file.clone());
        Self {
            code: diagnostic.code.map(str::to_owned),
            reason,
            file,
            message: diagnostic.message.clone(),
        }
    }
}

/// Recorded caller-driven device demands, synthesized clones, call rewrites, and refusals
/// observed during a single [`qualify_program_with_report`] pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QualificationDeviceReport {
    /// Whether the package contained an entry point or test function enabling closed-world
    /// cross-module demand analysis.
    pub has_package_entry: bool,
    /// Sorted cross-module device demand edges `(caller, provider, export_name)`.
    pub device_demand_edges: BTreeSet<(ModuleId, ModuleId, String)>,
    /// Sorted cross-module host demand edges `(caller, provider, export_name)`.
    pub host_demand_edges: BTreeSet<(ModuleId, ModuleId, String)>,
    /// Per-module exported helper names demanded by external callers in device context.
    pub external_device_helpers: BTreeMap<ModuleId, BTreeSet<String>>,
    /// Per-module exported helper names demanded by external callers in host context.
    pub external_host_helpers: BTreeMap<ModuleId, BTreeSet<String>>,
    /// Per-module synthesized device clones (including internal and exported clones).
    pub module_clones: BTreeMap<ModuleId, Vec<QualifiedCloneRecord>>,
    /// Per-module cross-module device call rewrites applied to call sites.
    pub call_rewrites: BTreeMap<ModuleId, Vec<QualifiedCallRewrite>>,
    /// Per-module caller function names forced into cloning due to calling cloned imports.
    pub force_clone_seeds: BTreeMap<ModuleId, BTreeSet<String>>,
    /// Refusal summaries accumulated when qualification returned `Err`.
    pub refusals: Vec<QualifiedRefusal>,
    /// Pre-qualification direct caller demand summaries captured before any call retargeting
    /// mutates HIR (used by `ir_cache::device_demand` for exact fixed-point recomputation).
    pub(crate) module_demands: BTreeMap<ModuleId, RawModuleCallerDemand>,
}

/// Direct caller-side host and device demand facts extracted from one analyzed module
/// before cross-module fixed-point propagation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RawModuleCallerDemand {
    /// Whether this module owns a program entry block or test function.
    pub has_local_entry_or_test: bool,
    /// Names of local explicit device roots (AIR-lane bodies and graphics stages).
    pub local_device_roots: BTreeSet<String>,
    /// Names of local `kernel` functions.
    pub kernel_functions: BTreeSet<String>,
    /// Imported `(provider, export_name)` pairs demanded directly by this module's own
    /// device roots (kernels, AIR/graphics roots, `do eligible` regions).
    pub own_device_demands: BTreeSet<(ModuleId, String)>,
    /// Imported `(provider, export_name)` pairs demanded directly by this module's own
    /// host roots (entry outside `do eligible`, constants, tests, non-kernel methods).
    pub own_host_demands: BTreeSet<(ModuleId, String)>,
    /// Per-function device-context forwarding edges: if an external caller demands `fn_name`
    /// in device context, these imported `(provider, export_name)` targets are demanded too.
    pub device_forwarding: BTreeMap<String, BTreeSet<(ModuleId, String)>>,
    /// Per-function host-context forwarding edges: if an external caller demands `fn_name`
    /// in host context, these imported `(provider, export_name)` targets are demanded too.
    pub host_forwarding: BTreeMap<String, BTreeSet<(ModuleId, String)>>,
    /// Imported calls whose binding could not be resolved to a local package edge
    /// (for example external library calls or unknown seams).
    pub unresolved_import_calls: BTreeSet<String>,
}

fn local_device_roots(analysis: &AnalyzedModule) -> FxHashSet<DefId> {
    let mut roots: FxHashSet<_> = analysis
        .radix_lanes
        .iter()
        .filter(|(_, lane)| *lane == RadixLane::Air)
        .map(|(id, _)| id)
        .collect();
    roots.extend(analysis.graphics_stage_roots.iter().copied());
    roots
}

/// Resolve `(import_def_id, Option<member>)` references in `analysis` against `local_edges`
/// into `(target_module, exported_function_name)` pairs.
fn resolve_import_call_edges(
    analysis: &AnalyzedModule,
    local_edges: &[(String, ModuleId)],
    calls: &[(DefId, Option<Symbol>)],
) -> Vec<(ModuleId, String)> {
    let mut resolved = Vec::new();
    let interner = &analysis.interner;
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = interner.resolve(import.path);
        for binding in &import.items {
            let target = if import.selective {
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| edge_binding == import_path)
                    .map(|(_, target)| target)
            } else {
                let local_name = interner.resolve(binding.alias.unwrap_or(binding.name));
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| {
                        edge_binding == local_name || edge_binding == import_path
                    })
                    .map(|(_, target)| target)
            };
            let Some(target) = target else {
                continue;
            };
            for (call_id, member) in calls {
                if *call_id != binding.def_id {
                    continue;
                }
                let export_name = if import.selective && member.is_none() {
                    Some(interner.resolve(binding.name))
                } else if !import.selective {
                    member.map(|name| interner.resolve(name))
                } else {
                    None
                };
                if let Some(export_name) = export_name {
                    resolved.push((target.clone(), export_name.to_owned()));
                }
            }
        }
    }
    resolved
}

fn propagate_module_function_demands(
    program: &AnalyzedProgram,
    edges: Vec<(ModuleId, String)>,
    demands: &mut FxHashMap<ModuleId, FxHashSet<DefId>>,
) -> bool {
    let mut changed = false;
    for (target, export_name) in edges {
        let Some(target_node) = program.nodes.get(&target) else {
            continue;
        };
        for item in &target_node.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && target_node.analysis.interner.resolve(function.name) == export_name
            {
                changed |= demands
                    .entry(target.clone())
                    .or_default()
                    .insert(item.def_id);
            }
        }
    }
    changed
}

fn resolve_import_call_edges_checked(
    analysis: &AnalyzedModule,
    local_edges: &[(String, ModuleId)],
    calls: &[(DefId, Option<Symbol>)],
) -> (Vec<(ModuleId, String)>, Vec<String>) {
    let mut resolved = Vec::new();
    let mut unresolved = Vec::new();
    let interner = &analysis.interner;
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = interner.resolve(import.path);
        for binding in &import.items {
            let target = if import.selective {
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| edge_binding == import_path)
                    .map(|(_, target)| target)
            } else {
                let local_name = interner.resolve(binding.alias.unwrap_or(binding.name));
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| {
                        edge_binding == local_name || edge_binding == import_path
                    })
                    .map(|(_, target)| target)
            };
            for (call_id, member) in calls {
                if *call_id != binding.def_id {
                    continue;
                }
                let export_name = if import.selective && member.is_none() {
                    Some(interner.resolve(binding.name))
                } else if !import.selective {
                    member.map(|name| interner.resolve(name))
                } else {
                    None
                };
                if let Some(export_name) = export_name {
                    if let Some(target) = target {
                        resolved.push((target.clone(), export_name.to_owned()));
                    } else {
                        unresolved.push(format!("{import_path}.{export_name}"));
                    }
                }
            }
        }
    }
    (resolved, unresolved)
}

/// Extract direct caller-side device and host demand edges plus per-function forwarding deltas
/// from a single analyzed module using the same helper-demand scans as [`qualify_program`].
pub(crate) fn collect_module_caller_demand(
    analysis: &AnalyzedModule,
    local_edges: &[(String, ModuleId)],
) -> RawModuleCallerDemand {
    let own_roots = local_device_roots(analysis);
    let mut has_local_entry_or_test = analysis.hir.entry.is_some();
    let mut local_device_root_names = BTreeSet::new();
    let mut kernel_functions = BTreeSet::new();
    let mut regular_functions = Vec::new();
    for item in &analysis.hir.items {
        if let HirItemKind::Function(function) = &item.kind {
            let name = analysis.interner.resolve(function.name).to_owned();
            if function.test.is_some() {
                has_local_entry_or_test = true;
            }
            if own_roots.contains(&item.def_id) {
                local_device_root_names.insert(name.clone());
            }
            if function.is_kernel {
                kernel_functions.insert(name);
            } else {
                regular_functions.push((item.def_id, name));
            }
        }
    }

    let mut unresolved_import_calls = BTreeSet::new();
    let (_, base_dev_calls) = helper_demand::demanded_with_imports(&analysis.hir, &own_roots);
    let (base_dev_resolved, base_dev_unresolved) =
        resolve_import_call_edges_checked(analysis, local_edges, &base_dev_calls);
    let own_device_demands: BTreeSet<(ModuleId, String)> = base_dev_resolved.into_iter().collect();
    unresolved_import_calls.extend(base_dev_unresolved);

    let empty = FxHashSet::default();
    let (_, base_host_calls) =
        device_helper_specialize::host_demanded_with_imports(&analysis.hir, &own_roots, &empty);
    let (base_host_resolved, base_host_unresolved) =
        resolve_import_call_edges_checked(analysis, local_edges, &base_host_calls);
    let own_host_demands: BTreeSet<(ModuleId, String)> = base_host_resolved.into_iter().collect();
    unresolved_import_calls.extend(base_host_unresolved);

    let mut device_forwarding = BTreeMap::new();
    let mut host_forwarding = BTreeMap::new();
    for (def_id, fn_name) in regular_functions {
        if own_roots.contains(&def_id) {
            continue;
        }
        let mut dev_roots = own_roots.clone();
        dev_roots.insert(def_id);
        let (_, fn_dev_calls) = helper_demand::demanded_with_imports(&analysis.hir, &dev_roots);
        let (fn_dev_resolved, fn_dev_unresolved) =
            resolve_import_call_edges_checked(analysis, local_edges, &fn_dev_calls);
        let dev_delta: BTreeSet<(ModuleId, String)> = fn_dev_resolved
            .into_iter()
            .filter(|edge| !own_device_demands.contains(edge))
            .collect();
        if !dev_delta.is_empty() {
            device_forwarding.insert(fn_name.clone(), dev_delta);
        }
        unresolved_import_calls.extend(fn_dev_unresolved);

        let mut ext_host = FxHashSet::default();
        ext_host.insert(def_id);
        let (_, fn_host_calls) = device_helper_specialize::host_demanded_with_imports(
            &analysis.hir,
            &own_roots,
            &ext_host,
        );
        let (fn_host_resolved, fn_host_unresolved) =
            resolve_import_call_edges_checked(analysis, local_edges, &fn_host_calls);
        let host_delta: BTreeSet<(ModuleId, String)> = fn_host_resolved
            .into_iter()
            .filter(|edge| !own_host_demands.contains(edge))
            .collect();
        if !host_delta.is_empty() {
            host_forwarding.insert(fn_name, host_delta);
        }
        unresolved_import_calls.extend(fn_host_unresolved);
    }

    RawModuleCallerDemand {
        has_local_entry_or_test,
        local_device_roots: local_device_root_names,
        kernel_functions,
        own_device_demands,
        own_host_demands,
        device_forwarding,
        host_forwarding,
        unresolved_import_calls,
    }
}

struct DemandTrace {
    has_package_entry: bool,
    device_demand_edges: BTreeSet<(ModuleId, ModuleId, String)>,
    host_demand_edges: BTreeSet<(ModuleId, ModuleId, String)>,
    external_device_helpers: BTreeMap<ModuleId, BTreeSet<String>>,
    external_host_helpers: BTreeMap<ModuleId, BTreeSet<String>>,
}

fn fn_names_map(analysis: &AnalyzedModule) -> FxHashMap<DefId, String> {
    analysis
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((
                item.def_id,
                analysis.interner.resolve(function.name).to_owned(),
            )),
            _ => None,
        })
        .collect()
}

fn compute_package_float_demands_with_trace(
    program: &AnalyzedProgram,
) -> (FxHashMap<ModuleId, PackageFloatDemand>, DemandTrace) {
    let has_package_entry = program.nodes.values().any(|node| {
        node.analysis.hir.entry.is_some()
            || node.analysis.hir.items.iter().any(|item| {
                matches!(&item.kind, HirItemKind::Function(function) if function.test.is_some())
            })
    });
    if !has_package_entry {
        return (
            FxHashMap::default(),
            DemandTrace {
                has_package_entry: false,
                device_demand_edges: BTreeSet::new(),
                host_demand_edges: BTreeSet::new(),
                external_device_helpers: BTreeMap::new(),
                external_host_helpers: BTreeMap::new(),
            },
        );
    }

    let mut device_demand_edges = BTreeSet::new();
    let mut host_demand_edges = BTreeSet::new();

    // Fixed-point 1: cross-module device-context demands (kernels, AIR/graphics roots, `do eligible`).
    let mut device_demands: FxHashMap<ModuleId, FxHashSet<DefId>> = FxHashMap::default();
    loop {
        let mut pending_edges = Vec::new();
        for (module_id, node) in &program.nodes {
            let mut roots = local_device_roots(&node.analysis);
            if let Some(external) = device_demands.get(module_id) {
                roots.extend(external.iter().copied());
            }
            let (_, calls) = helper_demand::demanded_with_imports(&node.analysis.hir, &roots);
            if !calls.is_empty() {
                let local_edges = program.imports.local_edges(module_id);
                let resolved = resolve_import_call_edges(&node.analysis, local_edges, &calls);
                for (provider, export_name) in &resolved {
                    device_demand_edges.insert((
                        module_id.clone(),
                        provider.clone(),
                        export_name.clone(),
                    ));
                }
                pending_edges.extend(resolved);
            }
        }
        if !propagate_module_function_demands(program, pending_edges, &mut device_demands) {
            break;
        }
    }

    // Fixed-point 2: cross-module host-context demands (entry outside `do eligible`, constants,
    // tests, non-kernel methods), tracked independently so dual-called imported helpers retain
    // host widening.
    let mut host_demands: FxHashMap<ModuleId, FxHashSet<DefId>> = FxHashMap::default();
    loop {
        let mut pending_edges = Vec::new();
        for (module_id, node) in &program.nodes {
            let own_roots = local_device_roots(&node.analysis);
            let empty = FxHashSet::default();
            let external_host = host_demands.get(module_id).unwrap_or(&empty);
            let (_, calls) = device_helper_specialize::host_demanded_with_imports(
                &node.analysis.hir,
                &own_roots,
                external_host,
            );
            if !calls.is_empty() {
                let local_edges = program.imports.local_edges(module_id);
                let resolved = resolve_import_call_edges(&node.analysis, local_edges, &calls);
                for (provider, export_name) in &resolved {
                    host_demand_edges.insert((
                        module_id.clone(),
                        provider.clone(),
                        export_name.clone(),
                    ));
                }
                pending_edges.extend(resolved);
            }
        }
        if !propagate_module_function_demands(program, pending_edges, &mut host_demands) {
            break;
        }
    }

    let mut demands = FxHashMap::default();
    let mut external_device_helper_names = BTreeMap::new();
    let mut external_host_helper_names = BTreeMap::new();
    for (module_id, node) in &program.nodes {
        let own_roots = local_device_roots(&node.analysis);
        let kernel_defs: FxHashSet<DefId> = node
            .analysis
            .hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Function(function) if function.is_kernel => Some(item.def_id),
                _ => None,
            })
            .collect();
        let names = fn_names_map(&node.analysis);
        let external_device_helpers: FxHashSet<DefId> = device_demands
            .remove(module_id)
            .unwrap_or_default()
            .into_iter()
            .filter(|id| !own_roots.contains(id) && !kernel_defs.contains(id))
            .collect();
        let external_host_roots: FxHashSet<DefId> = host_demands
            .remove(module_id)
            .unwrap_or_default()
            .into_iter()
            .filter(|id| !own_roots.contains(id) && !kernel_defs.contains(id))
            .collect();
        let dev_names: BTreeSet<String> = external_device_helpers
            .iter()
            .filter_map(|id| names.get(id).cloned())
            .collect();
        if !dev_names.is_empty() {
            external_device_helper_names.insert(module_id.clone(), dev_names);
        }
        let host_names: BTreeSet<String> = external_host_roots
            .iter()
            .filter_map(|id| names.get(id).cloned())
            .collect();
        if !host_names.is_empty() {
            external_host_helper_names.insert(module_id.clone(), host_names);
        }
        demands.insert(
            module_id.clone(),
            PackageFloatDemand {
                external_device_roots: FxHashSet::default(),
                external_device_helpers,
                external_host_roots,
                force_clone_seeds: FxHashSet::default(),
                preserve_entryless_helpers: false,
            },
        );
    }
    (
        demands,
        DemandTrace {
            has_package_entry,
            device_demand_edges,
            host_demand_edges,
            external_device_helpers: external_device_helper_names,
            external_host_helpers: external_host_helper_names,
        },
    )
}

/// Find local functions in `analysis` that call an imported function already cloned in a provider.
fn collect_cloned_import_caller_seeds(
    analysis: &AnalyzedModule,
    local_edges: &[(String, ModuleId)],
    cloned_exports: &FxHashMap<(ModuleId, String), String>,
) -> FxHashSet<DefId> {
    if cloned_exports.is_empty() {
        return FxHashSet::default();
    }
    let mut namespace_targets: FxHashMap<(DefId, Symbol), ()> = FxHashMap::default();
    let mut selective_targets: FxHashSet<DefId> = FxHashSet::default();
    let interner = &analysis.interner;
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = interner.resolve(import.path);
        for binding in &import.items {
            let target = if import.selective {
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| edge_binding == import_path)
                    .map(|(_, target)| target)
            } else {
                let local_name = interner.resolve(binding.alias.unwrap_or(binding.name));
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| {
                        edge_binding == local_name || edge_binding == import_path
                    })
                    .map(|(_, target)| target)
            };
            let Some(target) = target else {
                continue;
            };
            if import.selective {
                let name = interner.resolve(binding.name).to_owned();
                if cloned_exports.contains_key(&(target.clone(), name)) {
                    selective_targets.insert(binding.def_id);
                }
            } else {
                for (provider_id, orig_name) in cloned_exports.keys() {
                    if provider_id == target
                        && let Some(sym) = interner.lookup(orig_name)
                    {
                        namespace_targets.insert((binding.def_id, sym), ());
                    }
                }
            }
        }
    }
    if namespace_targets.is_empty() && selective_targets.is_empty() {
        return FxHashSet::default();
    }

    struct Scan<'a> {
        namespace_targets: &'a FxHashMap<(DefId, Symbol), ()>,
        selective_targets: &'a FxHashSet<DefId>,
        found: bool,
    }
    impl HirVisitor for Scan<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            match &expr.kind {
                HirExpressionKind::MethodCall(receiver, member, _, _, _) => {
                    if let HirExpressionKind::Path(id) = receiver.kind
                        && self.namespace_targets.contains_key(&(id, *member))
                    {
                        self.found = true;
                        return;
                    }
                }
                HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
                    HirExpressionKind::Field(receiver, member) => {
                        if let HirExpressionKind::Path(id) = receiver.kind
                            && self.namespace_targets.contains_key(&(id, *member))
                        {
                            self.found = true;
                            return;
                        }
                    }
                    HirExpressionKind::Path(id) => {
                        if self.selective_targets.contains(id) {
                            self.found = true;
                            return;
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut seeds = FxHashSet::default();
    for item in &analysis.hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let Some(body) = &function.body else {
            continue;
        };
        let mut scan = Scan {
            namespace_targets: &namespace_targets,
            selective_targets: &selective_targets,
            found: false,
        };
        scan.visit_block(body);
        if scan.found {
            seeds.insert(item.def_id);
        }
    }
    seeds
}

/// Record newly synthesized exported device clones for downstream importers and mirror their
/// `file_interface.exports` entries.
fn record_cloned_exports(
    module_id: &ModuleId,
    node: &mut AnalyzedProgramNode,
    clones: &[(DefId, DefId)],
    external_device_helpers: &FxHashSet<DefId>,
    cloned_exports: &mut FxHashMap<(ModuleId, String), String>,
) -> Vec<QualifiedCloneRecord> {
    if clones.is_empty() {
        return Vec::new();
    }
    let fn_names = fn_names_map(&node.analysis);
    let mut records = Vec::new();
    for &(orig_id, dev_id) in clones {
        let Some(orig_name) = fn_names.get(&orig_id) else {
            continue;
        };
        let Some(dev_name) = fn_names.get(&dev_id) else {
            continue;
        };
        let exported_for_importers = external_device_helpers.contains(&orig_id);
        if exported_for_importers {
            cloned_exports.insert((module_id.clone(), orig_name.clone()), dev_name.clone());
            if let Some(mut export) = node.file_interface.exports.get(orig_name).cloned() {
                export.name.clone_from(dev_name);
                node.file_interface.exports.insert(dev_name.clone(), export);
            }
        }
        records.push(QualifiedCloneRecord {
            orig_name: orig_name.clone(),
            clone_name: dev_name.clone(),
            exported_for_importers,
        });
    }
    records.sort();
    records.dedup();
    records
}

/// Retarget cross-module device-context calls in `node` to provider `<name>__device` clones,
/// extending selective imports and caller `namespace_exports` as needed.
fn retarget_cross_module_device_calls(
    node: &mut AnalyzedProgramNode,
    local_edges: &[(String, ModuleId)],
    cloned_exports: &FxHashMap<(ModuleId, String), String>,
    device_callables: &FxHashSet<DefId>,
) -> Vec<QualifiedCallRewrite> {
    if cloned_exports.is_empty() {
        return Vec::new();
    }

    let mut namespace_plans: FxHashMap<(DefId, Symbol), (String, String, Symbol, String)> =
        FxHashMap::default();
    let mut selective_plans: FxHashMap<DefId, (String, String, String)> = FxHashMap::default();

    for item in &node.analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = node.analysis.interner.resolve(import.path).to_owned();
        for binding in &import.items {
            let local_name = node
                .analysis
                .interner
                .resolve(binding.alias.unwrap_or(binding.name))
                .to_owned();
            let target = if import.selective {
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| edge_binding == &import_path)
                    .map(|(_, target)| target)
            } else {
                local_edges
                    .iter()
                    .find(|(edge_binding, _)| {
                        edge_binding == &local_name || edge_binding == &import_path
                    })
                    .map(|(_, target)| target)
            };
            let Some(target) = target else {
                continue;
            };
            if import.selective {
                let orig_name = node.analysis.interner.resolve(binding.name).to_owned();
                if let Some(clone_name) = cloned_exports.get(&(target.clone(), orig_name.clone())) {
                    selective_plans.insert(
                        binding.def_id,
                        (import_path.clone(), orig_name, clone_name.clone()),
                    );
                }
            } else {
                for ((provider_id, orig_name), clone_name) in cloned_exports {
                    if provider_id == target
                        && let Some(orig_sym) = node.analysis.interner.lookup(orig_name)
                    {
                        let clone_sym = node.analysis.interner.intern(clone_name);
                        namespace_plans.insert(
                            (binding.def_id, orig_sym),
                            (
                                local_name.clone(),
                                orig_name.clone(),
                                clone_sym,
                                clone_name.clone(),
                            ),
                        );
                    }
                }
            }
        }
    }

    if namespace_plans.is_empty() && selective_plans.is_empty() {
        return Vec::new();
    }

    // Lazily materialize selective import items only when at least one active call site uses them.
    let mut selective_def_map: FxHashMap<DefId, DefId> = FxHashMap::default();
    let mut used_exports: Vec<(String, String, String)> = Vec::new();
    let mut next_def_id = next_local_def_id(&node.analysis);

    struct CrossModuleRetarget<'a> {
        active: bool,
        namespace_plans: &'a FxHashMap<(DefId, Symbol), (String, String, Symbol, String)>,
        selective_plans: &'a FxHashMap<DefId, (String, String, String)>,
        selective_def_map: &'a mut FxHashMap<DefId, DefId>,
        pending_selective_adds: Vec<(DefId, String, DefId)>,
        used_exports: &'a mut Vec<(String, String, String)>,
        next_def_id: &'a mut u32,
        rewrote_any: bool,
    }

    impl CrossModuleRetarget<'_> {
        fn ensure_selective_def(&mut self, orig_def: DefId, clone_name: &str) -> DefId {
            if let Some(&existing) = self.selective_def_map.get(&orig_def) {
                return existing;
            }
            let allocated = DefId(*self.next_def_id);
            *self.next_def_id = self.next_def_id.saturating_add(1);
            self.selective_def_map.insert(orig_def, allocated);
            self.pending_selective_adds
                .push((orig_def, clone_name.to_owned(), allocated));
            allocated
        }
    }

    impl HirVisitorMut for CrossModuleRetarget<'_> {
        fn visit_block_mut(&mut self, block: &mut HirBlock) {
            let before = self.active;
            if block
                .breakable
                .is_some_and(radix_module::hir::HirBreakableKind::is_eligibility_region)
            {
                self.active = true;
            }
            walk_block_mut(self, block);
            self.active = before;
        }

        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            match &mut expr.kind {
                HirExpressionKind::MethodCall(receiver, member, _, _, _) => {
                    if self.active
                        && let HirExpressionKind::Path(import_def) = receiver.kind
                        && let Some((binding, orig_name, clone_sym, clone_name)) =
                            self.namespace_plans.get(&(import_def, *member))
                    {
                        *member = *clone_sym;
                        self.used_exports.push((
                            binding.clone(),
                            orig_name.clone(),
                            clone_name.clone(),
                        ));
                        self.rewrote_any = true;
                    }
                    walk_expr_mut(self, expr);
                }
                HirExpressionKind::Call(callee, _, _, _) => {
                    if self.active {
                        match &mut callee.kind {
                            HirExpressionKind::Field(receiver, member) => {
                                if let HirExpressionKind::Path(import_def) = receiver.kind
                                    && let Some((binding, orig_name, clone_sym, clone_name)) =
                                        self.namespace_plans.get(&(import_def, *member))
                                {
                                    *member = *clone_sym;
                                    self.used_exports.push((
                                        binding.clone(),
                                        orig_name.clone(),
                                        clone_name.clone(),
                                    ));
                                    self.rewrote_any = true;
                                }
                            }
                            HirExpressionKind::Path(callee_def) => {
                                if let Some((binding, orig_name, clone_name)) =
                                    self.selective_plans.get(callee_def)
                                {
                                    let new_def =
                                        self.ensure_selective_def(*callee_def, clone_name);
                                    *callee_def = new_def;
                                    self.used_exports.push((
                                        binding.clone(),
                                        orig_name.clone(),
                                        clone_name.clone(),
                                    ));
                                    self.rewrote_any = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    walk_expr_mut(self, expr);
                }
                _ => walk_expr_mut(self, expr),
            }
        }
    }

    let mut retarget = CrossModuleRetarget {
        active: false,
        namespace_plans: &namespace_plans,
        selective_plans: &selective_plans,
        selective_def_map: &mut selective_def_map,
        pending_selective_adds: Vec::new(),
        used_exports: &mut used_exports,
        next_def_id: &mut next_def_id,
        rewrote_any: false,
    };

    for item in &mut node.analysis.hir.items {
        match &mut item.kind {
            HirItemKind::Function(function) => {
                let Some(body) = &mut function.body else {
                    continue;
                };
                retarget.active = device_callables.contains(&item.def_id);
                retarget.visit_block_mut(body);
            }
            HirItemKind::Struct(strukt) => {
                for method in &mut strukt.methods {
                    let Some(body) = &mut method.func.body else {
                        continue;
                    };
                    retarget.active = method.func.is_kernel;
                    retarget.visit_block_mut(body);
                }
            }
            HirItemKind::Constant(konst) => {
                retarget.active = false;
                retarget.visit_expr_mut(&mut konst.value);
            }
            _ => {}
        }
    }
    if let Some(entry) = &mut node.analysis.hir.entry {
        retarget.active = false;
        retarget.visit_block_mut(entry);
    }

    let pending_adds = retarget.pending_selective_adds;
    let rewrote_any = retarget.rewrote_any;

    for (orig_def, clone_name, new_def) in pending_adds {
        let clone_sym = node.analysis.interner.intern(&clone_name);
        for item in &mut node.analysis.hir.items {
            let HirItemKind::Import(import) = &mut item.kind else {
                continue;
            };
            if import.selective
                && import.items.iter().any(|entry| entry.def_id == orig_def)
                && !import.items.iter().any(|entry| entry.def_id == new_def)
            {
                import.items.push(HirImportItem {
                    name: clone_sym,
                    alias: None,
                    def_id: new_def,
                });
                break;
            }
        }
        if let Some(mut lib_item) = node.analysis.libraries.items.get(&orig_def).cloned() {
            lib_item.def_id = new_def;
            lib_item.exported_name = clone_name;
            node.analysis.libraries.items.insert(new_def, lib_item);
        }
    }

    let mut rewrites = BTreeSet::new();
    for (binding, orig_name, clone_name) in used_exports {
        if let Some(exports) = node.namespace_exports.get_mut(&binding)
            && let Some(&tier) = exports.get(&orig_name)
        {
            exports.insert(clone_name.clone(), tier);
        }
        rewrites.insert(QualifiedCallRewrite {
            binding,
            orig_export: orig_name,
            clone_export: clone_name,
        });
    }

    if rewrote_any {
        node.analysis.function_facts = radix_module::semantic::analyze_function_facts(
            &node.analysis.hir,
            &node.analysis.types,
        );
    }
    rewrites.into_iter().collect()
}

fn next_local_def_id(analysis: &AnalyzedModule) -> u32 {
    struct Scan(u32);
    impl Scan {
        fn note(&mut self, id: DefId) {
            if id.0 < CLOSURE_LIFT_DEF_ID_BASE {
                self.0 = self.0.max(id.0);
            }
        }
    }
    impl HirVisitor for Scan {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.note(def_id);
        }
    }
    let mut scan = Scan(USER_DEF_ID_BASE);
    scan.visit_program(&analysis.hir);
    for item in &analysis.hir.items {
        scan.note(item.def_id);
        if let HirItemKind::Import(import) = &item.kind {
            for entry in &import.items {
                scan.note(entry.def_id);
            }
        }
    }
    for &id in analysis.kernel_eligibility.functions.keys() {
        scan.note(id);
    }
    scan.0.saturating_add(1)
}

/// Collect read-only caller-driven device demand facts without mutating `program`.
#[must_use]
pub fn collect_readonly_device_demand_report(
    program: &AnalyzedProgram,
) -> QualificationDeviceReport {
    let mut module_demands = BTreeMap::new();
    for (module_id, node) in &program.nodes {
        let local_edges = program.imports.local_edges(module_id);
        module_demands.insert(
            module_id.clone(),
            collect_module_caller_demand(&node.analysis, local_edges),
        );
    }
    let (_, trace) = compute_package_float_demands_with_trace(program);
    QualificationDeviceReport {
        has_package_entry: trace.has_package_entry,
        device_demand_edges: trace.device_demand_edges,
        host_demand_edges: trace.host_demand_edges,
        external_device_helpers: trace.external_device_helpers,
        external_host_helpers: trace.external_host_helpers,
        module_clones: BTreeMap::new(),
        call_rewrites: BTreeMap::new(),
        force_clone_seeds: BTreeMap::new(),
        refusals: Vec::new(),
        module_demands,
    }
}

/// Qualify every package node and return the recorded caller-driven device demand report
/// alongside the qualification outcome.
///
/// The report is populated with demand edges, synthesized clone identities, applied cross-module
/// call rewrites, and refusal summaries even when qualification fails.
///
/// # Errors
///
/// Returns the same accumulated qualification diagnostics as [`qualify_program`].
pub fn qualify_program_with_report(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> (QualificationDeviceReport, Result<(), Vec<Diagnostic>>) {
    #[cfg_attr(not(feature = "mir-clif"), allow(unused_mut))]
    let mut config = config.clone().with_cross_module_numeric_specialize_policy(
        package_numeric_specialize_policy(config.target),
    );
    #[cfg(feature = "mir-clif")]
    {
        config = config.with_defer_imported_praefixum();
    }
    let config = &config;
    let mut module_demands = BTreeMap::new();
    for (module_id, node) in &program.nodes {
        let local_edges = program.imports.local_edges(module_id);
        module_demands.insert(
            module_id.clone(),
            collect_module_caller_demand(&node.analysis, local_edges),
        );
    }
    let (mut package_demands, trace) = compute_package_float_demands_with_trace(program);
    let mut report = QualificationDeviceReport {
        has_package_entry: trace.has_package_entry,
        device_demand_edges: trace.device_demand_edges,
        host_demand_edges: trace.host_demand_edges,
        external_device_helpers: trace.external_device_helpers,
        external_host_helpers: trace.external_host_helpers,
        module_clones: BTreeMap::new(),
        call_rewrites: BTreeMap::new(),
        force_clone_seeds: BTreeMap::new(),
        refusals: Vec::new(),
        module_demands,
    };
    let order = dependency_order(program);
    let mut cloned_exports: FxHashMap<(ModuleId, String), String> = FxHashMap::default();
    let mut diagnostics = Vec::new();

    for module_id in order {
        let local_edges = program.imports.local_edges(&module_id).to_vec();
        let Some(node) = program.nodes.get_mut(&module_id) else {
            continue;
        };
        let mut demand = package_demands
            .remove(&module_id)
            .unwrap_or_else(PackageFloatDemand::standalone);
        if !cloned_exports.is_empty() && !radix_module::driver::keeps_authored_form(config.target) {
            demand.force_clone_seeds =
                collect_cloned_import_caller_seeds(&node.analysis, &local_edges, &cloned_exports);
            if !demand.force_clone_seeds.is_empty() {
                let names = fn_names_map(&node.analysis);
                let seed_names: BTreeSet<String> = demand
                    .force_clone_seeds
                    .iter()
                    .filter_map(|id| names.get(id).cloned())
                    .collect();
                if !seed_names.is_empty() {
                    report
                        .force_clone_seeds
                        .insert(module_id.clone(), seed_names);
                }
            }
        }
        let name = node.path.display().to_string();
        let node_config = node_qualify_config(
            config,
            node.locale_pack.as_ref(),
            program.locale_pack.as_ref(),
        );
        match qualify_for_target_with_demand(&mut node.analysis, &node_config, &name, "", &demand) {
            Ok(spec) => {
                if !radix_module::driver::keeps_authored_form(config.target) {
                    let clones = record_cloned_exports(
                        &module_id,
                        node,
                        &spec.clones,
                        &demand.external_device_helpers,
                        &mut cloned_exports,
                    );
                    if !clones.is_empty() {
                        report.module_clones.insert(module_id.clone(), clones);
                    }
                    let rewrites = retarget_cross_module_device_calls(
                        node,
                        &local_edges,
                        &cloned_exports,
                        &spec.device_callables,
                    );
                    if !rewrites.is_empty() {
                        report.call_rewrites.insert(module_id.clone(), rewrites);
                    }
                }
            }
            Err(errors) => {
                report
                    .refusals
                    .extend(errors.iter().map(QualifiedRefusal::from_diagnostic));
                diagnostics.extend(errors);
            }
        }
    }
    if diagnostics.iter().any(Diagnostic::is_error) {
        return (report, Err(diagnostics));
    }
    program.diagnostics.extend(diagnostics);
    #[cfg(feature = "mir-clif")]
    if let Err(errors) = evaluate_deferred_sites(program, config, false) {
        report
            .refusals
            .extend(errors.iter().map(QualifiedRefusal::from_diagnostic));
        return (report, Err(errors));
    }
    (report, Ok(()))
}

pub fn qualify_program(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> Result<(), Vec<Diagnostic>> {
    qualify_program_with_report(program, config).1
}

/// Derive a module-local qualification config carrying the reader resolved for
/// `node`, falling back to the package reader and then to `config`.
fn node_qualify_config(
    config: &Config,
    node_locale_pack: Option<&radix_module::locale::LocalePack>,
    program_locale_pack: Option<&radix_module::locale::LocalePack>,
) -> Config {
    match node_locale_pack.or(program_locale_pack) {
        Some(reader) => config.clone().with_resolved_locale_pack(reader.clone()),
        None => config.clone(),
    }
}

/// Evaluate compile-time initializers in an analyzed package for canonical HIR or executable emission.
///
/// The graph must have passed semantic analysis. On error, discard it rather than emit
/// partially evaluated nodes. Target-neutral canonical HIR and all external emitter targets
/// run this pass uniformly; Faber re-emission (`Target::HirFaber`) preserves authored bodies.
/// Builds without `mir-clif` have no JIT backend and remain a deterministic no-op.
#[cfg(feature = "mir-clif")]
pub fn evaluate_emitter_initializers(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> Result<(), Vec<Diagnostic>> {
    evaluate_deferred_sites(program, config, true)
}

/// DFS postorder over local edges, visiting map roots and recorded successors deterministically.
///
/// Analysis must already have rejected import cycles; the seen set prevents repeated visits but
/// does not diagnose cycles or make their ordering topological. Missing graph nodes can appear in
/// the result and are skipped by the evaluation pass.
fn dependency_order(program: &AnalyzedProgram) -> Vec<crate::analyze::ModuleId> {
    // Append after successors so a deferred importer sees dependencies' installed replacements.
    // The seen set also bounds traversal on a malformed cycle, without certifying its ordering.
    fn visit(
        program: &AnalyzedProgram,
        id: &crate::analyze::ModuleId,
        seen: &mut std::collections::BTreeSet<crate::analyze::ModuleId>,
        order: &mut Vec<crate::analyze::ModuleId>,
    ) {
        if !seen.insert(id.clone()) {
            return;
        }
        for successor in program.imports.local_successors(id) {
            visit(program, successor, seen, order);
        }
        order.push(id.clone());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut order = Vec::new();
    for id in program.nodes.keys() {
        visit(program, id, &mut seen, &mut order);
    }
    order
}

/// Evaluate deferred modules against the latest installed dependency analyses.
///
/// A module is cloned so a failed evaluation cannot install its partial rewrites. Successful
/// modules are committed immediately for later importers; this is not a package-wide transaction.
/// A failed module contributes diagnostics but does not stop unrelated later modules. One library
/// cache is reused across the pass; it can read library sources through the package resolver.
/// Faber re-emission (`Target::HirFaber`) returns before allocating that cache or walking
/// dependencies; canonical HIR (`Target::HirFhir`) evaluates uniformly across all HIR targets.
#[cfg(feature = "mir-clif")]
fn evaluate_deferred_sites(
    program: &mut AnalyzedProgram,
    config: &Config,
    evaluate_authored: bool,
) -> Result<(), Vec<Diagnostic>> {
    if !evaluate_authored && config.target == radix_module::codegen::Target::HirFaber {
        return Ok(());
    }
    let mut library_cache = crate::library::LibraryInterfaceCache::with_config(config);
    let program_locale_pack = program.locale_pack.clone();
    let mut diagnostics = Vec::new();
    for id in dependency_order(program) {
        let Some(node) = program.nodes.get(&id) else {
            continue;
        };
        if !crate::analyze::holds_deferred_praefixum(&node.analysis) {
            continue;
        }
        let path = node.path.clone();
        let node_config = node_qualify_config(
            config,
            node.locale_pack.as_ref(),
            program_locale_pack.as_ref(),
        );
        // Release the node borrow before linking against the entire graph. Only a fully evaluated
        // clone replaces this node; other successfully evaluated dependencies remain available.
        let mut analysis = node.analysis.clone();
        let evaluated = crate::mir::praefixum_link::evaluate_deferred_module(
            &crate::mir::praefixum_link::DeferredLink {
                spec: &program.spec,
                imports: &program.imports,
                nodes: &program.nodes,
                config: &node_config,
                library_resolver: &program.library_resolver,
            },
            &id,
            &mut analysis,
            &path,
            "",
            &mut library_cache,
        );
        match evaluated {
            Ok(()) => {
                if let Some(node) = program.nodes.get_mut(&id) {
                    node.analysis = analysis;
                }
            }
            Err(errors) => diagnostics.extend(errors),
        }
    }
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

#[cfg(test)]
#[path = "qualify_test.rs"]
mod tests;

#[cfg(test)]
#[path = "qualify_locale_test.rs"]
mod locale_tests;
