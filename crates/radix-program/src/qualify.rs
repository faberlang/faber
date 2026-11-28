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

use crate::analyze::AnalyzedProgram;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, qualify_for_target};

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

/// Refuse annotated contract environments at an artifact builder that cannot
/// honor any contract target: the package Wasm, LLVM and Rust graph builders
/// sit below target dispatch and own no target choice of their own, so they
/// never spell a concrete build target here. `consumer` is the builder's
/// target spelling, carried by the diagnostics rather than parsed as a `Target`. The analyses
/// must already have passed semantic marker/profile validation. This helper does no I/O.
///
/// # Errors
/// Returns one `PKG001` / `contract_target_mismatch` per annotated unit, in node-map order,
/// preserving the selected class span and attributing it to that unit's path. No program state
/// is changed; unannotated packages return `Ok(())`.
pub(crate) fn forbid_contract_environments(
    program: &AnalyzedProgram,
    consumer: &str,
) -> Result<(), Vec<Diagnostic>> {
    let diagnostics: Vec<_> = program
        .nodes
        .values()
        .filter_map(|node| {
            radix_module::driver::forbid_contract_environment(&node.analysis, consumer)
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

pub fn qualify_program(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> Result<(), Vec<Diagnostic>> {
    let mut config = config.clone().with_cross_module_numeric_specialize_policy(
        package_numeric_specialize_policy(config.target),
    );
    #[cfg(feature = "mir-clif")]
    {
        config = config.with_defer_imported_praefixum();
    }
    let config = &config;
    let mut diagnostics = Vec::new();
    for node in program.nodes.values_mut() {
        let name = node.path.display().to_string();
        if let Err(errors) = qualify_for_target(&mut node.analysis, config, &name, "") {
            diagnostics.extend(errors);
        }
    }
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    program.diagnostics.extend(diagnostics);
    #[cfg(feature = "mir-clif")]
    evaluate_deferred_sites(program, config)?;
    Ok(())
}

/// DFS postorder over local edges, visiting map roots and recorded successors deterministically.
///
/// Analysis must already have rejected import cycles; the seen set prevents repeated visits but
/// does not diagnose cycles or make their ordering topological. Missing graph nodes can appear in
/// the result and are skipped by the evaluation pass.
#[cfg(feature = "mir-clif")]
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
/// Authored-form targets return before allocating that cache or walking dependencies.
#[cfg(feature = "mir-clif")]
fn evaluate_deferred_sites(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> Result<(), Vec<Diagnostic>> {
    if radix_module::driver::keeps_authored_form(config.target) {
        return Ok(());
    }
    let mut library_cache = crate::library::LibraryInterfaceCache::with_config(config);
    let mut diagnostics = Vec::new();
    for id in dependency_order(program) {
        let Some(node) = program.nodes.get(&id) else {
            continue;
        };
        if !crate::analyze::holds_deferred_praefixum(&node.analysis) {
            continue;
        }
        let path = node.path.clone();
        // Release the node borrow before linking against the entire graph. Only a fully evaluated
        // clone replaces this node; other successfully evaluated dependencies remain available.
        let mut analysis = node.analysis.clone();
        let evaluated = crate::mir::praefixum_link::evaluate_deferred_module(
            &crate::mir::praefixum_link::DeferredLink {
                spec: &program.spec,
                imports: &program.imports,
                nodes: &program.nodes,
                config,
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
