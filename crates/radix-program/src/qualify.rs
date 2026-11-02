//! Apply target-dependent qualification to coherent analyzed package modules.
//!
//! Analysis and FHIR loading can retain authored float expressions and unevaluated compile-time
//! sites. `qualify_program` applies the module driver's target-native import checks, float folding,
//! and local compile-time evaluation, then, with the `runner` feature, resolves deferred imported
//! sites over linked MIR. Parsing, typechecking, and artifact emission belong elsewhere.
//!
//! The input HIR must retain its matching arenas, resolver, and analysis side tables; local graph
//! edges must describe the same nodes. Successful qualification is a prerequisite for emission, not
//! proof that a backend supports the resulting program. Source-preserving targets follow the module
//! driver's no-fold/no-evaluation policy. Contract-environment checks are separate helpers used by
//! execution and artifact consumers.
//!
//! Diagnostics accumulate across modules and must stop codegen. Mutation is not transactional:
//! per-unit changes and successful deferred evaluations can survive another module's failure.
//! Qualification can lower and interpret compile-time sites and load library analysis through the
//! package resolver, but does not emit files, invoke target toolchains, or launch the entry program.

use crate::analyze::AnalyzedProgram;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, qualify_for_target};

/// Enforce annotated contract environments before a package executes or emits
/// an executable artifact. Source analysis, FHIR preservation and inspection
/// keep their existing target-neutral qualification path.
///
/// # Errors
/// Returns a named mismatch for every unit requiring another environment, attributed to its path.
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
/// target spelling, carried by the diagnostics.
///
/// # Errors
/// Returns a named mismatch for every unit requiring a contract environment, attributed to its
/// path. No program state is changed; unannotated packages return `Ok(())`.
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

/// Qualify every unit of a package in the neutral form for the build
/// target in `config`.
///
/// Visits nodes in map order, applying `qualify_for_target` with each node's path and empty source
/// text. Thus diagnostics have no source excerpt even when the caller started from source files.
/// The module driver checks target-native imports, folds eligible literal float expressions unless
/// `config.keep_authored_constants` is set, and evaluates local compile-time sites. FHIR preserves
/// the neutral form; Faber re-emission checks imports but preserves authored constants.
///
/// With the `runner` feature, imported sites are deferred during that first pass. Only if every
/// module qualifies does a second pass evaluate them, dependencies first, over the linked import
/// closure. Without that feature, the supplied configuration controls per-unit deferral and no
/// package-wide evaluation pass runs. Callers must supply a consistent, already-analyzed graph;
/// this function does not rebuild export interfaces or perform typechecking.
///
/// # Errors
///
/// Returns accumulated per-unit refusals or deferred-evaluation failures. Changes already applied
/// are not rolled back, so callers must discard or otherwise withhold the package from codegen on
/// `Err`. A package with no nodes succeeds. Success does not assert target feature availability or
/// backend construct support.
pub fn qualify_program(
    program: &mut AnalyzedProgram,
    config: &Config,
) -> Result<(), Vec<Diagnostic>> {
    #[cfg(feature = "runner")]
    let config = &config.clone().with_defer_imported_praefixum();
    let mut diagnostics = Vec::new();
    for node in program.nodes.values_mut() {
        let name = node.path.display().to_string();
        if let Err(errors) = qualify_for_target(&mut node.analysis, config, &name, "") {
            diagnostics.extend(errors);
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    #[cfg(feature = "runner")]
    evaluate_deferred_sites(program, config)?;
    Ok(())
}

/// DFS postorder over local edges, visiting map roots and recorded successors deterministically.
///
/// Analysis must already have rejected import cycles; the seen set prevents repeated visits but
/// does not diagnose cycles or make their ordering topological. Missing graph nodes can appear in
/// the result and are skipped by the evaluation pass.
#[cfg(feature = "runner")]
fn dependency_order(program: &AnalyzedProgram) -> Vec<crate::analyze::ModuleId> {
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
#[cfg(feature = "runner")]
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
