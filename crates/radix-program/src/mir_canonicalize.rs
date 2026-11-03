//! Convert unambiguous definition calls to direct MIR function calls before package emission.
//!
//! Input is a `LoweredMirUnit` with a validated program/context and matching lowering sidecars.
//! The program's own source-to-function relation selects replacements; no name resolution or
//! library loading occurs. Only ordinary call statements with empty type arguments are eligible.
//! Ambiguous sources, terminator calls, and nested callee positions remain for later consumers.
//!
//! This file is separate from `mir` so target-only emission can normalize a lowered unit without
//! depending on runner or FMIR routes. The package MIR driver uses it after merging; the LLVM
//! package builder also uses it on its lowered entry unit. In either case identities must already
//! belong to that input program, whether or not it contains a merged package.
//!
//! Mutation consumes the old proof, synchronizes closure-environment metadata from the sidecar,
//! and revalidates before returning a carrier. Failures return MIR-phase package diagnostics and
//! no token. No files are read or written, no diagnostics printed, and no target tools launched.

use radix_mir::{MirCallee, MirStatementKind};
use radix_mir_lower::lower::LoweredMirUnit;
use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Resolve statement `Call` definition edges with no type arguments and exactly one source match.
///
/// `type_args` must be empty for a rewrite. Missing sources, duplicate sources, type-argument
/// calls, `TryCall` terminators, and calls nested inside intrinsic payloads remain untouched;
/// later consumers decide whether those remaining shapes are supported. Functions with no
/// source ID cannot be candidates. Function IDs and source mappings must already use the input
/// program's namespace; this pass neither allocates IDs nor changes signatures, arguments, or
/// destinations.
///
/// Replaces the validation context's closure-environment rows with the lowering carrier's rows
/// before revalidation, so the returned token covers both the rewritten calls and that metadata.
/// All other lowering sidecars are preserved. Revalidation still runs when no calls change, since
/// synchronizing the closure rows can itself change validation input. `diagnostic_path` is a label,
/// not an input file; retained spans are not rebased to that path or given source excerpts.
///
/// # Errors
/// Returns revalidation failures as `PKG001` diagnostics with MIR phase, span, and nonempty issue
/// identifiers preserved. Leaving an edge unchanged adds no separate resolution diagnostic.
/// Failure consumes the input unit; it does not return an old validation token.
pub(crate) fn canonicalize_direct_definition_callees(
    mut lowered: LoweredMirUnit<'_>,
    diagnostic_path: impl AsRef<Path>,
) -> Result<LoweredMirUnit<'_>, Vec<Diagnostic>> {
    let diagnostic_path = diagnostic_path.as_ref();
    let mut direct_sources = HashMap::new();
    let mut ambiguous = HashSet::new();
    for function in &lowered.validated.program().functions {
        let Some(source) = function.source else {
            continue;
        };
        if ambiguous.contains(&source) {
            continue;
        }
        // A monomorphized source may own several bodies. Once ambiguous, it must stay excluded
        // even if a third body with the same source appears later in vector order.
        if direct_sources.insert(source, function.id).is_some() {
            direct_sources.remove(&source);
            ambiguous.insert(source);
        }
    }

    // Mutation gives up the old proof; the only exit with a unit rebuilds it below.
    let (mut program, mut context) = lowered.validated.into_parts();
    for function in &mut program.functions {
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                let MirStatementKind::Call { callee, .. } = &mut statement.kind else {
                    continue;
                };
                let MirCallee::Definition { source, type_args } = callee else {
                    continue;
                };
                if !type_args.is_empty() {
                    continue;
                }
                if let Some(id) = direct_sources.get(source) {
                    *callee = MirCallee::Function(*id);
                }
            }
        }
    }

    // The lowering sidecar is authoritative after package merging; stale context rows could
    // otherwise describe capture identities from an earlier per-module program.
    context.closure_environments.clear();
    for environment in &lowered.closure_environments {
        context
            .closure_environments
            .insert(environment.id, environment.clone());
    }
    lowered.validated = radix_mir::ValidatedMir::new(program, context).map_err(|errors| {
        errors
            .into_iter()
            .map(|error| {
                let diagnostic = crate::package_diagnostic_error(error.message)
                    .with_file(diagnostic_path.display().to_string())
                    .with_phase(DiagnosticPhase::Mir)
                    .with_span(error.span);
                if error.issue.is_empty() {
                    diagnostic
                } else {
                    diagnostic.with_arg("issue", error.issue)
                }
            })
            .collect::<Vec<_>>()
    })?;
    Ok(lowered)
}
