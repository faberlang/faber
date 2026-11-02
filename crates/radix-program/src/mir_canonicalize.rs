//! Direct-call normalization at the package MIR boundary.
//!
//! Consumes a lowered unit whose program and validation context already agree, replaces eligible
//! statement-level definition calls with program-local function IDs, and rebuilds `ValidatedMir`.
//! Source IDs shared by multiple functions are deliberately not resolved. This is not generic
//! instantiation, call-graph discovery, or a rewrite of every nested/terminator call shape.
//!
//! Kept outside `mir` so target-only package emission can use the same normalization without
//! depending on runner or FMIR routes. The package driver invokes it after merging units and
//! before its final validation/consumer callback. No files are read or tools launched; validation
//! errors become MIR-phase diagnostics labelled with the caller's path, and no token is returned.

use radix_mir::{MirCallee, MirStatementKind};
use radix_mir_lower::lower::LoweredMirUnit;
use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Resolve untyped statement `Call` definition edges with exactly one source match.
///
/// `type_args` must be empty for a rewrite. Missing sources, duplicate sources, typed calls,
/// `TryCall` terminators, and calls nested inside intrinsic payloads remain untouched; later
/// consumers decide whether those remaining shapes are supported. Function IDs and source
/// mappings must already belong to the merged program.
///
/// Replaces the validation context's closure-environment rows with the lowering carrier's rows
/// before revalidation, so the returned token covers both the rewritten calls and that metadata.
/// All other lowering sidecars are preserved. `diagnostic_path` is a label, not an input file.
///
/// # Errors
/// Returns revalidation failures with MIR phase, span, and nonempty issue identifiers preserved.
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
