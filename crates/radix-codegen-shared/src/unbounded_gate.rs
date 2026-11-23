//! Type-arena admission for unbounded integers before target emission.
//!
//! `numerus<inf>` needs a carrier that cannot silently truncate it to a machine width. This gate
//! scans the complete analyzed `TypeTable`, not HIR reachability, for its `SizedNumeric` entry.
//! The local target list controls exemptions; it is not a test of compiled-in backend availability
//! or a capability query for MIR execution. Type construction owns arena validity.
//!
//! Callers receive `Ok(())` or a named `CodegenError`; the literal helper constructs the same
//! rejection for emitter fallback arms. Neither path mutates types, emits diagnostics directly,
//! performs I/O or launches tools. `radix-module` dispatch and individual emission adapters decide
//! when to apply the gate; actual integer representation belongs to the selected consumer.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{Primitive, Type, TypeId, TypeTable};

const ISSUE: &str = "inf_target_unsupported";

/// Targets exempt from this arena scan: source/artifact preservation and selected carriers.
///
/// This is the gate's local allowlist, not a complete inventory of runtime representations.
/// Haskell has native `Integer`; Swift is admitted only with its explicit Magnus HIR gate.
/// Go is not exempt here, even though the runtime catalog contains Go `inf` rows.
fn target_admits_inf(target: Target) -> bool {
    matches!(
        target,
        Target::HirFaber
            | Target::HirFhir
            | Target::HirRust
            | Target::HirPython
            | Target::HirTypeScript
            | Target::HirHaskell
            | Target::HirSwift
    )
}

/// Construct the unsupported-`inf` error for an emitter's beyond-`u64` literal fallback.
///
/// `target` is a caller-supplied display label, copied verbatim into the message and named
/// diagnostic argument. This function does not inspect a literal or check target support;
/// callers must already have decided to reject it. The issue is `inf_target_unsupported`,
/// shared with [`reject_unbounded_integer`].
#[must_use]
pub fn big_literal_unsupported(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "an integer literal beyond u64 needs the unbounded integer `inf`, which has no bignum \
             carrier on the {target} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", "inf"),
            DiagnosticArg::new("target", target),
        ],
    )
}

/// Reject any unbounded integer entry unless `target` is locally exempt.
///
/// Unused entries count. `Ok(())` means the target is exempt or no
/// `SizedNumeric(Primitive::Numerus, width)` has an unbounded width; it does not prove that
/// the target is available or that any particular integer operation is implemented.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`inf_target_unsupported`) when the complete arena names an
/// unbounded integer and `target` is not on the local admission list. The diagnostic carries
/// `type = inf` and the debug-form target name as well as the issue.
pub fn reject_unbounded_integer(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_inf(target) {
        return Ok(());
    }
    // Admission is by arena, not by use: a target that cannot carry `inf` is
    // refused even when no surviving expression mentions the type, so the scan
    // visits every index rather than walking HIR.
    let names_inf = (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        matches!(
            types.get(ty),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_unbounded()
        )
    });
    if !names_inf {
        return Ok(());
    }
    Err(CodegenError::not_yet(
        format!(
            "the unbounded integer `inf` is not supported on the {target:?} target: \
             it has no bignum carrier there yet"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", "inf"),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "unbounded_gate_test.rs"]
mod tests;
