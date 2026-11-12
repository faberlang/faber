//! Type-arena admission check for insertion-ordered ledger maps.
//!
//! Before source emission, scan every interned type for `Type::Ledger`, including
//! unused types. A ledger carrier must preserve insertion order, so ordinary map
//! support is insufficient unless the target explicitly supplies an ordered mode.
//! The Faber and interpreter targets, plus Cranelift's ordered ledger carrier, bypass
//! this source-emitter gate; availability and actual lowering are checked elsewhere.
//!
//! The only output is success or a structured `CodegenError` naming the type and
//! target. No HIR traversal, diagnostic emission, file access, or execution occurs.
//! The module codegen dispatcher applies this gate before selecting a leaf.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{Type, TypeTable};

const ISSUE: &str = "ledger_type_unsupported_on_target";

/// Target identities exempt from the ledger type scan.
///
/// The Faber path preserves source form; the interpreter and Cranelift routes
/// use separate execution paths. This is not a feature-availability or
/// operation-coverage check.
fn target_admits_ledger(target: Target) -> bool {
    matches!(
        target,
        Target::HirFaber | Target::MirStepper | Target::MirClif
    )
}

/// Whether the type table names a ledger anywhere.
fn names_ledger(types: &TypeTable) -> bool {
    (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        matches!(types.get(ty), Type::Ledger(_, _))
    })
}

/// Reject any interned ledger type unless `target` is exempt from the gate.
///
/// The whole arena is scanned, not just types reachable from emitted HIR.
/// An empty or ledger-free arena succeeds, as does any exempt target.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `ledger_type_unsupported_on_target`,
/// type label `ledger`, and the target's debug spelling on the first rejection.
pub fn reject_ledger_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_ledger(target) || !names_ledger(types) {
        return Ok(());
    }
    Err(CodegenError {
        message: format!(
            "the ledger type `ledger<K, V>` is not supported on the {target:?} target yet: \
             only the Faber source emitter, the MIR runner and the Cranelift JIT accept it"
        ),
        args: vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", "ledger"),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    })
}

#[cfg(test)]
#[path = "ledger_gate_test.rs"]
mod tests;
