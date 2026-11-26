//! Multi-word (`w1`–`w32` / `verba<magnitudo N>`) target admission gate.
//!
//! Only `Target::HirFaber` preserves multi-word types in Part 1; every other
//! target refuses by name (`words_type_unsupported_on_target`) until Part 2
//! lands MIR/CLIF/Rust lowering.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{IndexExpr, TypeTable};

const ISSUE: &str = "words_type_unsupported_on_target";

/// Target identities exempt from the authored-words rejection.
///
/// Part 1 admits only `Target::HirFaber`; MIR/CLIF/Rust/C/etc. lowering lands
/// in Part 2.
fn target_admits_words(target: Target) -> bool {
    matches!(target, Target::HirFaber)
}

/// Reject an authored `wN` / `verba<magnitudo N>` type on a target outside the
/// admission list.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `words_type_unsupported_on_target`, the
/// marker, and the target's debug spelling when an authored multi-word type is
/// refused.
pub fn reject_words_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_words(target) {
        return Ok(());
    }
    let Some(count_id) = types.first_authored_words() else {
        return Ok(());
    };
    let marker = match types.get_index(count_id) {
        IndexExpr::Literal(n) => format!("w{n}"),
        _ => "words<size>".to_owned(),
    };
    Err(CodegenError::not_yet(
        format!("the multi-word type `{marker}` has no carrier on the {target:?} target"),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", marker),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "words_gate_test.rs"]
mod tests;
