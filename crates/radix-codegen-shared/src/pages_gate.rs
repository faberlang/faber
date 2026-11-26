//! 4 KiB page-aligned buffer (`p1`–`p32` / `paginae<magnitudo N>`) target admission gate.
//!
//! Only `Target::HirFaber` preserves page-buffer types in Part 1; every other
//! target refuses by name (`pages_type_unsupported_on_target_not_yet`) until Part 2
//! lands MIR/CLIF/Rust lowering.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{IndexExpr, TypeTable};

const ISSUE: &str = "pages_type_unsupported_on_target";

/// Target identities exempt from the authored-pages rejection.
///
/// Part 1 admits only `Target::HirFaber`; MIR/CLIF/Rust/C/etc. lowering lands
/// in Part 2.
fn target_admits_pages(target: Target) -> bool {
    matches!(target, Target::HirFaber)
}

/// Reject an authored `pN` / `paginae<magnitudo N>` type on a target outside the
/// admission list.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `pages_type_unsupported_on_target_not_yet`,
/// the marker, and the target's debug spelling when an authored page-buffer type
/// is refused.
pub fn reject_pages_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_pages(target) {
        return Ok(());
    }
    let Some(count_id) = types.first_authored_pages() else {
        return Ok(());
    };
    let marker = match types.get_index(count_id) {
        IndexExpr::Literal(n) => format!("p{n}"),
        _ => "pages<size>".to_owned(),
    };
    Err(CodegenError::not_yet(
        format!("the page-buffer type `{marker}` has no carrier on the {target:?} target"),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", marker),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "pages_gate_test.rs"]
mod tests;
