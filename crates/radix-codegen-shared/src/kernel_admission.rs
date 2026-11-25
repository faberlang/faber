//! Admission for functions whose declared role requires parallel lowering.
//!
//! Source emitters that do not implement a parallel kernel lowering must reject
//! device functions instead of writing them as ordinary sequential functions.
//! The helper is target-specific at the call site: Faber analysis and other
//! emitters remain unaffected, and the returned structured error is rendered by
//! the owning compiler driver.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::HirFunction;

/// Admit a plain `kernel` function; refuse composition fragments.
///
/// When `func` is a kernel without a composition-fragment role the function is
/// admitted; otherwise the role refusal is delegated to
/// [`reject_kernel_role_function`].
///
/// # Errors
/// Returns a `CodegenError` with issue
/// `emitted_kernel_parallel_lowering_unavailable` when `func` carries a
/// device or shader role.
pub fn reject_non_kernel_device_role(
    target: &str,
    name: &str,
    func: &HirFunction,
) -> Result<(), CodegenError> {
    if func.is_kernel && !func.nucleum_fragment {
        return Ok(());
    }
    reject_kernel_role_function(target, name, func)
}

/// Reject a function carrying a device role for an emitter without parallel
/// kernel lowering.
///
/// Kernel precedes nucleum fragment in the role selection. The diagnostic
/// facts identify the target, source function name, and first role found.
/// Functions without either role are admitted.
///
/// # Errors
/// Returns a `CodegenError` with issue
/// `emitted_kernel_parallel_lowering_unavailable` when `func` has a device role.
pub fn reject_kernel_role_function(
    target: &str,
    name: &str,
    func: &HirFunction,
) -> Result<(), CodegenError> {
    let role = if func.is_kernel {
        Some("kernel")
    } else if func.nucleum_fragment {
        Some("nucleum_fragment")
    } else {
        None
    };

    let Some(role) = role else {
        return Ok(());
    };

    Err(CodegenError::not_yet(
        format!(
            "the {role} function `{name}` cannot be emitted for {target} without parallel lowering"
        ),
        vec![
            DiagnosticArg::new("issue", "emitted_kernel_parallel_lowering_unavailable"),
            DiagnosticArg::new("target", target),
            DiagnosticArg::new("function", name),
            DiagnosticArg::new("role", role),
        ],
    ))
}

#[cfg(test)]
#[path = "kernel_admission_test.rs"]
mod tests;
