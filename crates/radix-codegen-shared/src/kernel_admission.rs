//! Admission for functions whose declared role requires parallel lowering.
//!
//! Source emitters that do not implement a parallel kernel lowering must reject
//! device and shader functions instead of writing them as ordinary sequential
//! functions. The helper is target-specific at the call site: Faber analysis and
//! other emitters remain unaffected, and the returned structured error is
//! rendered by the owning compiler driver.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::HirFunction;

/// Admit a plain `kernel` function; refuse every device or shader role.
///
/// An emitter that carries a kernel lowering for ordinary kernel bodies still
/// cannot emit graphics stages. When `func` is a kernel without any shader
/// role the function is admitted; otherwise the role refusal is delegated to
/// [`reject_kernel_role_function`], so a kernel plus a shader role reports
/// role `kernel` exactly as the precedence there defines.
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
    if func.is_kernel && !func.nucleum_fragment && !func.is_vertex && !func.is_fragment {
        return Ok(());
    }
    reject_kernel_role_function(target, name, func)
}

/// Reject a function carrying a device or shader role for an emitter without
/// parallel kernel lowering.
///
/// Roles are checked in this precedence order: kernel, nucleum fragment,
/// vertex, then fragment. The diagnostic facts identify the target, source
/// function name, and first role found. Functions without one of these roles
/// are admitted.
///
/// # Errors
/// Returns a `CodegenError` with issue
/// `emitted_kernel_parallel_lowering_unavailable` when `func` has a device or
/// shader role.
pub fn reject_kernel_role_function(
    target: &str,
    name: &str,
    func: &HirFunction,
) -> Result<(), CodegenError> {
    let role = if func.is_kernel {
        Some("kernel")
    } else if func.nucleum_fragment {
        Some("nucleum_fragment")
    } else if func.is_vertex {
        Some("vertex")
    } else if func.is_fragment {
        Some("fragment")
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
