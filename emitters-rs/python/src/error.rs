//! Fail-closed diagnostics for the Python HIR floor.

use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;

/// `python_target_unsupported` for an HIR fact outside the frozen floor.
#[must_use]
pub(crate) fn unsupported(construct: &str, detail: impl std::fmt::Display) -> CodegenError {
    CodegenError {
        message: format!("python target does not support {construct}: {detail}"),
        args: vec![
            DiagnosticArg::new("issue", "python_target_unsupported"),
            DiagnosticArg::new("construct", construct),
        ],
    }
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
#[must_use]
#[cfg(test)]
pub(crate) fn impossible(construct: &str, detail: impl std::fmt::Display) -> CodegenError {
    unsupported(construct, detail)
}

/// A valid feature this crate has not implemented yet.
///
/// Builds the value [`unsupported`] builds, then marks its issue as a gap.
#[must_use]
pub(crate) fn not_yet(construct: &str, detail: impl std::fmt::Display) -> CodegenError {
    let mut error = unsupported(construct, detail);
    radix_codegen_shared::mark_not_yet(&mut error);
    error
}

/// A valid feature this crate has not implemented yet.
pub(crate) fn return_thread_lowering_pending() -> CodegenError {
    CodegenError::not_yet(
        "return thread lowering is pending",
        vec![DiagnosticArg::new(
            "issue",
            "return_thread_lowering_pending",
        )],
    )
}

/// Import whose Python module identity cannot be derived from analyzed facts.
#[must_use]
pub(crate) fn import_identity_missing(detail: impl std::fmt::Display) -> CodegenError {
    CodegenError {
        message: format!("python target cannot derive an import identity: {detail}"),
        args: vec![
            DiagnosticArg::new("issue", "python_target_import_identity_missing"),
            DiagnosticArg::new("construct", "import"),
        ],
    }
}
