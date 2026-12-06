//! Compile-only device program construction from package MIR.

use radix::module::diagnostics::Diagnostic;

pub(super) mod program;
pub(super) mod training;
mod training_provenance;

/// Stable fail-closed diagnostic for a device-program construction failure.
pub(super) fn device_diag(context: &str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid,
        format!("device program {context}: {}", message.into()),
    )
}
