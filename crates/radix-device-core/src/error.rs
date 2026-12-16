//! Host error vocabulary for the device runtime. This crate is std-only; wire
//! serialization is handled elsewhere.
//!
//! The `E_` code convention follows the host syscall model. These errors are
//! part of the device-runtime contract: strict-mode checks, runtime
//! diagnostics, and transports all need stable codes rather than prose-only
//! failures. The `E_DEVICE_*` codes below are the C1 facade's stable
//! device-runtime contract; driver-owned codes (e.g. the Metal
//! `E_METAL_*` family) live with their drivers.

use crate::backend::DeviceClass;
use crate::runtime::LaunchId;

pub type HostResult<T> = Result<T, HostError>;

/// Stable host error code for a request rejected before it ran.
pub const E_INVALID_ARGS: &str = "E_INVALID_ARGS";
/// Stable host error code for auto selection admitting zero devices.
pub const E_DEVICE_NONE_ADMITTED: &str = "E_DEVICE_NONE_ADMITTED";
/// Stable host error code for an explicit device with no registered runtime.
pub const E_DEVICE_UNAVAILABLE: &str = "E_DEVICE_UNAVAILABLE";
/// Stable host error code for a budget rejected at admission.
pub const E_DEVICE_BUDGET_EXCEEDED: &str = "E_DEVICE_BUDGET_EXCEEDED";
/// Stable host error code for a recoverable allocation-time OOM.
pub const E_DEVICE_OUT_OF_MEMORY: &str = "E_DEVICE_OUT_OF_MEMORY";
/// Stable host error code for an unsupported device operation.
pub const E_DEVICE_UNSUPPORTED: &str = "E_DEVICE_UNSUPPORTED";
/// Stable host error code for a valid device operation not implemented yet.
pub const E_DEVICE_UNSUPPORTED_NOT_YET: &str = "E_DEVICE_UNSUPPORTED_not_yet";
/// Stable host error code for an internal KIR compiler failure.
pub const E_DEVICE_INTERNAL: &str = "E_DEVICE_INTERNAL";
/// Stable host error code for a stale, unknown, or released handle.
pub const E_DEVICE_INVALID_HANDLE: &str = "E_DEVICE_INVALID_HANDLE";
/// Stable host error code for a fault raised by a launched kernel,
/// attributed to its launches by [`HostError::launch_ids`].
pub const E_DEVICE_KERNEL_FAULT: &str = "E_DEVICE_KERNEL_FAULT";

/// Why a device-side compiler refused a KIR program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRefusalClass {
    /// The target or language will never support this program.
    Impossible,
    /// The program is valid but KIR does not lower it yet.
    NotYet,
    /// KIR reached an inconsistent compiler state.
    Internal,
}

impl DeviceRefusalClass {
    /// Stable fact value attached to the device error.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Impossible => "impossible",
            Self::NotYet => "not_yet",
            Self::Internal => "internal",
        }
    }

    /// Process exit class associated with the refusal.
    #[must_use]
    pub const fn exit_class(self) -> &'static str {
        match self {
            Self::Impossible | Self::NotYet => "data_error",
            Self::Internal => "internal",
        }
    }
}

/// Machine-readable host error carried across control boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
    /// Launches attributed to this fault; empty for errors unrelated to a launch.
    pub launch_ids: Vec<LaunchId>,
    /// Named facts behind the message (device class, byte budgets, probe
    /// notes, ...). Consumers identify a refusal by `code` and these facts,
    /// never by the message prose. A name may repeat (one per degraded
    /// device).
    pub args: Vec<(&'static str, String)>,
}

impl HostError {
    /// Render the diagnostic cause with attribution in this runtime's ID space.
    /// Backends keep `message` free of ID suffixes so wrappers can translate
    /// structured IDs before the caller renders them.
    #[must_use]
    pub fn diagnostic_message(&self) -> String {
        if self.launch_ids.is_empty() {
            return self.message.clone();
        }
        let ids = self
            .launch_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} (attributed to {ids})", self.message)
    }

    /// Attach one named fact.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push((name, value.into()));
        self
    }

    /// The first fact named `name`.
    #[must_use]
    pub fn arg(&self, name: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }

    /// Whether a fact `name` with exactly `value` is attached.
    #[must_use]
    pub fn has_arg(&self, name: &str, value: &str) -> bool {
        self.args
            .iter()
            .any(|(key, found)| *key == name && found == value)
    }

    #[must_use]
    pub fn invalid_args(message: impl Into<String>) -> Self {
        Self::new(E_INVALID_ARGS, message, false)
    }

    #[must_use]
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new("E_FORBIDDEN", message, false)
    }

    #[must_use]
    pub fn timeout(message: impl Into<String>) -> Self {
        Self::new("E_TIMEOUT", message, true)
    }

    #[must_use]
    pub fn cancelled() -> Self {
        Self::new("E_CANCELLED", "operation cancelled", false)
    }

    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("E_INTERNAL", message, false)
    }

    #[must_use]
    pub fn no_route(message: impl Into<String>) -> Self {
        Self::new("E_NO_ROUTE", message, false)
    }

    /// The selection admitted zero devices. Fails closed — never a silent
    /// fallback; the diagnostic names the selection: the CPU device class for
    /// `auto`, or the explicitly selected class.
    #[must_use]
    pub fn device_none_admitted(message: impl Into<String>) -> Self {
        Self::new(E_DEVICE_NONE_ADMITTED, message, false)
    }

    /// An explicitly selected device class has no registered runtime. Fails
    /// closed — an explicit class never silently falls back.
    #[must_use]
    pub fn device_unavailable(class: DeviceClass, message: impl Into<String>) -> Self {
        Self::new(
            E_DEVICE_UNAVAILABLE,
            format!("{class}: {}", message.into()),
            false,
        )
        .with_arg("device_class", class.to_string())
    }

    /// The declared budget exceeded the admission policy at
    /// [`crate::registry::DeviceRegistry::open`]. Deterministic fail-closed;
    /// no allocation has happened.
    #[must_use]
    pub fn device_budget_exceeded(requested_bytes: u64, policy_limit_bytes: u64) -> Self {
        Self::new(
            E_DEVICE_BUDGET_EXCEEDED,
            format!(
                "budget {requested_bytes} B exceeds the admission policy limit \
                 {policy_limit_bytes} B (policy fact, never a memory report)"
            ),
            false,
        )
        .with_arg("requested_bytes", requested_bytes.to_string())
        .with_arg("policy_limit_bytes", policy_limit_bytes.to_string())
    }

    /// A device allocation exceeded the partition's [`crate::partition::MemoryBudget`].
    ///
    /// **Recoverable** (rule 13.3): the runtime state is intact — a smaller
    /// allocation can still succeed — so this is a retryable error, never a
    /// panic and never a silent spill.
    #[must_use]
    pub fn device_out_of_memory(requested_bytes: u64, budget_bytes: u64) -> Self {
        Self::new(
            E_DEVICE_OUT_OF_MEMORY,
            format!(
                "allocation of {requested_bytes} B exceeds the partition budget \
                 {budget_bytes} B; recoverable — the runtime stays usable"
            ),
            true,
        )
        .with_arg("requested_bytes", requested_bytes.to_string())
        .with_arg("budget_bytes", budget_bytes.to_string())
    }

    /// The device driver refused an allocation: the device itself is out of
    /// memory, which the partition budget does not predict (another process may
    /// hold most of the card).
    ///
    /// Reports what was asked for and what the driver says about the card:
    /// `free_bytes` and `total_bytes` are the driver's own figures, `None` when
    /// the driver could not be asked. The partition budget is named separately
    /// and is never offered as free memory. **Recoverable**, like
    /// [`Self::device_out_of_memory`].
    #[must_use]
    pub fn device_out_of_memory_driver(
        requested_bytes: u64,
        free_bytes: Option<u64>,
        total_bytes: Option<u64>,
        budget_bytes: u64,
    ) -> Self {
        let fact =
            |value: Option<u64>| value.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
        let mut error = Self::new(
            E_DEVICE_OUT_OF_MEMORY,
            format!(
                "device out of memory: requested {requested_bytes} B, the driver reports \
                 {free} B free of {total} B total (partition budget {budget_bytes} B, a limit \
                 and not free memory); recoverable — the runtime stays usable",
                free = fact(free_bytes),
                total = fact(total_bytes),
            ),
            true,
        )
        .with_arg("requested_bytes", requested_bytes.to_string())
        .with_arg("budget_bytes", budget_bytes.to_string());
        if let Some(free) = free_bytes {
            error = error.with_arg("free_bytes", free.to_string());
        }
        if let Some(total) = total_bytes {
            error = error.with_arg("total_bytes", total.to_string());
        }
        error
    }

    /// The driver reported out of memory on an operation that is not a sized
    /// allocation (a module load, a copy, a launch): `detail` is the driver's
    /// own account. **Recoverable**, like [`Self::device_out_of_memory`].
    #[must_use]
    pub fn device_out_of_memory_detail(detail: impl Into<String>) -> Self {
        Self::new(
            E_DEVICE_OUT_OF_MEMORY,
            format!(
                "device out of memory: {}; recoverable — the runtime stays usable",
                detail.into()
            ),
            true,
        )
    }

    /// An operation this runtime does not support.
    #[must_use]
    pub fn device_unsupported(message: impl Into<String>) -> Self {
        Self::device_refusal(
            E_DEVICE_UNSUPPORTED,
            message,
            DeviceRefusalClass::Impossible,
        )
    }

    /// An operation this runtime will never support (language rule, target or
    /// ABI limit, or operator ruling).
    #[must_use]
    pub fn device_impossible(message: impl Into<String>) -> Self {
        Self::device_refusal(
            E_DEVICE_UNSUPPORTED,
            message,
            DeviceRefusalClass::Impossible,
        )
    }

    /// A valid operation this runtime has not implemented yet.
    #[must_use]
    pub fn device_not_yet(message: impl Into<String>) -> Self {
        Self::device_refusal(
            E_DEVICE_UNSUPPORTED_NOT_YET,
            message,
            DeviceRefusalClass::NotYet,
        )
    }

    /// KIR reached an internal consistency failure while compiling a device program.
    #[must_use]
    pub fn device_internal(message: impl Into<String>) -> Self {
        Self::device_refusal(E_DEVICE_INTERNAL, message, DeviceRefusalClass::Internal)
    }

    fn device_refusal(code: &str, message: impl Into<String>, class: DeviceRefusalClass) -> Self {
        Self::new(code, message, false)
            .with_arg("refusal_class", class.as_str())
            .with_arg("exit_class", class.exit_class())
    }

    /// A stale, unknown, or already-released handle. A released id can
    /// never launch or be read back.
    #[must_use]
    pub fn device_invalid_handle(message: impl Into<String>) -> Self {
        Self::new(E_DEVICE_INVALID_HANDLE, message, false)
    }

    /// A kernel fault attributed to the launches in `launch_ids` (rule 9:
    /// delivered at a sync point). **Recoverable**: the faulting launches'
    /// written elements are unspecified, but the session and every resident
    /// buffer stay intact.
    #[must_use]
    pub fn device_kernel_fault(message: impl Into<String>, launch_ids: Vec<LaunchId>) -> Self {
        Self {
            launch_ids,
            ..Self::new(E_DEVICE_KERNEL_FAULT, message, false)
        }
    }

    /// Whether a device session survives this error with every resident
    /// buffer intact (campaign rules 9 and 13.3).
    ///
    /// **Recoverable** — the failed call changed no runtime state, or
    /// changed only data whose contents were already unspecified:
    ///
    /// - [`E_DEVICE_OUT_OF_MEMORY`]: the allocation was refused, the budget
    ///   is unchanged (rule 13.3);
    /// - [`E_DEVICE_KERNEL_FAULT`]: the faulting launches' outputs are
    ///   unspecified, resident data survives (rule 9);
    /// - [`E_DEVICE_INVALID_HANDLE`]: the caller named a released or
    ///   unknown id; nothing was touched;
    /// - [`E_INVALID_ARGS`]: the request was rejected before it ran (range,
    ///   entry name, image);
    /// - [`E_DEVICE_UNSUPPORTED`]: the operation is not offered; nothing ran;
    /// - [`E_DEVICE_UNSUPPORTED_NOT_YET`]: a valid operation is not implemented yet; nothing ran.
    ///
    /// **Fatal** — every other code, including `E_INTERNAL` and
    /// [`E_DEVICE_INTERNAL`] (compiler state is not trustworthy) and any code
    /// this list does not name (fail closed). A fatal error closes the session
    /// and releases every handle.
    #[must_use]
    pub fn is_recoverable(&self) -> bool {
        matches!(
            self.code.as_str(),
            E_DEVICE_OUT_OF_MEMORY
                | E_DEVICE_KERNEL_FAULT
                | E_DEVICE_INVALID_HANDLE
                | E_DEVICE_UNSUPPORTED
                | E_DEVICE_UNSUPPORTED_NOT_YET
                | E_INVALID_ARGS
        )
    }

    #[must_use]
    fn new(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
            launch_ids: Vec::new(),
            args: Vec::new(),
        }
    }
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.diagnostic_message())
    }
}

impl std::error::Error for HostError {}

#[cfg(test)]
#[path = "error_test.rs"]
mod tests;

#[cfg(test)]
#[path = "error_display_test.rs"]
mod display_tests;
