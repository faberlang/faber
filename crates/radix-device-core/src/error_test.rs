//! Host-error tests: stable codes, retryable flags (the recoverable-OOM
//! contract). Display rendering lives in `error_display_test.rs`. The donor's `Valor` `to_data` and serde
//! derives did not port (bucket (d)).

use crate::backend::{DeviceBackend, DeviceClass};
use crate::error::{
    DeviceRefusalClass, E_DEVICE_BUDGET_EXCEEDED, E_DEVICE_INTERNAL, E_DEVICE_KERNEL_FAULT,
    E_DEVICE_NONE_ADMITTED, E_DEVICE_OUT_OF_MEMORY, E_DEVICE_UNSUPPORTED,
    E_DEVICE_UNSUPPORTED_NOT_YET, HostError,
};
use crate::runtime::LaunchId;

#[test]
fn donor_code_families_survive_the_port() {
    let cases = [
        (HostError::invalid_args("bad"), "E_INVALID_ARGS", false),
        (HostError::forbidden("no"), "E_FORBIDDEN", false),
        (HostError::timeout("slow"), "E_TIMEOUT", true),
        (HostError::cancelled(), "E_CANCELLED", false),
        (HostError::internal("boom"), "E_INTERNAL", false),
        (HostError::no_route("lost"), "E_NO_ROUTE", false),
    ];
    for (error, code, retryable) in cases {
        assert_eq!(error.code, code);
        assert_eq!(error.retryable, retryable);
    }
}

#[test]
fn device_codes_are_stable() {
    let none = HostError::device_none_admitted("nothing admitted");
    assert_eq!(none.code, E_DEVICE_NONE_ADMITTED);
    assert!(!none.retryable);

    let unavailable =
        HostError::device_unavailable(DeviceClass::Backend(DeviceBackend::Cuda), "not registered");
    assert_eq!(unavailable.code, "E_DEVICE_UNAVAILABLE");
    assert!(unavailable.has_arg("device_class", "cuda"));

    let cpu = HostError::device_unavailable(DeviceClass::Cpu, "not registered");
    assert_eq!(cpu.code, "E_DEVICE_UNAVAILABLE");
    assert!(cpu.has_arg("device_class", "cpu"));

    let budget = HostError::device_budget_exceeded(2000, 1000);
    assert_eq!(budget.code, E_DEVICE_BUDGET_EXCEEDED);
    assert!(budget.has_arg("requested_bytes", "2000"));
    assert!(budget.has_arg("policy_limit_bytes", "1000"));

    let unsupported = HostError::device_unsupported("wrap_mapped");
    assert_eq!(unsupported.code, E_DEVICE_UNSUPPORTED);
    assert_eq!(unsupported.arg("refusal_class"), Some("impossible"));
    assert_eq!(unsupported.arg("exit_class"), Some("data_error"));
    assert!(unsupported.is_recoverable());

    let impossible = HostError::device_impossible("language rule");
    assert_eq!(impossible.code, E_DEVICE_UNSUPPORTED);
    assert_eq!(impossible.arg("refusal_class"), Some("impossible"));
    assert_eq!(impossible.arg("exit_class"), Some("data_error"));
    assert!(impossible.is_recoverable());

    let not_yet = HostError::device_not_yet("implementation pending");
    assert_eq!(not_yet.code, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(not_yet.arg("refusal_class"), Some("not_yet"));
    assert_eq!(not_yet.arg("exit_class"), Some("data_error"));
    assert!(not_yet.code.ends_with("_not_yet"));
    assert!(not_yet.is_recoverable());

    let internal = HostError::device_internal("broken lowering invariant");
    assert_eq!(internal.code, E_DEVICE_INTERNAL);
    assert_eq!(internal.arg("refusal_class"), Some("internal"));
    assert_eq!(internal.arg("exit_class"), Some("internal"));
    assert!(!internal.is_recoverable());
    assert_eq!(
        [
            DeviceRefusalClass::Impossible.as_str(),
            DeviceRefusalClass::NotYet.as_str(),
            DeviceRefusalClass::Internal.as_str(),
        ],
        ["impossible", "not_yet", "internal"]
    );

    let released = HostError::device_invalid_handle("released");
    assert_eq!(released.code, "E_DEVICE_INVALID_HANDLE");
}

/// The one-budget law (rule 13.3): exceeding `MemoryBudget` at an
/// allocation is a **recoverable** error — retryable, and the diagnostic
/// says the runtime stays usable. Never a panic, never a silent spill.
#[test]
fn out_of_memory_is_recoverable() {
    let oom = HostError::device_out_of_memory(4096, 1024);
    assert_eq!(oom.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(oom.retryable, "budget OOM must be retryable (rule 13.3)");
    assert!(oom.is_recoverable());
    assert!(oom.has_arg("requested_bytes", "4096"));
    assert!(oom.has_arg("budget_bytes", "1024"));
}

#[test]
fn host_error_is_a_std_error() {
    let error = HostError::invalid_args("x");
    let boxed: Box<dyn std::error::Error> = Box::new(error.clone());
    assert_eq!(boxed.to_string(), error.to_string());
}

/// The recoverable/fatal split a session acts on (rules 9 and 13.3): the
/// named kinds leave a session intact; everything else — `E_INTERNAL` and
/// any code the allowlist does not name — is fatal.
#[test]
fn recoverable_and_fatal_kinds_are_pinned() {
    let kernel = HostError::device_kernel_fault("lane 3 out of range", vec![LaunchId::new(9)]);
    assert_eq!(kernel.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(kernel.launch_ids, vec![LaunchId::new(9)]);

    let recoverable = [
        HostError::device_out_of_memory(8, 4),
        kernel,
        HostError::device_invalid_handle("released"),
        HostError::invalid_args("range"),
        HostError::device_unsupported("wrap_mapped"),
        HostError::device_impossible("language rule"),
        HostError::device_not_yet("implementation pending"),
    ];
    for error in &recoverable {
        assert!(error.is_recoverable(), "{} must be recoverable", error.code);
    }

    let fatal = [
        HostError::internal("device lost"),
        HostError::timeout("slow"),
        HostError::cancelled(),
        HostError::forbidden("no"),
        HostError::no_route("lost"),
        HostError::device_budget_exceeded(2, 1),
        HostError::device_none_admitted("none"),
        HostError::device_unavailable(DeviceClass::Cpu, "none"),
    ];
    for error in &fatal {
        assert!(!error.is_recoverable(), "{} must be fatal", error.code);
    }
}
