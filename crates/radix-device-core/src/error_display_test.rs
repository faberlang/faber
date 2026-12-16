//! Host-error rendering contract: `Display` is the code and attributed diagnostic. This is
//! the renderer-contract file for `HostError`; every other `HostError` test
//! identifies a refusal by code and named args, never by message prose.

use crate::error::HostError;
use crate::runtime::LaunchId;

#[test]
fn display_uses_current_structured_launch_ids_without_changing_the_cause() {
    let mut error = HostError::internal("driver fault");
    error.launch_ids = vec![LaunchId::new(1), LaunchId::new(2)];
    assert_eq!(
        error.diagnostic_message(),
        "driver fault (attributed to launch:1, launch:2)"
    );
    assert_eq!(
        error.to_string(),
        "E_INTERNAL: driver fault (attributed to launch:1, launch:2)"
    );
    assert_eq!(error.message, "driver fault");
}

#[test]
fn display_is_code_then_message() {
    let cases = [
        (HostError::invalid_args("bad"), "E_INVALID_ARGS"),
        (HostError::forbidden("no"), "E_FORBIDDEN"),
        (HostError::timeout("slow"), "E_TIMEOUT"),
        (HostError::cancelled(), "E_CANCELLED"),
        (HostError::internal("boom"), "E_INTERNAL"),
        (HostError::no_route("lost"), "E_NO_ROUTE"),
    ];
    for (error, code) in cases {
        assert_eq!(error.to_string(), format!("{code}: {}", error.message));
    }
}

/// The no-admitted refusal leads with the actionable CPU selection hint and
/// keeps discovery detail out of the short message (in a named `refusal_note`).
#[test]
fn no_admitted_message_leads_with_the_cpu_hint_and_keeps_notes_in_args() {
    let snapshot = degraded_snapshot(crate::fake_runtime::metal_snapshot("metal-degraded"));
    let mut registry = crate::registry::DeviceRegistry::new();
    registry.register(Box::new(crate::fake_runtime::FakeRuntime::new(
        crate::backend::DeviceClass::Backend(crate::backend::DeviceBackend::Metal),
        snapshot,
    )));
    let error = match registry.open(
        crate::registry::DeviceSelection::Auto,
        crate::policy::BudgetRequest::Declared(64),
    ) {
        Ok(_) => panic!("auto must fail closed when no device is admitted"),
        Err(error) => error,
    };

    assert!(
        error.message.starts_with("`--device cpu`"),
        "the cpu hint must lead the message: {error}"
    );
    assert!(
        !error.message.contains("thermally throttled"),
        "refusal details stay out of the short message: {error}"
    );
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "refusal_note" && value.contains("thermally throttled")),
        "the refusal detail is a named arg: {error}"
    );
}

/// An explicit selection names itself in the short message — never reporting
/// that auto admitted nothing — for both an explicit GPU and the explicit CPU.
#[test]
fn no_admitted_message_names_an_explicit_selection() {
    let cases = [
        (
            crate::backend::DeviceClass::Backend(crate::backend::DeviceBackend::Metal),
            crate::fake_runtime::metal_snapshot("metal-degraded"),
        ),
        (
            crate::backend::DeviceClass::Cpu,
            crate::fake_runtime::cpu_snapshot("cpu-degraded", 8),
        ),
    ];
    for (class, snapshot) in cases {
        let mut registry = crate::registry::DeviceRegistry::new();
        registry.register(Box::new(crate::fake_runtime::FakeRuntime::new(
            class,
            degraded_snapshot(snapshot),
        )));
        let error = match registry.open(
            crate::registry::DeviceSelection::Class(class),
            crate::policy::BudgetRequest::Declared(64),
        ) {
            Ok(_) => panic!("{class} must fail closed when no device is admitted"),
            Err(error) => error,
        };

        let spelling = class.spelling();
        assert!(
            error
                .message
                .starts_with(&format!("`--device {spelling}` was explicitly selected")),
            "the message names the explicit selection: {error}"
        );
        assert!(
            !error.message.contains("auto"),
            "an explicit selection never reports that auto admitted nothing: {error}"
        );
    }
}

/// Discovery failure must report the requested class just like an unhealthy
/// discovery sample, rather than claiming that auto admitted no devices.
#[test]
fn no_admitted_message_names_explicit_selection_after_discovery_failure() {
    let cases = [
        (
            crate::backend::DeviceClass::Backend(crate::backend::DeviceBackend::Metal),
            crate::fake_runtime::metal_snapshot("metal-unprobeable"),
        ),
        (
            crate::backend::DeviceClass::Cpu,
            crate::fake_runtime::cpu_snapshot("cpu-unprobeable", 8),
        ),
    ];
    for (class, snapshot) in cases {
        let mut runtime = crate::fake_runtime::FakeRuntime::new(class, snapshot);
        runtime.fail_discovery = true;
        let mut registry = crate::registry::DeviceRegistry::new();
        registry.register(Box::new(runtime));
        let error = match registry.open(
            crate::registry::DeviceSelection::Class(class),
            crate::policy::BudgetRequest::Declared(64),
        ) {
            Ok(_) => panic!("{class} discovery must fail closed"),
            Err(error) => error,
        };

        assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
        assert!(
            error.message.starts_with(&format!(
                "`--device {class}` was explicitly selected; no {class} device was admitted"
            )),
            "the message names the failed explicit selection: {error}"
        );
        assert!(!error.message.contains("auto"), "{error}");
        assert!(error.has_arg("discovery_failed_class", class.spelling()));
    }
}

fn degraded_snapshot(
    snapshot: crate::discovery::DeviceDiscoverySnapshot,
) -> crate::discovery::DeviceDiscoverySnapshot {
    let degraded: Vec<crate::discovery::DeviceDiscoveryEntry> = snapshot
        .devices()
        .values()
        .map(|entry| {
            let mut entry = entry.clone();
            entry.health =
                crate::discovery::DeviceHealth::Degraded("thermally throttled".to_owned());
            entry
        })
        .collect();
    crate::discovery::DeviceDiscoverySnapshot::from_enumerated(2_000, degraded)
}
