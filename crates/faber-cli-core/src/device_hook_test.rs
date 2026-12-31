use std::sync::OnceLock;

use super::{DeviceCliHooks, require_hooks_from};

#[test]
fn unregistered_device_hooks_fail_closed() {
    let slot: OnceLock<DeviceCliHooks> = OnceLock::new();
    let err = require_hooks_from(&slot, "faber run")
        .err()
        .unwrap_or_default();
    assert!(err.contains("faber run"), "unexpected error: {err}");
    assert!(
        err.contains("not linked into this binary"),
        "unexpected error: {err}"
    );
}
