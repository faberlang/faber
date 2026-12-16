//! The dry-admission inventory refusal row, pinned without the AMD driver's feature gate: the
//! stats rows and the inventory both join on these exact class spellings (`impossible`,
//! `not_yet`, `internal`), so the identity is checked wherever `session_dispatch` compiles.

use super::RefusedKernel;
use faber_device_runtime::radix_device_core::error::DeviceRefusalClass;

/// The object an inventory row reports for one refused kernel: the refusal reason and the
/// stable refusal-class spelling.
pub(crate) fn refusal_row(refusal: &RefusedKernel) -> serde_json::Value {
    serde_json::json!({
        "reason": refusal.reason,
        "class": refusal.class.as_str(),
    })
}

#[test]
fn inventory_refusal_rows_use_stable_classes() {
    for (class, expected) in [
        (DeviceRefusalClass::Impossible, "impossible"),
        (DeviceRefusalClass::NotYet, "not_yet"),
        (DeviceRefusalClass::Internal, "internal"),
    ] {
        let row = refusal_row(&RefusedKernel {
            reason: "form".into(),
            class,
        });
        assert_eq!(row["reason"], "form");
        assert_eq!(row["class"], expected);
    }
}
