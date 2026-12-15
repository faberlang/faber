use super::wide_store_trap_suffix;
use radix_hir::{HirStoreKind, HirStoreSite};

#[test]
fn wide_integer_store_trap_keeps_context_and_overflow_identity() {
    let site = HirStoreSite {
        kind: HirStoreKind::Declaration,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    };
    let trapping = wide_store_trap_suffix(&site, Some("value"), "u128", 0);
    assert!(trapping.contains("does not fit in `u128`"), "{trapping}");
    assert!(trapping.contains("integer overflow"), "{trapping}");
    let wrapping = wide_store_trap_suffix(&site, Some("value"), "u128", 1);
    assert!(!wrapping.contains("integer overflow"), "{wrapping}");
}
