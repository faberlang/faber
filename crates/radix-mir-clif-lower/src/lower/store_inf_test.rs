use super::inf_store_trap_suffix;
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_types::NumericWidth;

#[test]
fn inf_store_overflow_keeps_context_for_signed_and_unsigned_targets() {
    let site = HirStoreSite {
        kind: HirStoreKind::Declaration,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    };
    for (width, name) in [(NumericWidth::I8, "i8"), (NumericWidth::U64, "u64")] {
        let suffix = inf_store_trap_suffix(&site, Some("value"), width, None);
        assert!(
            suffix.contains(&format!("does not fit in `{name}`")),
            "{suffix}"
        );
        assert!(suffix.contains("integer overflow"), "{suffix}");
    }
}

#[test]
fn inf_ranged_store_suffix_keeps_range_and_declaration() {
    let site = HirStoreSite {
        kind: HirStoreKind::Declaration,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    };
    let suffix = inf_store_trap_suffix(
        &site,
        Some("x"),
        NumericWidth::I32,
        Some(("trapping<i32, 1‥11>", false)),
    );
    assert_eq!(
        suffix,
        " does not fit in `trapping<i32, 1‥11>` (declaration of `x`)"
    );
}
