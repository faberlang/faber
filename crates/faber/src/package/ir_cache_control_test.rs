use radix::program::ir_cache::{CacheControlMode, StorageBudget};

use super::{resolve_cache_mode, resolve_storage_budget};

#[test]
fn resolve_cache_mode_defaults_enabled_and_respects_no_ir_cache() {
    assert_eq!(resolve_cache_mode(false), CacheControlMode::Enabled);
    assert_eq!(resolve_cache_mode(true), CacheControlMode::Bypass);
}

#[test]
fn resolve_storage_budget_honors_positive_internal_override_only() {
    let default = StorageBudget::default();
    for ignored in [
        None,
        Some(""),
        Some("   "),
        Some("0"),
        Some("-1"),
        Some("abc"),
    ] {
        assert_eq!(resolve_storage_budget(ignored), default);
    }
    assert_eq!(
        resolve_storage_budget(Some(" 1500000 ")),
        StorageBudget::new(1_500_000, default.stale_tmp_age)
    );
}
