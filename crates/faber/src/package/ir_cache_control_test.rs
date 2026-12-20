use radix::program::ir_cache::{CacheControlMode, StorageBudget};

use super::{ir_cache_requested_value, resolve_cache_mode, resolve_storage_budget};

#[test]
fn resolve_cache_mode_respects_opt_in_bypass_and_cli_override() {
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some("off"),
    ] {
        assert!(!ir_cache_requested_value(off));
        assert_eq!(resolve_cache_mode(off, None, false), None);
        assert_eq!(resolve_cache_mode(off, Some("1"), false), None);
        assert_eq!(resolve_cache_mode(off, None, true), None);
        assert_eq!(resolve_cache_mode(off, Some("1"), true), None);
    }

    for on in [Some("1"), Some("true"), Some(" YES "), Some("On")] {
        assert!(ir_cache_requested_value(on));
        assert_eq!(
            resolve_cache_mode(on, None, false),
            Some(CacheControlMode::Enabled)
        );
        assert_eq!(
            resolve_cache_mode(on, Some("0"), false),
            Some(CacheControlMode::Enabled)
        );
        assert_eq!(
            resolve_cache_mode(on, Some("1"), false),
            Some(CacheControlMode::Bypass)
        );
        assert_eq!(
            resolve_cache_mode(on, Some(" TRUE "), false),
            Some(CacheControlMode::Bypass)
        );
        assert_eq!(
            resolve_cache_mode(on, None, true),
            Some(CacheControlMode::Bypass)
        );
        assert_eq!(
            resolve_cache_mode(on, Some("0"), true),
            Some(CacheControlMode::Bypass)
        );
        assert_eq!(
            resolve_cache_mode(on, Some("1"), true),
            Some(CacheControlMode::Bypass)
        );
    }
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
