//! Single-dispatch CLI control mode resolution for the local IR cache.
//!
//! Command dispatch resolves [`resolve_cache_mode`] once from `--no-ir-cache`, then threads the
//! resulting `Option<CacheControlMode>` into every downstream package and command consumer.

use radix::program::ir_cache::{CacheControlMode, StorageBudget};

/// Internal test-only environment variable overriding [`StorageBudget::max_bytes`] so verification
/// harnesses can deterministically exercise GC eviction cycles without multi-hundred-MiB fixtures.
///
/// Not a user-facing configuration surface.
#[doc(hidden)]
pub const INTERNAL_TEST_MAX_BYTES_ENV_VAR: &str = "FABER_INTERNAL_TEST_IR_CACHE_MAX_BYTES";

/// Parse an optional raw test-only storage budget byte limit, falling back to
/// [`StorageBudget::default`] when unset, empty, zero, or invalid.
#[doc(hidden)]
pub fn resolve_storage_budget(raw: Option<&str>) -> StorageBudget {
    let default = StorageBudget::default();
    let Some(bytes) = raw
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|bytes| *bytes > 0)
    else {
        return default;
    };
    StorageBudget::new(bytes, default.stale_tmp_age)
}

/// Resolve the active [`StorageBudget`], honoring [`INTERNAL_TEST_MAX_BYTES_ENV_VAR`] for
/// internal verification harnesses only.
#[doc(hidden)]
pub fn resolve_storage_budget_from_env() -> StorageBudget {
    let raw = std::env::var(INTERNAL_TEST_MAX_BYTES_ENV_VAR).ok();
    resolve_storage_budget(raw.as_deref())
}

/// Resolve the active cache mode from `--no-ir-cache`.
///
/// Call once at CLI command dispatch and thread the returned mode into every downstream
/// package/command helper.
pub const fn resolve_cache_mode(no_ir_cache: bool) -> CacheControlMode {
    if no_ir_cache {
        CacheControlMode::Bypass
    } else {
        CacheControlMode::Enabled
    }
}

#[cfg(test)]
#[path = "ir_cache_control_test.rs"]
mod ir_cache_control_test;
