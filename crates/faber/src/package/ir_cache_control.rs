//! Single-dispatch CLI control mode resolution for the opt-in v1 local IR cache.
//!
//! Command dispatch resolves [`resolve_cache_mode_from_env`] once from the process environment
//! and `--no-ir-cache`, then threads the resulting `Option<CacheControlMode>` into every
//! downstream package and command consumer so lower-tier routes never re-read
//! `FABER_IR_CACHE` or `FABER_IR_CACHE_BYPASS` directly.

use radix::program::ir_cache::{CacheControlMode, IR_CACHE_BYPASS_ENV_VAR};

/// Environment variable that opts an invocation into the v1 local IR cache.
///
/// Accepted truthy values (trimmed, ASCII case-insensitive): `"1"`, `"true"`, `"yes"`, `"on"`.
pub const IR_CACHE_ENV_VAR: &str = "FABER_IR_CACHE";

/// Parse an optional raw `FABER_IR_CACHE` value using the same truthy set as
/// [`CacheControlMode::from_env_value`].
pub fn ir_cache_requested_value(value: Option<&str>) -> bool {
    matches!(
        value.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Resolve the active cache mode from raw opt-in/bypass values and `--no-ir-cache`.
///
/// - When `FABER_IR_CACHE` is unset or falsy: returns `None` so default opt-out behavior is
///   untouched.
/// - When `FABER_IR_CACHE` is truthy and `no_ir_cache` is `true`: returns
///   `Some(CacheControlMode::Bypass)` regardless of `FABER_IR_CACHE_BYPASS`.
/// - When `FABER_IR_CACHE` is truthy and `no_ir_cache` is `false`: delegates to
///   [`CacheControlMode::from_env_value`] on `bypass_env`.
pub fn resolve_cache_mode(
    cache_env: Option<&str>,
    bypass_env: Option<&str>,
    no_ir_cache: bool,
) -> Option<CacheControlMode> {
    if !ir_cache_requested_value(cache_env) {
        return None;
    }
    if no_ir_cache {
        return Some(CacheControlMode::Bypass);
    }
    Some(CacheControlMode::from_env_value(bypass_env))
}

/// Resolve the single-dispatch cache mode from the process environment and `--no-ir-cache`.
///
/// Call once at CLI command dispatch and thread the returned mode into every downstream
/// package/command helper rather than re-reading environment variables.
pub fn resolve_cache_mode_from_env(no_ir_cache: bool) -> Option<CacheControlMode> {
    let cache_env = std::env::var(IR_CACHE_ENV_VAR).ok();
    let bypass_env = std::env::var(IR_CACHE_BYPASS_ENV_VAR).ok();
    resolve_cache_mode(cache_env.as_deref(), bypass_env.as_deref(), no_ir_cache)
}

#[cfg(test)]
#[path = "ir_cache_control_test.rs"]
mod ir_cache_control_test;
