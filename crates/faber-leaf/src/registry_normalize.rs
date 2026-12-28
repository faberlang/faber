//! Per-family canonical-to-legacy route normalizers and composite teardown hooks.
//!
//! Keeping each normalizer isolated prevents restricted consumers (for example
//! `STDIO_SERVICE`-only builds) from pulling in `fs::legacy_route_for_op` or
//! `machine::legacy_route_for_op`.

use std::borrow::Cow;

fn split_canonical_route(route: &str) -> Option<(&str, &str)> {
    let (family, op) = route.strip_prefix("faber:")?.split_once('/')?;
    if op.is_empty() {
        return None;
    }
    Some((family, op))
}

/// Normalize canonical `faber:db/<op>` routes onto `db:<op>`.
#[must_use]
pub fn normalize_db(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("db", op)) => Cow::Owned(format!("db:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:fs/<op>`, `faber:lock/<op>`, and `faber:package_fs/<op>` routes.
#[must_use]
pub fn normalize_fs(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("fs", op)) => Cow::Borrowed(crate::fs::legacy_route_for_op(op).unwrap_or(route)),
        Some(("lock", op)) => Cow::Owned(format!("seratura:{op}")),
        Some(("package_fs", op)) => Cow::Owned(format!("package_fs:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:console/<op>` and `faber:stdio/<op>` routes onto `consolum:<op>`.
#[must_use]
pub fn normalize_stdio(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("console" | "stdio", op)) => Cow::Owned(format!("consolum:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:process/<op>` routes onto `processus:<op>`.
#[must_use]
pub fn normalize_process(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("process", op)) => Cow::Owned(format!("processus:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:clock/<op>` routes onto `tempus:<op>`.
#[must_use]
pub fn normalize_clock(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("clock", op)) => Cow::Owned(format!("tempus:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:entropy/<op>` routes onto `aleator:<op>`.
#[must_use]
pub fn normalize_entropy(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("entropy", op)) => Cow::Owned(format!("aleator:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:tcp/<op>` routes onto `caelum:<op>`.
#[must_use]
pub fn normalize_tcp(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("tcp", op)) => Cow::Owned(format!("caelum:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:http/<op>` routes onto `http:<op>`.
#[must_use]
pub fn normalize_http(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("http", op)) => Cow::Owned(format!("http:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:machine/<op>` routes onto legacy `machina:*` spellings.
#[must_use]
pub fn normalize_machine(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("machine", op)) => {
            Cow::Borrowed(crate::machine::legacy_route_for_op(op).unwrap_or(route))
        }
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:websocket/<op>` routes onto `websocket:<op>`.
#[must_use]
pub fn normalize_websocket(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("websocket", op)) => Cow::Owned(format!("websocket:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:channel/<op>` routes onto `channel:<op>`.
#[must_use]
pub fn normalize_channel(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("channel", op)) => Cow::Owned(format!("channel:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Normalize canonical `faber:mesh/<op>` routes onto `mesh:<op>`.
#[must_use]
pub fn normalize_mesh(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("mesh", op)) => Cow::Owned(format!("mesh:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Reset all filesystem-family state in canonical teardown order (advisory locks, then readers).
pub fn reset_fs() {
    crate::fs_lock::reset();
    crate::fs::reset_readers();
}

/// Reset all process-family state in canonical teardown order (argv, script path, then pool).
pub fn reset_process() {
    crate::process::reset_argv();
    crate::process::reset_script_path();
    crate::process_pool::reset_pool();
}

/// Reset all machine-family state in canonical teardown order (previous sample, then capability).
pub fn reset_machine() {
    crate::machine::reset_previous();
    crate::machine_capability::reset();
}
