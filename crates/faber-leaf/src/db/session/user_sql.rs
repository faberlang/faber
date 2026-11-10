//! Single-statement admission and transaction-control authorization for caller-supplied SQL.
//!
//! `session` installs one authorizer on its connection, then uses these prepare/step wrappers.
//! A thread-local policy distinguishes user work from the leaf's own begin/commit/rollback calls:
//! user scopes deny SQLite transaction and savepoint actions; the default scope allows them.
//! This requires connection work to stay on its owner thread. Scope guards restore the previous
//! policy, including during unwinding, so nested operations do not leak authorization state.
//!
//! A raw SQLite prepare locates the first statement's tail before the normal rusqlite prepare.
//! The tail is scanned without compiling or executing it, avoiding preparation-time effects from
//! a rejected second statement. The first statement is compiled twice on successful admission;
//! the probe runs with transaction control allowed and is not a side-effect-free validation pass.
//! The tail scanner tolerates whitespace, comments, empty semicolons, and complete quoted regions;
//! it is not a full SQL parser. Interior NULs, probe errors, and recognized extra content are
//! refused.
//!
//! Prepared writable SQL can also return an INSERT observation from initial authorization;
//! `prepared` uses it to admit returning-ID execution. Execution and every row step must reenter a
//! user scope because SQLite can automatically reprepare then. Errors remain rusqlite errors for
//! callers to classify into `DbFault`. No diagnostics, worker creation, or resource tokens live
//! here; preparation can consult database/schema files and has SQLite's prepare-time effects.

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::ptr;

use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Connection, Row, Rows, Statement};

// Policy is local to the executing thread, not a property stored on each connection. The session
// owner must use the wrappers even after initial compilation to cover SQLite automatic reprepare.
thread_local! {
    static USER_SQL_POLICY: Cell<UserSqlPolicy> = const { Cell::new(UserSqlPolicy::ALLOW) };
}

/// Current authorizer behavior, copied into and out of the thread-local scope guard.
#[derive(Clone, Copy)]
struct UserSqlPolicy {
    /// Deny explicit transaction/savepoint SQL while the leaf owns transaction boundaries.
    deny_transaction_control: bool,
    /// Record INSERT authorization events from this scope's initial preparation.
    capture_insert: bool,
    /// Sticky observation within this scope, excluding events attributed to a trigger or view.
    saw_insert: bool,
}

impl UserSqlPolicy {
    /// Baseline for leaf-owned transaction control and for the preliminary tail-boundary probe.
    const ALLOW: Self = Self {
        deny_transaction_control: false,
        capture_insert: false,
        saw_insert: false,
    };
}

/// Restore the enclosing authorizer policy on every exit, including panic unwinding.
struct UserSqlScope {
    /// Entire outer policy, including its INSERT observation; inner observations do not merge.
    previous: UserSqlPolicy,
}

impl UserSqlScope {
    /// Enter user authorization with a fresh optional INSERT capture.
    fn enter(capture_insert: bool) -> Self {
        Self::enter_policy(UserSqlPolicy {
            deny_transaction_control: true,
            capture_insert,
            saw_insert: false,
        })
    }

    /// Permit the probe's transaction-control compilation even when nested inside a user scope.
    fn enter_allowed() -> Self {
        Self::enter_policy(UserSqlPolicy::ALLOW)
    }

    /// Swap the whole policy, saving it for restoration rather than accumulating nested flags.
    fn enter_policy(policy: UserSqlPolicy) -> Self {
        let previous = USER_SQL_POLICY.with(|current| current.replace(policy));
        Self { previous }
    }

    /// Return this scope's INSERT evidence and restore the enclosing policy before returning.
    fn finish(self) -> bool {
        let saw_insert = USER_SQL_POLICY.with(|policy| policy.get().saw_insert);
        drop(self);
        saw_insert
    }
}

impl Drop for UserSqlScope {
    fn drop(&mut self) {
        USER_SQL_POLICY.with(|policy| policy.set(self.previous));
    }
}

/// Observe direct INSERT authorization when requested, and deny only transaction/savepoint actions.
///
/// `accessor = None` excludes events attributed to triggers/views; the observation is not a parsed
/// statement classification or proof of any affected row. Other SQLite actions remain allowed.
fn authorize(context: AuthContext<'_>) -> Authorization {
    USER_SQL_POLICY.with(|policy| {
        let mut current = policy.get();
        if current.capture_insert
            && context.accessor.is_none()
            && matches!(context.action, AuthAction::Insert { .. })
        {
            current.saw_insert = true;
            policy.set(current);
        }
        if current.deny_transaction_control
            && matches!(
                context.action,
                AuthAction::Transaction { .. } | AuthAction::Savepoint { .. }
            )
        {
            Authorization::Deny
        } else {
            Authorization::Allow
        }
    })
}

/// Replace this connection's authorizer with the owner-thread policy callback.
///
/// Install once before user work; calling the prepare wrappers without this hook does not enforce
/// transaction-control refusal. Does not chain any previous authorizer or itself validate SQL.
pub(super) fn install(connection: &Connection) {
    connection.authorizer(Some(authorize));
}

/// Run a synchronous operation with user transaction-control refusal enabled.
///
/// The connection must already have `install` applied and be used on this thread. Returns the
/// closure's value unchanged and restores policy on success or unwind; closure panics propagate.
/// Wrap execution as well as preparation because SQLite may recompile while executing.
pub(super) fn with_user_scope<T>(operation: impl FnOnce() -> T) -> T {
    let scope = UserSqlScope::enter(false);
    let result = operation();
    drop(scope);
    result
}

/// Temporarily allow all authorizer actions for the boundary probe, restoring any outer policy.
fn with_allowed_scope<T>(operation: impl FnOnce() -> T) -> T {
    let scope = UserSqlScope::enter_allowed();
    let result = operation();
    drop(scope);
    result
}

/// Probe for extra SQL, then compile the admitted statement under user authorization.
///
/// Requires an installed authorizer on the same owner thread. Returns a statement borrowing that
/// connection; the policy scope ends before return, so later execution must use `with_user_scope`
/// or `next`. No INSERT evidence is retained on this path.
///
/// # Errors
///
/// Returns `MultipleStatement` for tail content recognized by the scanner, a NUL-conversion error
/// for interior NULs, or provider errors from either compilation (including authorization denial).
/// The probe may have prepare-time effects even if the request is subsequently refused.
pub(super) fn prepare<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<Statement<'a>> {
    if with_allowed_scope(|| has_extra_statement(connection, sql))? {
        return Err(rusqlite::Error::MultipleStatement);
    }
    let scope = UserSqlScope::enter(false);
    let result = connection.prepare(sql);
    drop(scope);
    result
}

/// Compile like `prepare`, also returning direct INSERT authorization evidence.
///
/// The boolean is true if the second, user-policy compilation observed at least one INSERT event
/// without a trigger/view accessor. It describes initial preparation, not execution or affected
/// rows, and is not refreshed during automatic recompilation. The caller must retain the boolean
/// beside the statement and reenter user scope for execution/stepping.
///
/// # Errors
///
/// Same probe, NUL, compilation, and authorization failures as `prepare`; no evidence is returned
/// on failure. Requires the same installed-authorizer and owner-thread preconditions.
pub(super) fn prepare_user<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<(Statement<'a>, bool)> {
    if with_allowed_scope(|| has_extra_statement(connection, sql))? {
        return Err(rusqlite::Error::MultipleStatement);
    }
    let scope = UserSqlScope::enter(true);
    let result = connection.prepare(sql);
    let saw_insert = scope.finish();
    result.map(|statement| (statement, saw_insert))
}

/// Compile the first statement and report whether the tail scanner recognizes further content.
///
/// The tail is never compiled: preparing `PRAGMA foreign_keys = OFF` there would apply a pragma
/// even when refusing the request. SQLite determines the first boundary, preserving semicolons
/// inside its literals. The scanner then tolerates comments, whitespace, quoted regions, and empty
/// semicolons; it does not prove that every tolerated tail is syntactically valid SQL. The first
/// statement's own prepare-time effects are not prevented. Raw handles are finalized on both
/// success and failure; any finalize status is ignored because this probe never steps the handle.
fn has_extra_statement(connection: &Connection, sql: &str) -> rusqlite::Result<bool> {
    let sql = CString::new(sql)?;
    // SAFETY: the borrowed connection stays alive through prepare, error extraction, and finalize.
    // Its session owner does not access it concurrently or let any raw handle escape this probe.
    let database = unsafe { connection.handle() };
    let mut first = ptr::null_mut();
    let mut tail: *const std::os::raw::c_char = ptr::null();
    // SAFETY: `database` is the live connection above, `sql` is NUL-terminated and remains alive,
    // and `first`/`tail` are distinct writable output slots. Both return paths finalize `first`.
    let result = unsafe {
        rusqlite::ffi::sqlite3_prepare_v2(
            database,
            sql.as_ptr(),
            -1,
            ptr::addr_of_mut!(first),
            ptr::addr_of_mut!(tail),
        )
    };
    if result != rusqlite::ffi::SQLITE_OK {
        // Preserve the prepare diagnostic before finalization can replace SQLite's connection
        // error message. The error code is the raw prepare status, not finalize's status.
        let error = sqlite_error(connection, result);
        // SAFETY: SQLite either left `first` null or returned a handle that is
        // finalized here before propagating the prepare error.
        unsafe {
            rusqlite::ffi::sqlite3_finalize(first);
        }
        return Err(error);
    }
    // SAFETY: `tail` points into `sql`, a still-live NUL-terminated buffer, or
    // is null; the scan reads no further than that buffer's NUL.
    let has_extra =
        !tail.is_null() && tail_starts_statement(unsafe { CStr::from_ptr(tail) }.to_bytes());
    // SAFETY: SQLite created `first` above, and it is finalized exactly once.
    unsafe {
        rusqlite::ffi::sqlite3_finalize(first);
    }
    Ok(has_extra)
}

/// Whether the bytes after a first statement contain a token the scanner does not tolerate.
///
/// Byte-oriented to avoid slicing UTF-8 while locating ASCII delimiters. Complete quoted strings
/// and identifiers are skipped just like comments, even though they are not generally SQL trivia.
/// Doubled delimiters are recognized for single/double/backtick quotes; brackets end at the first
/// closing bracket. Unterminated quotes or block comments return true; a line comment may end at
/// EOF. Only the explicit ASCII cases below are skipped; this is not a complete SQLite tokenizer.
fn tail_starts_statement(tail: &[u8]) -> bool {
    let mut i = 0;
    while i < tail.len() {
        match tail[i] {
            b' ' | b'\t' | b'\r' | b'\n' | b';' => i += 1,
            b'-' if tail.get(i + 1) == Some(&b'-') => {
                i += 2;
                while i < tail.len() && tail[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if tail.get(i + 1) == Some(&b'*') => {
                i += 2;
                let mut closed = false;
                while i < tail.len() {
                    if tail[i] == b'*' && tail.get(i + 1) == Some(&b'/') {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return true;
                }
            }
            quote @ (b'\'' | b'"' | b'`') => {
                i += 1;
                let mut closed = false;
                while i < tail.len() {
                    if tail[i] == quote {
                        if tail.get(i + 1) == Some(&quote) {
                            i += 2; // doubled-quote escape
                            continue;
                        }
                        i += 1;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return true;
                }
            }
            b'[' => {
                i += 1;
                let mut closed = false;
                while i < tail.len() {
                    if tail[i] == b']' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

/// Copy the live connection's current message and combine it with the raw prepare status.
/// Call immediately after the failed probe, before finalization or another connection operation.
fn sqlite_error(connection: &Connection, code: std::os::raw::c_int) -> rusqlite::Error {
    // SAFETY: the live connection returns a valid SQLite error message string.
    let message = unsafe {
        CStr::from_ptr(rusqlite::ffi::sqlite3_errmsg(connection.handle()))
            .to_string_lossy()
            .into_owned()
    };
    rusqlite::Error::SqliteFailure(rusqlite::ffi::Error::new(code), Some(message))
}

/// Step rows under user policy, including any automatic SQLite recompilation.
///
/// `None` is EOF; a row borrows `rows` only until its next mutable use. Requires rows from a
/// connection with the authorizer installed on this owner thread. Provider errors pass through
/// unchanged, and the policy is restored before returning a row or error.
pub(super) fn next<'rows, 'stmt>(
    rows: &'rows mut Rows<'stmt>,
) -> rusqlite::Result<Option<&'rows Row<'stmt>>> {
    let scope = UserSqlScope::enter(false);
    let result = rows.next();
    drop(scope);
    result
}

#[cfg(test)]
#[path = "user_sql_test.rs"]
mod user_sql_test;
