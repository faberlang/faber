//! Checked compilation for SQL supplied through the database leaf.

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::ptr;

use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Connection, Row, Rows, Statement};

thread_local! {
    static USER_SQL_POLICY: Cell<UserSqlPolicy> = const { Cell::new(UserSqlPolicy::ALLOW) };
}

#[derive(Clone, Copy)]
struct UserSqlPolicy {
    deny_transaction_control: bool,
    capture_insert: bool,
    saw_insert: bool,
}

impl UserSqlPolicy {
    const ALLOW: Self = Self {
        deny_transaction_control: false,
        capture_insert: false,
        saw_insert: false,
    };
}

struct UserSqlScope {
    previous: UserSqlPolicy,
}

impl UserSqlScope {
    fn enter(capture_insert: bool) -> Self {
        Self::enter_policy(UserSqlPolicy {
            deny_transaction_control: true,
            capture_insert,
            saw_insert: false,
        })
    }

    fn enter_allowed() -> Self {
        Self::enter_policy(UserSqlPolicy::ALLOW)
    }

    fn enter_policy(policy: UserSqlPolicy) -> Self {
        let previous = USER_SQL_POLICY.with(|current| current.replace(policy));
        Self { previous }
    }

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

pub(super) fn install(connection: &Connection) {
    connection.authorizer(Some(authorize));
}

pub(super) fn with_user_scope<T>(operation: impl FnOnce() -> T) -> T {
    let scope = UserSqlScope::enter(false);
    let result = operation();
    drop(scope);
    result
}

fn with_allowed_scope<T>(operation: impl FnOnce() -> T) -> T {
    let scope = UserSqlScope::enter_allowed();
    let result = operation();
    drop(scope);
    result
}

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

/// Compile the first statement and report whether SQL follows it.
///
/// The tail is only scanned for trivia, never compiled: preparing a tail like
/// `PRAGMA foreign_keys = OFF` applies the pragma on this connection as a side
/// effect of the rejection. SQLite itself finds the tail boundary, so
/// semicolons inside the first statement's literals cannot mislead the split;
/// the scan then skips what cannot begin another statement — whitespace,
/// `--` and `/* */` comments, complete string literals and quoted identifiers
/// (with doubled-quote escapes), and empty `;` statements.
fn has_extra_statement(connection: &Connection, sql: &str) -> rusqlite::Result<bool> {
    let sql = CString::new(sql)?;
    // SAFETY: the connection remains alive for this call and SQLite only stores
    // the returned handle for the duration of this checked compilation.
    let database = unsafe { connection.handle() };
    let mut first = ptr::null_mut();
    let mut tail: *const std::os::raw::c_char = ptr::null();
    // SAFETY: `sql` is a NUL-terminated string, all output pointers are valid,
    // and the prepared handle is finalized below.
    let result = unsafe {
        rusqlite::ffi::sqlite3_prepare_v2(database, sql.as_ptr(), -1, &mut first, &mut tail)
    };
    if result != rusqlite::ffi::SQLITE_OK {
        // SAFETY: SQLite either left `first` null or returned a handle that is
        // finalized here before propagating the prepare error.
        unsafe {
            rusqlite::ffi::sqlite3_finalize(first);
        }
        return Err(sqlite_error(connection, result));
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

/// Whether the bytes after a first complete statement begin another one.
///
/// Byte-oriented by design: SQL text is scanned exactly as SQLite tokenizes
/// it, and every position the scan advances to is a token boundary, never the
/// middle of a multi-byte character. Unterminated comments or quoted regions
/// count as trailing content and refuse the SQL.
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

fn sqlite_error(connection: &Connection, code: std::os::raw::c_int) -> rusqlite::Error {
    // SAFETY: the live connection returns a valid SQLite error message string.
    let message = unsafe {
        CStr::from_ptr(rusqlite::ffi::sqlite3_errmsg(connection.handle()))
            .to_string_lossy()
            .into_owned()
    };
    rusqlite::Error::SqliteFailure(rusqlite::ffi::Error::new(code), Some(message))
}

pub(super) fn next<'rows, 'stmt>(
    rows: &'rows mut Rows<'stmt>,
) -> rusqlite::Result<Option<&'rows Row<'stmt>>> {
    let scope = UserSqlScope::enter(false);
    let result = rows.next();
    drop(scope);
    result
}

#[cfg(test)]
mod user_sql_test {
    use super::*;

    /// Refused multi-statement SQL must be detected without compiling the tail
    /// on the live connection: preparing `PRAGMA foreign_keys = OFF` applies
    /// the pragma, so the old tail compilation silently flipped connection
    /// state as a side effect of the rejection.
    #[test]
    fn extra_statement_detection_does_not_compile_the_tail_on_the_connection() {
        let connection = Connection::open_in_memory().expect("in-memory database");
        connection
            .pragma_update(None, "foreign_keys", true)
            .expect("enable foreign keys");

        let error = prepare(&connection, "SELECT 1; PRAGMA foreign_keys = OFF")
            .expect_err("multi-statement SQL must be refused");
        assert!(
            matches!(error, rusqlite::Error::MultipleStatement),
            "expected MultipleStatement, got {error:?}"
        );

        let foreign_keys: bool = connection
            .pragma_query_value(None, "foreign_keys", |row| row.get(0))
            .expect("read foreign_keys");
        assert!(
            foreign_keys,
            "refused SQL must leave connection pragmas untouched"
        );

        // Trivia after the first statement is still one statement.
        prepare(&connection, "SELECT 1; -- trailing comment\n")
            .expect("trailing comment is not a second statement");
    }
}
