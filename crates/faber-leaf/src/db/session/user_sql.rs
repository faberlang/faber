//! Scoped SQLite authorization for SQL received over the database wire.
//!
//! A connection authorizer consults thread-local policy on the dedicated session owner. User
//! compilation and stepping deny transaction/savepoint actions so SQL cannot bypass the lexical
//! transaction/token modes in `prepared`. Internal BEGIN/COMMIT/ROLLBACK run outside that scope.
//! This is a targeted ownership guard, not a general SQL sandbox: other authorizer actions pass.
//!
//! A capture scope also records top-level INSERT authorization to qualify the returning-ID path;
//! trigger/view accessor actions do not set that flag. Scopes restore the prior policy on drop,
//! including nested calls and unwinding. Wrappers return rusqlite errors unchanged for the caller
//! to classify. Stepping is scoped as well as preparation because SQLite may recompile a statement.

use std::cell::Cell;

use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Connection, Row, Rows, Statement};

// Policy is thread-local because the installed callback runs synchronously on the owner thread.
thread_local! {
    static USER_SQL_POLICY: Cell<UserSqlPolicy> = const { Cell::new(UserSqlPolicy::ALLOW) };
}

/// Per-thread authorization state; outside a user scope all actions are allowed.
#[derive(Clone, Copy)]
struct UserSqlPolicy {
    /// Refuse Transaction and Savepoint actions while user SQL compiles or steps.
    deny_transaction_control: bool,
    /// Record INSERT actions without an accessor during initial user-statement preparation.
    capture_insert: bool,
    /// Accumulated INSERT evidence for this scope only, not an SQL text-prefix heuristic.
    saw_insert: bool,
}

impl UserSqlPolicy {
    /// Default for owner-controlled transaction commands executed outside user scopes.
    const ALLOW: Self = Self {
        deny_transaction_control: false,
        capture_insert: false,
        saw_insert: false,
    };
}

/// Restore-on-drop policy override; nested scopes retain the entire previous capture state.
struct UserSqlScope {
    previous: UserSqlPolicy,
}

impl UserSqlScope {
    /// Begin a guarded operation, optionally capturing INSERT authorization.
    fn enter(capture_insert: bool) -> Self {
        let previous = USER_SQL_POLICY.with(|policy| {
            policy.replace(UserSqlPolicy {
                deny_transaction_control: true,
                capture_insert,
                saw_insert: false,
            })
        });
        Self { previous }
    }

    /// Read this scope's capture result, then restore the enclosing policy.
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

/// Deny only ownership-bypassing transaction control; optionally observe non-accessor INSERTs.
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

/// Install the policy callback on a connection before processing any user request.
///
/// Replaces any prior authorizer. The caller must keep compilation and stepping on the same
/// owner thread and use the scoped wrappers; installation alone leaves the default policy open.
pub(super) fn install(connection: &Connection) {
    connection.authorizer(Some(authorize));
}

/// Run an operation while denying user transaction/savepoint actions; restore policy on return.
///
/// Returns the closure's result unchanged and does not catch its panic. Use around execute/query
/// as well as initial compilation to guard any automatic statement recompilation.
pub(super) fn with_user_scope<T>(operation: impl FnOnce() -> T) -> T {
    let scope = UserSqlScope::enter(false);
    let result = operation();
    drop(scope);
    result
}

/// Compile SQL under the ownership guard, borrowing the supplied connection on success.
///
/// Returns provider compilation/authorization errors unchanged; does not bind or step the result.
pub(super) fn prepare<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<Statement<'a>> {
    let scope = UserSqlScope::enter(false);
    let result = connection.prepare(sql);
    drop(scope);
    result
}

/// Compile guarded SQL and return the statement plus captured top-level INSERT evidence.
///
/// `false` means no such authorizer action was observed, not that the statement is readonly.
/// Compilation errors are returned unchanged; the caller separately checks writable/result shape.
pub(super) fn prepare_user<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<(Statement<'a>, bool)> {
    let scope = UserSqlScope::enter(true);
    let result = connection.prepare(sql);
    let saw_insert = scope.finish();
    result.map(|statement| (statement, saw_insert))
}

/// Step rows under the ownership guard, including any SQLite automatic recompile.
///
/// Returns a borrowed row, `None` at EOF, or the provider error unchanged. The row cannot outlive
/// the mutable rows borrow. Authorization policy is restored before the caller receives it.
pub(super) fn next<'rows, 'stmt>(
    rows: &'rows mut Rows<'stmt>,
) -> rusqlite::Result<Option<&'rows Row<'stmt>>> {
    let scope = UserSqlScope::enter(false);
    let result = rows.next();
    drop(scope);
    result
}
