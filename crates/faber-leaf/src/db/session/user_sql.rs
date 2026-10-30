//! Checked compilation for SQL supplied through the database leaf.

use std::cell::Cell;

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
        let previous = USER_SQL_POLICY.with(|policy| {
            policy.replace(UserSqlPolicy {
                deny_transaction_control: true,
                capture_insert,
                saw_insert: false,
            })
        });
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

pub(super) fn prepare<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<Statement<'a>> {
    let scope = UserSqlScope::enter(false);
    let result = connection.prepare(sql);
    drop(scope);
    result
}

pub(super) fn prepare_user<'a>(
    connection: &'a Connection,
    sql: &str,
) -> rusqlite::Result<(Statement<'a>, bool)> {
    let scope = UserSqlScope::enter(true);
    let result = connection.prepare(sql);
    let saw_insert = scope.finish();
    result.map(|statement| (statement, saw_insert))
}

pub(super) fn next<'rows, 'stmt>(
    rows: &'rows mut Rows<'stmt>,
) -> rusqlite::Result<Option<&'rows Row<'stmt>>> {
    let scope = UserSqlScope::enter(false);
    let result = rows.next();
    drop(scope);
    result
}
