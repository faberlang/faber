//! Receive-loop modes for retained SQLite transactions and writable statements.
//!
//! The connection owner enters here with its command receiver, cancellation state, and live-token
//! ledger. Idle accepts one-shot execute/query or begins a transaction/connection-prepared scope.
//! Nested loops retain actual `Transaction` and `Statement` borrows across requests; the ledger
//! retains only identities. Owner zero means connection-scoped statements, while a positive owner
//! names the active transaction. Arguments must agree with both that mode and the ledger entry.
//!
//! Connection-prepared mode rejects ordinary execute/query and transaction control until all
//! statements close. Transaction mode accepts prepared operations and explicit completion, but
//! rejects ordinary query/execute and nested begin. Completing a transaction invalidates all its
//! children, even if completion reports failure. Actual statements drop before completion.
//! SQLite-initiated rollback is detected after prepared execution so a stale token cannot silently
//! continue in autocommit mode.
//!
//! Returned-column SQL is refused by ordinary execute. The returning-ID path requires a captured
//! INSERT and zero or one integer row; any failure on that route in a transaction ends/rolls back
//! the transaction. Provider faults are preserved, and a failed commit/rollback only ends the
//! session if the connection remains in a transaction. Token/argument errors do not generally
//! end a mode. `user_sql` owns authorizer scopes; `session` owns parameter and row wire conversion.
//! Connection/path/receiver/state must come from the same owner; the caller
//! retains the ledger across nested scopes and resumes idle only after statement borrows unwind.
//! Replies can expose real file-backed writes; only transaction scope provides rollback.
//! Callbacks execute synchronously on the owner, outside registry locks, without panic isolation.

/// Focused ledger-retention probe shared with database tests.
#[cfg(test)]
pub(crate) use super::ledger::churn_active_count;
/// Active identity bookkeeping; SQLite resources themselves remain in these loops.
pub(super) use super::ledger::{TokenLedger, TokenState};

use super::super::fault::{DbFault, fault_error};
use super::super::registry::{SessionCommand, SessionState};
use super::super::{
    ROUTE_BEGIN, ROUTE_CLOSE, ROUTE_COMMIT, ROUTE_EXECUTE, ROUTE_NEXT, ROUTE_PREPARE,
    ROUTE_PREPARED_CLOSE, ROUTE_PREPARED_EXECUTE, ROUTE_PREPARED_RETURNING_ID, ROUTE_QUERY,
    ROUTE_ROLLBACK, ROUTE_TX_CLEANUP, Reply, ReplyCallback,
};
use super::{
    Incoming, QueryAction, bind_values, execute, next_reply, next_request, open_query, user_sql,
};
use crate::error::LeafError;
use crate::value::Arg;
#[cfg(test)]
use rusqlite::StatementStatus;
use rusqlite::types::{Value, ValueRef};
use rusqlite::{Connection, Statement, Transaction, TransactionBehavior, params_from_iter};
use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;

/// Retained writable statement and initial authorizer evidence, scoped to its connection owner.
struct PreparedStatement<'a> {
    /// Borrows the current connection or transaction; never moved into the registry.
    statement: Statement<'a>,
    /// True when initial preparation observed an INSERT without a trigger/view accessor.
    /// This is authorizer evidence, not an affected-row count, and automatic reprepare does not
    /// refresh it. Returning-ID execution additionally checks result shape at execution time.
    is_insert: bool,
}
/// Supported owned-transaction lock-acquisition behaviors; exclusive mode is not admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TxMode {
    /// Defer lock acquisition until SQLite needs it for a statement.
    Deferred,
    /// Request a write transaction when beginning, subject to the configured busy timeout.
    Immediate,
}

impl TxMode {
    /// Accept the exact title-case or lowercase mode at position one; other spellings are `Bind`.
    fn parse(args: &[Arg]) -> Result<Self, LeafError> {
        let Some(Arg::Str(mode)) = args.get(1) else {
            return Err(fault_error(DbFault::bind(
                ROUTE_BEGIN,
                "transaction mode must be Deferred or Immediate",
            )));
        };
        match mode.as_str() {
            "Deferred" | "deferred" => Ok(Self::Deferred),
            "Immediate" | "immediate" => Ok(Self::Immediate),
            _ => Err(fault_error(DbFault::bind(
                ROUTE_BEGIN,
                "transaction mode must be Deferred or Immediate",
            ))),
        }
    }

    /// Translate an admitted mode into the provider's matching transaction behavior.
    fn behavior(self) -> TransactionBehavior {
        match self {
            Self::Deferred => TransactionBehavior::Deferred,
            Self::Immediate => TransactionBehavior::Immediate,
        }
    }
}

/// Transition requested after the current idle/prepared receive scope unwinds its borrows.
pub(super) enum IdleAction {
    /// Resume idle processing after the connection-prepared scope ends or fails to open.
    Continue,
    /// Begin SQLite work for an allocated transaction token whose callback is still pending.
    EnterTransaction(BeginRequest),
    /// End the owner; `Some` is a close callback, `None` means no close success remains to send.
    Exit(Option<ReplyCallback>),
}

/// One accepted `db:begin` waiting to enter its transaction loop.
pub(super) struct BeginRequest {
    /// Allocated transaction identity; removed if beginning the SQLite transaction fails.
    pub(super) token: i64,
    /// Validated SQLite lock-acquisition policy.
    pub(super) mode: TxMode,
    /// Pending begin reply, answered only after the engine accepts or rejects the transaction.
    pub(super) reply: ReplyCallback,
}

#[cfg(test)]
static PREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static REPREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Reset the test-only count of prepare-path attempts, including rejected argument shapes.
#[cfg(test)]
pub(crate) fn reset_prepare_calls() {
    PREPARE_CALLS.store(0, Ordering::SeqCst);
}
/// Read prepare-path attempts; this does not count SQLite automatic internal recompilation.
#[cfg(test)]
pub(crate) fn prepare_call_count() -> usize {
    PREPARE_CALLS.load(Ordering::SeqCst)
}
/// Reset the test-only accumulated SQLite `RePrepare` status delta.
#[cfg(test)]
pub(crate) fn reset_reprepare_calls() {
    REPREPARE_CALLS.store(0, Ordering::SeqCst);
}
/// Read observed automatic recompiles from instrumented prepared execution paths.
#[cfg(test)]
pub(crate) fn reprepare_call_count() -> usize {
    REPREPARE_CALLS.load(Ordering::SeqCst)
}
/// Accumulate positive SQLite reprepare-status changes without treating counter reset as work.
#[cfg(test)]
fn record_reprepare(statement: &Statement<'_>, before: i32) {
    let delta = statement
        .get_status(StatementStatus::RePrepare)
        .saturating_sub(before);
    if delta > 0 {
        REPREPARE_CALLS.fetch_add(usize::try_from(delta).unwrap_or_default(), Ordering::SeqCst);
    }
}

/// Serve unborrowed-connection requests until shutdown or a mode transition is required.
///
/// `None` means shutdown/disconnect. Successful query exhaustion is remembered so repeated next
/// calls return done; execute/new query clears it. Begin allocates an identity before SQLite
/// begins, returning the still-owed callback to `transaction_loop`. Prepared scopes run nested
/// here so their statement borrows end before a transaction can be entered.
/// Idle accepts one-shot SQL and delegates a query's borrow scope to `session::open_query`;
/// neither that cursor nor a retained statement may overlap a new owned transaction.
pub(super) fn idle_loop(
    connection: &mut Connection,
    path: &str,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
    ledger: &mut TokenLedger,
) -> Option<IdleAction> {
    let mut exhausted = false;
    loop {
        let Incoming { route, args, reply } = next_request(commands, state)?;
        match route.as_str() {
            ROUTE_EXECUTE => {
                exhausted = false;
                reply(execute(connection, path, &args));
            }
            ROUTE_QUERY => {
                exhausted = false;
                match open_query(connection, path, &args, reply, commands, state) {
                    QueryAction::Idle => {}
                    QueryAction::Exhausted => exhausted = true,
                    QueryAction::Exit(callback) => return Some(IdleAction::Exit(callback)),
                }
            }
            ROUTE_NEXT => {
                if exhausted {
                    reply(Ok(next_reply(true, Reply::Nil)));
                } else {
                    reply(Err(fault_error(DbFault::closed(
                        ROUTE_NEXT,
                        "no active query",
                    ))));
                }
            }
            ROUTE_BEGIN => {
                let mode = match TxMode::parse(&args) {
                    Ok(mode) => mode,
                    Err(error) => {
                        reply(Err(error));
                        continue;
                    }
                };
                let token = match ledger.alloc(TokenState::Transaction) {
                    Ok(token) => token,
                    Err(error) => {
                        reply(Err(error));
                        continue;
                    }
                };
                return Some(IdleAction::EnterTransaction(BeginRequest {
                    token,
                    mode,
                    reply,
                }));
            }
            ROUTE_PREPARE => {
                return Some(prepared_connection_loop(
                    connection, commands, state, &args, reply, ledger,
                ));
            }
            ROUTE_PREPARED_EXECUTE | ROUTE_PREPARED_RETURNING_ID => reply(Err(fault_error(
                DbFault::closed(route.as_str(), "prepared statement is closed"),
            ))),
            ROUTE_PREPARED_CLOSE => reply(idle_prepared_close(&args, ledger)),
            ROUTE_COMMIT | ROUTE_ROLLBACK | ROUTE_TX_CLEANUP => {
                reply(idle_transaction_cleanup(&route, &args, ledger));
            }
            ROUTE_CLOSE => return Some(IdleAction::Exit(Some(reply))),
            _ => reply(Err(fault_error(DbFault::bind(
                &route,
                "unsupported session route",
            )))),
        }
    }
}

/// Hold all connection-owned statements in one borrow scope until empty or the session exits.
///
/// Accepts more preparations and interleaved prepared execution. Other database work is `Busy`,
/// preserving the retained statements instead of implicitly discarding/recompiling them.
fn prepared_connection_loop(
    connection: &mut Connection,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
    args: &[Arg],
    reply: ReplyCallback,
    ledger: &mut TokenLedger,
) -> IdleAction {
    // Retaining statements in this scope, rather than recompiling on each execute, preserves
    // SQLite's bound-program lifetime; emptying the map releases the connection back to idle.
    let mut prepared = HashMap::<i64, PreparedStatement<'_>>::new();
    let result = prepare_connection(connection, args, &mut prepared, ledger);
    if result.is_err() {
        reply(result);
        return IdleAction::Continue;
    }
    reply(result);
    loop {
        let Some(Incoming { route, args, reply }) = next_request(commands, state) else {
            return IdleAction::Exit(None);
        };
        match route.as_str() {
            ROUTE_PREPARE => reply(prepare_connection(connection, &args, &mut prepared, ledger)),
            ROUTE_PREPARED_EXECUTE | ROUTE_PREPARED_RETURNING_ID => reply(prepared_execute_inner(
                &route,
                &args,
                0,
                &mut prepared,
                ledger,
            )),
            ROUTE_PREPARED_CLOSE => {
                let result = prepared_close_inner(&args, 0, &mut prepared, ledger);
                let empty = prepared.is_empty();
                reply(result);
                if empty {
                    return IdleAction::Continue;
                }
            }
            ROUTE_EXECUTE | ROUTE_QUERY | ROUTE_NEXT | ROUTE_BEGIN | ROUTE_COMMIT
            | ROUTE_ROLLBACK | ROUTE_TX_CLEANUP => reply(Err(fault_error(DbFault::busy(
                &route,
                "prepared statement is active on this connection",
            )))),
            ROUTE_CLOSE => {
                drop(prepared);
                return IdleAction::Exit(Some(reply));
            }
            _ => reply(Err(fault_error(DbFault::bind(
                &route,
                "unsupported prepared route",
            )))),
        }
    }
}

/// Accept an integer statement token absent from an idle ledger as already cleaned up.
///
/// This path checks arity and statement type but not the owner argument; absence includes closed,
/// foreign, and never-issued tokens because the ledger keeps no tombstones.
fn idle_prepared_close(args: &[Arg], ledger: &mut TokenLedger) -> Result<Reply, LeafError> {
    if args.len() != 3 {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARED_CLOSE,
            "expected connection, owner and statement",
        )));
    }
    let Some(Arg::Int(token)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARED_CLOSE,
            "statement token must be an integer",
        )));
    };
    if ledger.state(*token).is_none() {
        return Ok(Reply::Unit);
    }
    Err(fault_error(DbFault::closed(
        ROUTE_PREPARED_CLOSE,
        "prepared statement is not active",
    )))
}

/// Begin and retain an owned transaction while servicing its prepared/control requests.
///
/// Answers the pending begin callback, then validates owner and resource tokens per operation.
/// Returns true when the outer owner may resume idle; false requests session teardown. Shutdown,
/// close, or a connection left outside autocommit after failed completion ends this mode. Dropping
/// a live transaction uses rusqlite's rollback-on-drop policy. Close replies from this mode occur
/// after dropping statements/transaction but before the outer owner drops the connection.
/// Provider failures are delivered through callbacks with source paths on transaction control;
/// prepared compilation/execution failures generally lack a source path. A returning-ID failure
/// ends this transaction even when it is only a bad owner/token/argument, not an engine failure.
pub(super) fn transaction_loop(
    connection: &mut Connection,
    path: &str,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
    begin: BeginRequest,
    ledger: &mut TokenLedger,
) -> bool {
    let BeginRequest { token, mode, reply } = begin;
    let transaction = match connection.transaction_with_behavior(mode.behavior()) {
        Ok(transaction) => transaction,
        Err(error) => {
            ledger.close_transaction(token);
            reply(Err(fault_error(DbFault::sqlite(
                ROUTE_BEGIN,
                Some(path.to_owned()),
                &error,
            ))));
            return true;
        }
    };
    reply(Ok(Reply::Int(token)));
    let mut prepared = HashMap::<i64, PreparedStatement<'_>>::new();
    loop {
        let Some(Incoming { route, args, reply }) = next_request(commands, state) else {
            drop(prepared);
            drop(transaction);
            ledger.close_transaction(token);
            return false;
        };
        match route.as_str() {
            ROUTE_PREPARE => reply(prepare_transaction(
                &transaction,
                token,
                &args,
                &mut prepared,
                ledger,
            )),
            ROUTE_PREPARED_EXECUTE | ROUTE_PREPARED_RETURNING_ID => {
                let result = prepared_execute_inner(&route, &args, token, &mut prepared, ledger);
                if transaction.is_autocommit() {
                    // The engine already rolled this transaction back, for
                    // example an `INSERT OR ROLLBACK` conflict. The token and
                    // its prepared statements end here, so a later statement
                    // cannot run in autocommit and silently commit outside
                    // the transaction.
                    drop(prepared);
                    drop(transaction);
                    ledger.close_transaction(token);
                    reply(result);
                    return true;
                }
                // Returning-ID validation happens after stepping may have mutated the database;
                // rollback is essential to avoid accepting a write whose result failed admission.
                if route == ROUTE_PREPARED_RETURNING_ID && result.is_err() {
                    drop(prepared);
                    let rollback = transaction.rollback();
                    ledger.close_transaction(token);
                    reply(result);
                    // A failed rollback ends the session only when the
                    // transaction really survived it; the consumed
                    // transaction already retried the rollback on drop.
                    return rollback.is_ok() || connection.is_autocommit();
                }
                reply(result);
            }
            ROUTE_PREPARED_CLOSE => {
                reply(prepared_close_inner(&args, token, &mut prepared, ledger));
            }
            ROUTE_EXECUTE | ROUTE_QUERY | ROUTE_NEXT | ROUTE_BEGIN => {
                reply(Err(fault_error(DbFault::busy(
                    route.as_str(),
                    "transaction requires a prepared statement operation",
                ))));
            }
            ROUTE_COMMIT => {
                if let Err(error) = validate_transaction_token(token, &args, ROUTE_COMMIT, ledger) {
                    reply(Err(error));
                    continue;
                }
                // Finalize all borrowed statements before consuming the transaction. Their token
                // entries are invalidated together even when SQLite refuses the commit.
                drop(prepared);
                let result = transaction.commit().map(|()| Reply::Unit).map_err(|error| {
                    fault_error(DbFault::sqlite(ROUTE_COMMIT, Some(path.to_owned()), &error))
                });
                ledger.close_transaction(token);
                let committed = result.is_ok();
                reply(result);
                // A failed commit must not kill the owner: the transaction is
                // consumed and its drop already attempted the rollback. The
                // session continues whenever the connection left the
                // transaction, and an owner that must end removes its own
                // registry entry instead of stranding it.
                return committed || connection.is_autocommit();
            }
            ROUTE_ROLLBACK | ROUTE_TX_CLEANUP => {
                if let Err(error) = validate_transaction_token(token, &args, route.as_str(), ledger)
                {
                    reply(Err(error));
                    continue;
                }
                drop(prepared);
                let result = transaction
                    .rollback()
                    .map(|()| Reply::Unit)
                    .map_err(|error| {
                        fault_error(DbFault::sqlite(
                            route.as_str(),
                            Some(path.to_owned()),
                            &error,
                        ))
                    });
                ledger.close_transaction(token);
                let rolled_back = result.is_ok();
                reply(result);
                return rolled_back || connection.is_autocommit();
            }
            ROUTE_CLOSE => {
                drop(prepared);
                drop(transaction);
                ledger.close_transaction(token);
                reply(Ok(Reply::Unit));
                return false;
            }
            _ => reply(Err(fault_error(DbFault::bind(
                route.as_str(),
                "unsupported transaction route",
            )))),
        }
    }
}

/// Compile a writable connection-owned statement and publish its resource token only on success.
///
/// Requires owner zero in the opener. Parameters are bound on later executions; the statement
/// and INSERT evidence remain in the map. Preparation faults have no recorded source path.
fn prepare_connection<'a>(
    connection: &'a Connection,
    args: &[Arg],
    prepared: &mut HashMap<i64, PreparedStatement<'a>>,
    ledger: &mut TokenLedger,
) -> Result<Reply, LeafError> {
    #[cfg(test)]
    PREPARE_CALLS.fetch_add(1, Ordering::SeqCst);
    let sql = prepare_sql(args, 0, ROUTE_PREPARE)?;
    let (statement, is_insert) = user_sql::prepare_user(connection, &sql)
        .map_err(|error| fault_error(DbFault::prepare(ROUTE_PREPARE, None, &error)))?;
    if statement.readonly() {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARE,
            "prepared statement must be writable",
        )));
    }
    let token = ledger.alloc(TokenState::Prepared { owner: 0 })?;
    prepared.insert(
        token,
        PreparedStatement {
            statement,
            is_insert,
        },
    );
    Ok(Reply::Int(token))
}

/// Compile a writable statement borrowing the active transaction and record its owner token.
///
/// Validates the opener owner against the current transaction, then retains statement/INSERT
/// evidence under a new token. Readonly SQL is `Bind`; compiler/authorizer errors are `Prepare`.
fn prepare_transaction<'a>(
    transaction: &'a Transaction<'a>,
    owner: i64,
    args: &[Arg],
    prepared: &mut HashMap<i64, PreparedStatement<'a>>,
    ledger: &mut TokenLedger,
) -> Result<Reply, LeafError> {
    #[cfg(test)]
    PREPARE_CALLS.fetch_add(1, Ordering::SeqCst);
    let sql = prepare_sql(args, owner, ROUTE_PREPARE)?;
    let (statement, is_insert) = user_sql::prepare_user(transaction, &sql)
        .map_err(|error| fault_error(DbFault::prepare(ROUTE_PREPARE, None, &error)))?;
    if statement.readonly() {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARE,
            "prepared statement must be writable",
        )));
    }
    let token = ledger.alloc(TokenState::Prepared { owner })?;
    prepared.insert(
        token,
        PreparedStatement {
            statement,
            is_insert,
        },
    );
    Ok(Reply::Int(token))
}

/// Extract SQL only after checking three-position shape and agreement with the current owner token.
fn prepare_sql(args: &[Arg], owner: i64, route: &str) -> Result<String, LeafError> {
    if args.len() != 3 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected connection, owner and SQL",
        )));
    }
    let Some(Arg::Int(given_owner)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(
            route,
            "owner token must be an integer",
        )));
    };
    if *given_owner != owner {
        return Err(fault_error(DbFault::closed(
            route,
            "prepared owner token is not active",
        )));
    }
    let Some(Arg::Str(sql)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(route, "SQL must be a string")));
    };
    Ok(sql.clone())
}

/// Validate mode/owner/token, convert fresh parameters, and execute the retained statement.
///
/// Normal execution rejects returned columns before stepping and reports a saturated count.
/// Returning-ID requires a transaction owner and delegates stricter shape checks. The caller
/// decides whether any result requires rollback or token invalidation; this function does neither.
/// Prepared-map entries and ledger states must agree on this owner; this function does not repair
/// disagreement. Each execution supplies all parameters anew; bindings are not a cross-call API.
fn prepared_execute_inner(
    route: &str,
    args: &[Arg],
    owner: i64,
    prepared: &mut HashMap<i64, PreparedStatement<'_>>,
    ledger: &TokenLedger,
) -> Result<Reply, LeafError> {
    if args.len() != 4 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected connection, owner, statement and parameters",
        )));
    }
    let Some(Arg::Int(given_owner)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(
            route,
            "owner token must be an integer",
        )));
    };
    let Some(Arg::Int(statement_token)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(
            route,
            "statement token must be an integer",
        )));
    };
    if *given_owner != owner {
        return Err(fault_error(DbFault::closed(
            route,
            "prepared owner token is not active",
        )));
    }
    if ledger.state(*statement_token) != Some(TokenState::Prepared { owner }) {
        return Err(fault_error(DbFault::closed(
            route,
            "prepared statement is not active",
        )));
    }
    let Some(entry) = prepared.get_mut(statement_token) else {
        return Err(fault_error(DbFault::closed(
            route,
            "prepared statement is closed",
        )));
    };
    if entry.statement.readonly() {
        return Err(fault_error(DbFault::bind(
            route,
            "prepared statement must be writable",
        )));
    }
    let Some(Arg::List(params)) = args.get(3) else {
        return Err(fault_error(DbFault::bind(
            route,
            "parameters must be a list",
        )));
    };
    let values = bind_values(route, params.clone())?;
    if route == ROUTE_PREPARED_RETURNING_ID {
        if owner == 0 {
            return Err(fault_error(DbFault::bind(
                route,
                "prepared_returning_id requires an active transaction",
            )));
        }
        return prepared_returning_id(entry, route, &values);
    }
    if entry.statement.column_count() != 0 {
        return Err(fault_error(DbFault::bind(
            route,
            "execute does not accept returned columns; use execute_returning_id in a transaction",
        )));
    }
    #[cfg(test)]
    let reprepare_before = entry.statement.get_status(StatementStatus::RePrepare);
    let execution =
        user_sql::with_user_scope(|| entry.statement.execute(params_from_iter(values.iter())));
    #[cfg(test)]
    record_reprepare(&entry.statement, reprepare_before);
    let count = execution.map_err(|error| fault_error(DbFault::sqlite(route, None, &error)))?;
    Ok(rows_changed(count))
}

/// Execute captured INSERT SQL returning exactly one column and at most one integer row.
///
/// No rows yield `returned_id = nil` and `rows_changed = 0`; one row yields its selected integer
/// (including zero/negative values) and count one, not a last-insert-rowid lookup. A second step
/// proves completion/no extra row and surfaces late SQLite errors. Non-integer cells are
/// `Admission`; wrong statement/column/multiple-row shape is `Bind`. The caller rolls back errors.
/// `rows_changed` on this special path is the admitted row count (zero or one), not SQLite's
/// total-change count; trigger side effects and other affected rows are not represented.
fn prepared_returning_id(
    entry: &mut PreparedStatement<'_>,
    route: &str,
    values: &[Value],
) -> Result<Reply, LeafError> {
    #[cfg(test)]
    let reprepare_before = entry.statement.get_status(StatementStatus::RePrepare);
    let result = (|| {
        if !entry.is_insert {
            return Err(fault_error(DbFault::bind(
                route,
                "prepared_returning_id requires an INSERT statement",
            )));
        }
        if entry.statement.column_count() != 1 {
            return Err(fault_error(DbFault::bind(
                route,
                "RETURNING id requires exactly one returned column",
            )));
        }
        let mut rows =
            user_sql::with_user_scope(|| entry.statement.query(params_from_iter(values.iter())))
                .map_err(|error| fault_error(DbFault::sqlite(route, None, &error)))?;
        let returned_id = match user_sql::next(&mut rows) {
            Ok(Some(row)) => match row
                .get_ref(0)
                .map_err(|error| fault_error(DbFault::sqlite(route, None, &error)))?
            {
                ValueRef::Integer(value) => Reply::Int(value),
                _ => {
                    return Err(fault_error(DbFault::admission(
                        route,
                        None,
                        Some("RETURNING".to_owned()),
                        "integer",
                        "non-integer",
                        "RETURNING value must be an integer",
                    )));
                }
            },
            Ok(None) => Reply::Nil,
            Err(error) => return Err(fault_error(DbFault::sqlite(route, None, &error))),
        };
        // A RETURNING row alone does not prove the write completed: stepping again detects
        // multiple results and deferred execution errors before reporting success.
        if user_sql::next(&mut rows)
            .map_err(|error| fault_error(DbFault::sqlite(route, None, &error)))?
            .is_some()
        {
            return Err(fault_error(DbFault::bind(
                route,
                "RETURNING id requires exactly one returned row",
            )));
        }
        Ok(Reply::Map(vec![
            (
                "rows_changed".to_owned(),
                Reply::Int(i64::from(returned_id != Reply::Nil)),
            ),
            ("returned_id".to_owned(), returned_id),
        ]))
    })();
    #[cfg(test)]
    record_reprepare(&entry.statement, reprepare_before);
    result
}

/// Remove one retained statement after validating owner and ledger state, then forget its token.
///
/// Unknown tokens are `Closed` in this active mode, unlike idle cleanup's absent-token success.
/// Dropping the removed statement finalizes its SQLite resources; no explicit finalization error
/// is reported to the caller.
fn prepared_close_inner(
    args: &[Arg],
    owner: i64,
    prepared: &mut HashMap<i64, PreparedStatement<'_>>,
    ledger: &mut TokenLedger,
) -> Result<Reply, LeafError> {
    if args.len() != 3 {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARED_CLOSE,
            "expected connection, owner and statement",
        )));
    }
    let Some(Arg::Int(given_owner)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARED_CLOSE,
            "owner token must be an integer",
        )));
    };
    let Some(Arg::Int(token)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(
            ROUTE_PREPARED_CLOSE,
            "statement token must be an integer",
        )));
    };
    if *given_owner != owner {
        return Err(fault_error(DbFault::closed(
            ROUTE_PREPARED_CLOSE,
            "prepared owner token is not active",
        )));
    }
    match ledger.state(*token) {
        Some(TokenState::Prepared { owner: token_owner }) if token_owner == owner => {}
        Some(_) => {
            return Err(fault_error(DbFault::closed(
                ROUTE_PREPARED_CLOSE,
                "prepared token belongs to another owner",
            )));
        }
        None => {
            return Err(fault_error(DbFault::closed(
                ROUTE_PREPARED_CLOSE,
                "prepared statement was never issued",
            )));
        }
    }
    prepared.remove(token);
    ledger.close_prepared(*token);
    Ok(Reply::Unit)
}

/// Refuse commit of absent transactions, but accept absent-token rollback/cleanup as idempotent.
///
/// Idle has no actual transaction to complete. Live ledger entries still fail rather than being
/// interpreted as cleanup authority, including statement tokens. Absence is not issuance proof.
fn idle_transaction_cleanup(
    route: &str,
    args: &[Arg],
    ledger: &mut TokenLedger,
) -> Result<Reply, LeafError> {
    if args.len() != 2 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected connection and transaction",
        )));
    }
    let Some(Arg::Int(token)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(
            route,
            "transaction token must be an integer",
        )));
    };
    match ledger.state(*token) {
        None if route == ROUTE_COMMIT => Err(fault_error(DbFault::closed(
            route,
            "transaction is no longer active",
        ))),
        None => Ok(Reply::Unit),
        Some(TokenState::Transaction) => Err(fault_error(DbFault::closed(
            route,
            "transaction is no longer active",
        ))),
        Some(_) => Err(fault_error(DbFault::closed(
            route,
            "token is not a transaction",
        ))),
    }
}

/// Require two positions and the currently active transaction entry, not just an integer token.
fn validate_transaction_token(
    token: i64,
    args: &[Arg],
    route: &str,
    ledger: &TokenLedger,
) -> Result<(), LeafError> {
    if args.len() != 2 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected connection and transaction",
        )));
    }
    let Some(Arg::Int(given)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(
            route,
            "transaction token must be an integer",
        )));
    };
    if *given != token || ledger.state(token) != Some(TokenState::Transaction) {
        return Err(fault_error(DbFault::closed(
            route,
            "transaction is not active",
        )));
    }
    Ok(())
}

/// Encode a changed-row count as a one-field map, saturating counts above `i64::MAX`.
pub(super) fn rows_changed(count: usize) -> Reply {
    Reply::Map(vec![(
        "rows_changed".to_owned(),
        Reply::Int(i64::try_from(count).unwrap_or(i64::MAX)),
    )])
}
