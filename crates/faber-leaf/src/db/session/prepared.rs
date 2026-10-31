//! Transaction and prepared-statement owner modes.

#[cfg(test)]
pub(crate) use super::ledger::churn_active_count;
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

struct PreparedStatement<'a> {
    statement: Statement<'a>,
    is_insert: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TxMode {
    Deferred,
    Immediate,
}

impl TxMode {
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
    fn behavior(self) -> TransactionBehavior {
        match self {
            Self::Deferred => TransactionBehavior::Deferred,
            Self::Immediate => TransactionBehavior::Immediate,
        }
    }
}

pub(super) enum IdleAction {
    Continue,
    EnterTransaction(BeginRequest),
    Exit(Option<ReplyCallback>),
}

/// One accepted `db:begin` waiting to enter its transaction loop.
pub(super) struct BeginRequest {
    pub(super) token: i64,
    pub(super) mode: TxMode,
    pub(super) reply: ReplyCallback,
}

#[cfg(test)]
static PREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static REPREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) fn reset_prepare_calls() {
    PREPARE_CALLS.store(0, Ordering::SeqCst);
}
#[cfg(test)]
pub(crate) fn prepare_call_count() -> usize {
    PREPARE_CALLS.load(Ordering::SeqCst)
}
#[cfg(test)]
pub(crate) fn reset_reprepare_calls() {
    REPREPARE_CALLS.store(0, Ordering::SeqCst);
}
#[cfg(test)]
pub(crate) fn reprepare_call_count() -> usize {
    REPREPARE_CALLS.load(Ordering::SeqCst)
}
#[cfg(test)]
fn record_reprepare(statement: &Statement<'_>, before: i32) {
    let delta = statement
        .get_status(StatementStatus::RePrepare)
        .saturating_sub(before);
    if delta > 0 {
        REPREPARE_CALLS.fetch_add(delta as usize, Ordering::SeqCst);
    }
}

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

fn prepared_connection_loop(
    connection: &mut Connection,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
    args: &[Arg],
    reply: ReplyCallback,
    ledger: &mut TokenLedger,
) -> IdleAction {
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

pub(super) fn rows_changed(count: usize) -> Reply {
    Reply::Map(vec![(
        "rows_changed".to_owned(),
        Reply::Int(i64::try_from(count).unwrap_or(i64::MAX)),
    )])
}
