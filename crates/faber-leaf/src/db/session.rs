//! Lexical SQLite execution and incremental query decoding on a connection owner.
//!
//! `registry` moves a configured `Connection` and bounded command receiver into `run_session`.
//! This worker publishes its thread identity, installs the user-SQL authorizer, and enters the
//! idle/transaction/prepared modes coordinated by `prepared`. `ledger` tracks live tokens; it
//! does not hold SQLite objects. Rows borrow a statement which borrows the connection, so query
//! processing stays in a nested receive loop rather than storing self-referential resources.
//!
//! Execute accepts SQL plus a parameter list and returns a changed-row count. Readonly query
//! open returns ordered column metadata, then `next` returns ordered typed cells one row at a
//! time. Duplicate labels and invalid UTF-8 text fail admission; no lossy text replacement occurs.
//! Parameter conversion rejects non-finite reals and non-SQL carriers before provider execution.
//! Active queries refuse conflicting operations instead of silently replacing their cursor.
//!
//! Callbacks execute on this owner and may block it; panics are not caught. Cancellation is
//! checked before each received request. Normal mode exit drops borrowed SQLite values before
//! leaving their scope, then detaches ended sessions and drains outstanding queued callbacks.
//! The facade in `crate::db` owns argument-count checks and synchronous/asynchronous admission.

mod ledger;
mod prepared;
mod user_sql;

use super::fault::{DbFault, fault_error};
use super::registry::{SessionCommand, SessionState};
use super::{
    ROUTE_BEGIN, ROUTE_CLOSE, ROUTE_EXECUTE, ROUTE_NEXT, ROUTE_PREPARE, ROUTE_PREPARED_EXECUTE,
    ROUTE_PREPARED_RETURNING_ID, ROUTE_QUERY, Reply, ReplyCallback,
};
use crate::error::LeafError;
use crate::value::Arg;
use rusqlite::types::{Value, ValueRef};
use rusqlite::{Connection, Rows, Statement, params_from_iter};
use std::collections::BTreeSet;
use std::sync::mpsc::Receiver;

/// Outcome after the nested query loop releases its statement and rows.
pub(super) enum QueryAction {
    /// Opening/stepping failed; return to idle without a retained end-of-query marker.
    Idle,
    /// End of rows was observed successfully; idle can keep returning `done = true`.
    Exhausted,
    /// End the owner; `Some` is a close callback still owed success, `None` is shutdown/disconnect.
    Exit(Option<ReplyCallback>),
}

/// The next request a session loop should execute.
pub(super) struct Incoming {
    /// Facade-recognized route name; the current mode still decides whether it is allowed.
    pub(super) route: String,
    /// Full positional arguments, including connection identity at index zero.
    pub(super) args: Vec<Arg>,
    /// Callback responsibility transferred from the receive queue to the current mode.
    pub(super) reply: ReplyCallback,
}

/// Wait for the next request a session loop should execute, refusing to run
/// anything after cancellation.
///
/// `sqlite3_interrupt` aborts only statements that already started, so a
/// session cancelled while its owner is busy must observe the flag before
/// every statement: a queued commit is answered with a cancellation error
/// instead of running. The check is not atomic with a returned request starting in SQLite.
/// `None` means shutdown or channel disconnection; cancelled requests are answered with a generic
/// `Cancelled` error and skipped while waiting for the next command.
pub(super) fn next_request(
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
) -> Option<Incoming> {
    loop {
        match commands.recv().ok()? {
            SessionCommand::Shutdown => return None,
            SessionCommand::Request { route, args, reply } => {
                if state.is_cancelled() {
                    reply(Err(LeafError::cancelled("db")));
                    continue;
                }
                return Some(Incoming { route, args, reply });
            }
        }
    }
}

/// Own a connection until close, shutdown, disconnect, or unrecoverable transaction exit.
///
/// Must run on its dedicated worker with the matching registry handle/state/receiver. Replies
/// and queued-error callbacks run here without isolation. The connection is consumed, token
/// history is local, and no SQLite object escapes this call.
pub(crate) fn run_session(
    handle: i64,
    state: &SessionState,
    mut connection: Connection,
    path: &str,
    commands: &Receiver<SessionCommand>,
) {
    state.set_owner(std::thread::current().id());
    user_sql::install(&connection);
    let mut ledger = prepared::TokenLedger::default();
    let mut closed_by_request = false;
    loop {
        let Some(action) = prepared::idle_loop(&mut connection, path, commands, state, &mut ledger)
        else {
            break;
        };
        match action {
            prepared::IdleAction::Continue => {}
            prepared::IdleAction::EnterTransaction(begin) => {
                if !prepared::transaction_loop(
                    &mut connection,
                    path,
                    commands,
                    state,
                    begin,
                    &mut ledger,
                ) {
                    break;
                }
            }
            prepared::IdleAction::Exit(callback) => {
                drop(connection);
                if let Some(callback) = callback {
                    closed_by_request = true;
                    callback(Ok(Reply::Unit));
                }
                break;
            }
        }
    }
    if !closed_by_request {
        // The owner ended without a close reply: its registry entry must not
        // outlive the worker, or the handle answers with a stale session.
        super::registry::detach_session(handle);
    }
    // Requests accepted behind the last processed command still own their
    // reply callbacks; each is answered exactly once before the receiver
    // drops them.
    super::registry::drain_unanswered(commands, state);
}

/// Focused probe for checking that token teardown retains no closed-resource history.
#[cfg(test)]
pub(crate) use prepared::churn_active_count as token_ledger_churn_active_count;
/// Test-only preparation/recompilation instrumentation from retained-statement execution.
#[cfg(test)]
pub(crate) use prepared::{
    prepare_call_count, reprepare_call_count, reset_prepare_calls, reset_reprepare_calls,
};

/// Run one unretained statement, rejecting returned columns before any stepping occurs.
///
/// Receives the facade's three-position execute opener. Returns a saturated `rows_changed` map;
/// shape/parameter errors are `Bind` and provider errors retain the database path and SQLite facts.
pub(super) fn execute(
    connection: &Connection,
    path: &str,
    args: &[Arg],
) -> Result<Reply, LeafError> {
    let (sql, params) = query_arguments(ROUTE_EXECUTE, args)?;
    let values = bind_values(ROUTE_EXECUTE, params)?;
    let mut statement = user_sql::prepare(connection, &sql).map_err(|error| {
        fault_error(DbFault::sqlite(
            ROUTE_EXECUTE,
            Some(path.to_owned()),
            &error,
        ))
    })?;
    if statement.column_count() != 0 {
        return Err(fault_error(DbFault::bind(
            ROUTE_EXECUTE,
            "execute does not accept returned columns",
        )));
    }
    let changed = user_sql::with_user_scope(|| statement.execute(params_from_iter(values.iter())))
        .map_err(|error| {
            fault_error(DbFault::sqlite(
                ROUTE_EXECUTE,
                Some(path.to_owned()),
                &error,
            ))
        })?;
    Ok(prepared::rows_changed(changed))
}

/// Validate a readonly query and enter its nested receive loop, owning the initial callback.
///
/// Initial success reports column metadata, not a first row. Every early error answers `reply`
/// before returning `Idle`. On success, the call remains active until rows end, stepping fails,
/// or close/shutdown releases the cursor; `QueryAction` tells the enclosing idle loop what remains.
pub(super) fn open_query(
    connection: &mut Connection,
    path: &str,
    args: &[Arg],
    reply: ReplyCallback,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
) -> QueryAction {
    let (sql, params) = match query_arguments(ROUTE_QUERY, args) {
        Ok(values) => values,
        Err(error) => {
            reply(Err(error));
            return QueryAction::Idle;
        }
    };
    let values = match bind_values(ROUTE_QUERY, params) {
        Ok(values) => values,
        Err(error) => {
            reply(Err(error));
            return QueryAction::Idle;
        }
    };
    let statement = match user_sql::prepare(connection, &sql) {
        Ok(statement) => statement,
        Err(error) => {
            reply(Err(fault_error(DbFault::prepare(
                ROUTE_QUERY,
                Some(path.to_owned()),
                &error,
            ))));
            return QueryAction::Idle;
        }
    };
    if !statement.readonly() {
        reply(Err(fault_error(DbFault::bind(
            ROUTE_QUERY,
            "query route requires a readonly statement",
        ))));
        return QueryAction::Idle;
    }
    let columns = match column_metadata(&statement, path) {
        Ok(columns) => columns,
        Err(error) => {
            reply(Err(error));
            return QueryAction::Idle;
        }
    };
    run_query(path, statement, &values, columns, reply, commands, state)
}

/// Hold the statement/rows borrow across commands, advancing only on `db:next`.
///
/// Metadata success precedes row stepping, so later provider/admission errors belong to the next
/// callback. Close returns its callback outward so the connection can be dropped by the owner.
fn run_query(
    path: &str,
    mut statement: Statement<'_>,
    values: &[Value],
    columns: Vec<String>,
    reply: ReplyCallback,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
) -> QueryAction {
    let mut rows =
        match user_sql::with_user_scope(|| statement.query(params_from_iter(values.iter()))) {
            Ok(rows) => rows,
            Err(error) => {
                reply(Err(fault_error(DbFault::sqlite(
                    ROUTE_QUERY,
                    Some(path.to_owned()),
                    &error,
                ))));
                return QueryAction::Idle;
            }
        };
    // Publish metadata separately so consumers can establish their schema before accepting any
    // row. The cursor remains borrowed here, and only subsequent `next` commands step it.
    reply(Ok(query_metadata_reply(columns)));
    let mut ordinal = 0_i64;
    loop {
        let Some(Incoming { route, args, reply }) = next_request(commands, state) else {
            drop(rows);
            drop(statement);
            return QueryAction::Exit(None);
        };
        match route.as_str() {
            ROUTE_NEXT => {
                if let Err(error) = super::handle_argument(ROUTE_NEXT, &args) {
                    reply(Err(error));
                    continue;
                }
                match next_query_row(&mut rows, &mut ordinal, path) {
                    Ok(Some(row)) => reply(Ok(next_reply(false, row))),
                    Ok(None) => {
                        drop(rows);
                        drop(statement);
                        reply(Ok(next_reply(true, Reply::Nil)));
                        return QueryAction::Exhausted;
                    }
                    Err(error) => {
                        drop(rows);
                        drop(statement);
                        reply(Err(error));
                        return QueryAction::Idle;
                    }
                }
            }
            // A second operation would compete with the live Rows borrow and could invalidate
            // the consumer's cursor. Preserve it and refuse the conflicting request instead.
            ROUTE_EXECUTE
            | ROUTE_QUERY
            | ROUTE_BEGIN
            | ROUTE_PREPARE
            | ROUTE_PREPARED_EXECUTE
            | ROUTE_PREPARED_RETURNING_ID => reply(Err(fault_error(DbFault::busy(
                route.as_str(),
                "a query is active on this connection",
            )))),
            ROUTE_CLOSE => {
                drop(rows);
                drop(statement);
                return QueryAction::Exit(Some(reply));
            }
            _ => reply(Err(fault_error(DbFault::bind(
                route.as_str(),
                "unsupported active-query route",
            )))),
        }
    }
}

/// Step once; `None` is EOF, and the zero-based ordinal advances only after successful decoding.
fn next_query_row(
    rows: &mut Rows<'_>,
    ordinal: &mut i64,
    path: &str,
) -> Result<Option<Reply>, LeafError> {
    let Some(row) = user_sql::next(rows)
        .map_err(|error| fault_error(DbFault::sqlite(ROUTE_NEXT, Some(path.to_owned()), &error)))?
    else {
        return Ok(None);
    };
    let reply = row_reply(row, *ordinal, path)?;
    *ordinal += 1;
    Ok(Some(reply))
}

/// Clone SQL and parameters from the three-position opener; facade validation owns the handle.
fn query_arguments(route: &str, args: &[Arg]) -> Result<(String, Vec<Arg>), LeafError> {
    if args.len() != 3 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected connection, SQL and parameters",
        )));
    }
    let Some(Arg::Str(sql)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(route, "SQL must be a string")));
    };
    let Some(Arg::List(params)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(
            route,
            "parameters must be a list",
        )));
    };
    Ok((sql.clone(), params.clone()))
}

/// Convert positional SQL parameters in order, preserving null, integer, real, text, and blob.
///
/// Empty lists bind no parameters. Non-finite floats, booleans, and collection carriers return
/// `Bind` before SQLite runs. Parameter-count/name validation remains with rusqlite.
pub(super) fn bind_values(route: &str, params: Vec<Arg>) -> Result<Vec<Value>, LeafError> {
    params
        .into_iter()
        .map(|value| match value {
            Arg::Nil => Ok(Value::Null),
            Arg::Int(value) => Ok(Value::Integer(value)),
            Arg::Float(value) if value.is_finite() => Ok(Value::Real(value)),
            Arg::Float(_) => Err(fault_error(DbFault::bind(
                route,
                "non-finite real parameter",
            ))),
            Arg::Str(value) => Ok(Value::Text(value)),
            Arg::Bytes(value) => Ok(Value::Blob(value)),
            Arg::Bool(_) | Arg::Strs(_) | Arg::Map(_) | Arg::List(_) => Err(fault_error(
                DbFault::bind(route, "parameter must be null, integer, real, text or blob"),
            )),
        })
        .collect()
}

/// Capture result labels in ordinal order and reject exact duplicate strings.
///
/// No case folding or renaming is applied: schema admission above this wire sees the SQL labels
/// as written by SQLite. Duplicate-label faults have a column but no row because no row was read.
fn column_metadata(statement: &Statement<'_>, path: &str) -> Result<Vec<String>, LeafError> {
    let names = statement
        .column_names()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    for name in &names {
        if !seen.insert(name.as_str()) {
            let mut fault = DbFault::admission(
                ROUTE_QUERY,
                None,
                Some(name.clone()),
                "unique column label",
                "duplicate column label",
                format!("duplicate query column label in {path}"),
            );
            fault.source = Some(path.to_owned());
            return Err(fault_error(fault));
        }
    }
    Ok(names)
}

/// Encode ordered names and zero-based ordinals, saturating ordinals above `i64::MAX`.
fn query_metadata_reply(columns: Vec<String>) -> Reply {
    Reply::Map(vec![(
        "columns".to_owned(),
        Reply::List(
            columns
                .into_iter()
                .enumerate()
                .map(|(index, name)| {
                    Reply::Map(vec![
                        ("name".to_owned(), Reply::Str(name)),
                        (
                            "ordinal".to_owned(),
                            Reply::Int(i64::try_from(index).unwrap_or(i64::MAX)),
                        ),
                    ])
                })
                .collect(),
        ),
    )])
}

/// Pack a cursor response; callers supply nil when done, otherwise an ordered cell list.
///
/// This constructor preserves both inputs without checking that they form a consistent pair.
pub(super) fn next_reply(done: bool, row: Reply) -> Reply {
    Reply::Map(vec![
        ("done".to_owned(), Reply::Bool(done)),
        ("row".to_owned(), row),
    ])
}

/// Decode each SQLite cell in column order, preserving the provider storage class in its tag.
fn row_reply(row: &rusqlite::Row<'_>, ordinal: i64, path: &str) -> Result<Reply, LeafError> {
    let column_count = row.as_ref().column_count();
    let mut cells = Vec::with_capacity(column_count);
    for index in 0..column_count {
        let name = row.as_ref().column_name(index).unwrap_or("<unknown>");
        let value = row.get_ref(index).map_err(|error| {
            fault_error(DbFault::sqlite(ROUTE_NEXT, Some(path.to_owned()), &error))
        })?;
        cells.push(cell_reply(value, ordinal, name, path)?);
    }
    Ok(Reply::List(cells))
}

/// Copy a provider cell into a `kind`/`value` map, with SQL NULL encoded as `null` plus nil.
///
/// Invalid UTF-8 text returns `Admission` with source, zero-based row ordinal, and column label.
/// Reals are copied as supplied by SQLite; the finite-value restriction applies to input binding.
fn cell_reply(
    value: ValueRef<'_>,
    ordinal: i64,
    column: &str,
    path: &str,
) -> Result<Reply, LeafError> {
    let (kind, value) = match value {
        ValueRef::Null => ("null", Reply::Nil),
        ValueRef::Integer(value) => ("integer", Reply::Int(value)),
        ValueRef::Real(value) => ("real", Reply::Float(value)),
        ValueRef::Text(bytes) => {
            let text = std::str::from_utf8(bytes).map_err(|error| {
                let mut fault = DbFault::admission(
                    ROUTE_NEXT,
                    Some(ordinal),
                    Some(column.to_owned()),
                    "UTF-8 text",
                    "invalid UTF-8",
                    format!("{path}: {error}"),
                );
                fault.source = Some(path.to_owned());
                fault_error(fault)
            })?;
            ("text", Reply::Str(text.to_owned()))
        }
        ValueRef::Blob(bytes) => ("blob", Reply::Bytes(bytes.to_owned())),
    };
    Ok(Reply::Map(vec![
        ("kind".to_owned(), Reply::Str(kind.to_owned())),
        ("value".to_owned(), value),
    ]))
}
