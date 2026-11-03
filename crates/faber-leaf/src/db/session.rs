//! Persistent SQLite connection ownership, incremental queries, and value conversion.
//!
//! `registry` transfers a configured connection and bounded command receiver to `run_session`.
//! This module installs the user-SQL authorizer and coordinates the receive loops in `prepared`:
//! idle, retained writable statements, and owned transactions. Query mode lives here because
//! `Rows` borrows its statement, which in turn borrows the connection. Nested lexical scopes keep
//! those objects on one owner thread rather than storing self-referential objects in a registry.
//!
//! Inputs are owned positional `Arg` requests and one-shot reply callbacks. Outputs are column
//! metadata, ordered typed cells, changed-row counts, or `LeafError` failures retaining `DbFault`.
//! The caller supplies the matching connection/path/receiver/cancellation state; connection
//! identity was checked by the facade. The token ledger accompanies every prepared-mode transition.
//! A query publishes unique, case-sensitive column labels before any row; every emitted row must
//! still match those labels and encode text as UTF-8. Application-schema admission is elsewhere.
//!
//! SQL can read/write database files and block on SQLite. Query/row errors end the cursor, not the
//! session; busy-mode refusals leave it intact. Shutdown or close unwinds outstanding borrows.
//! Cancellation is checked at dequeue, not atomically with SQLite execution. Callbacks run on the
//! owner without panic isolation; teardown drains only requests already visible in the queue.
//! `user_sql` owns compilation/step policy and `fault` owns the database error wire.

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

/// Resume policy after the query scope has released its rows and statement.
pub(super) enum QueryAction {
    /// No active cursor after failed admission or stepping; a subsequent next is `Closed`.
    Idle,
    /// Normal EOF; the idle loop may acknowledge repeated next requests as done.
    Exhausted,
    /// End the owner; `Some` holds a close reply still owed after dropping the connection.
    /// `None` means shutdown or channel disconnection, with no pending close acknowledgement.
    Exit(Option<ReplyCallback>),
}

/// One dequeued, uncancelled request whose callback is now the current loop's responsibility.
pub(super) struct Incoming {
    /// Facade-recognized exact route name; the active mode may still refuse it.
    pub(super) route: String,
    /// Full positional opener, retaining the connection handle at position zero.
    pub(super) args: Vec<Arg>,
    /// One completion sink; invoke outside registry locks and do not retain borrowed SQLite data.
    pub(super) reply: ReplyCallback,
}

/// Wait for a request, answering and skipping requests observed after cancellation.
///
/// Returns `None` on shutdown or sender disconnection. `sqlite3_interrupt` only aborts work
/// already started, so the sticky flag also refuses queued commits. This check is per dequeue,
/// not per SQLite call, and cancellation can race work that has already passed the check.
/// Refusal callbacks execute here and must neither block indefinitely nor panic.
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

/// Own a configured connection until close, shutdown, disconnection, or unrecoverable completion.
///
/// `handle` must name the registry entry sharing `state` and `commands`. Publish the current
/// thread for synchronous-reentry checks before any reply, then install the authorizer once.
/// Mode loops answer provider failures through callbacks rather than returning them here.
/// Normal idle/query close drops the connection before answering; transaction-mode close
/// answers inside its loop before the connection is dropped. Other exits detach the entry.
/// Requests visible during the final drain are refused; senders racing that drain are not joined.
/// Callbacks must return promptly and must not panic; unwinding is not caught by this owner.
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
    // Close from idle/query mode must acknowledge only after the connection has been dropped;
    // transaction mode performs its own close reply and returns through the other exit path.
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
    // The final drain preserves callbacks already queued behind the last command. A sender clone
    // can still race the drain, so this does not guarantee delivery for concurrent late admission.
    super::registry::drain_unanswered(commands, state);
}

/// Test-only view of the ledger's retained entry count after repeated resource teardown.
#[cfg(test)]
pub(crate) use prepared::churn_active_count as token_ledger_churn_active_count;
/// Test-only instrumentation for explicit preparation attempts and SQLite automatic recompiles.
#[cfg(test)]
pub(crate) use prepared::{
    prepare_call_count, reprepare_call_count, reset_prepare_calls, reset_reprepare_calls,
};

/// Execute one SQL statement with positional parameters while the connection is idle.
///
/// Returns a saturated `rows_changed` count. SQL with any returned columns is refused before
/// execution, including writable RETURNING statements; readonly statements without columns are
/// not separately refused here. Requires an installed authorizer and no active cursor/transaction.
///
/// # Errors
///
/// Returns `Bind` for argument/value/result-column mismatches and classified provider faults for
/// preparation, authorization, or execution failure. No transaction rollback is added here.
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

/// Admit a readonly statement, then serve its cursor until EOF, failure, or owner exit.
///
/// Answers `reply` once with metadata or an opening error. Unique labels and SQLite's readonly
/// flag are checked before publishing metadata; parameter binding precedes the reply, but stepping
/// and its errors occur on subsequent next requests. Empty results still publish their columns.
/// The connection and receiver must belong to the current owner with the authorizer installed.
/// Returns a mode transition rather than an error: argument, preparation, binding, and metadata
/// failures are delivered through `reply` and leave the owner idle.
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

/// Retain a statement/rows borrow while accepting next and close requests on the same owner.
///
/// Row or provider failure releases both borrows and returns idle; EOF records exhaustion.
/// Conflicting query/execute/begin/prepare work is `Busy`; other unsupported controls are `Bind`.
/// A malformed next opener is refused without advancing or discarding the cursor.
fn run_query(
    path: &str,
    mut statement: Statement<'_>,
    values: &[Value],
    columns: Vec<String>,
    reply: ReplyCallback,
    commands: &Receiver<SessionCommand>,
    state: &SessionState,
) -> QueryAction {
    let published_columns = columns;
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
    // Publish before stepping so consumers can establish their column mapping even for no rows.
    // A later automatic SQLite reprepare can change that mapping; next_query_row checks it again.
    reply(Ok(query_metadata_reply(&published_columns)));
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
                match next_query_row(&mut rows, &mut ordinal, &published_columns, path) {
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

/// Step once and copy a row only if its ordered labels still match the published metadata.
///
/// `None` means EOF; `ordinal` advances only after complete cell conversion succeeds. The
/// caller discards the cursor on any error, so partial rows never cross the wire.
fn next_query_row(
    rows: &mut Rows<'_>,
    ordinal: &mut i64,
    published_columns: &[String],
    path: &str,
) -> Result<Option<Reply>, LeafError> {
    let Some(row) = user_sql::next(rows)
        .map_err(|error| fault_error(DbFault::sqlite(ROUTE_NEXT, Some(path.to_owned()), &error)))?
    else {
        return Ok(None);
    };
    // SQLite can automatically recompile on a schema change between metadata publication and
    // stepping. Refuse changed labels/order rather than decode cells against stale metadata.
    let observed_columns = row
        .as_ref()
        .column_names()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if observed_columns != published_columns {
        let mut fault = DbFault::admission(
            ROUTE_NEXT,
            Some(*ordinal),
            None,
            &format!(
                "{} columns matching published metadata",
                published_columns.len()
            ),
            &format!("{} columns: {observed_columns:?}", observed_columns.len()),
            format!("query row shape changed after metadata was published for {path}"),
        );
        fault.source = Some(path.to_owned());
        return Err(fault_error(fault));
    }
    let reply = row_reply(row, *ordinal, path)?;
    *ordinal += 1;
    Ok(Some(reply))
}

/// Clone SQL and the positional parameter list from exactly three arguments.
///
/// Position zero is reserved for the connection handle and is validated by the facade, not here.
/// Empty SQL/lists are passed on to SQLite; this check only establishes the wire shape.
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

/// Convert an owned parameter list to SQLite values without executing or binding a statement.
///
/// Order is preserved, empty input means no supplied bindings, and nil means SQL NULL.
/// Booleans and aggregate values are not coerced; only finite floating-point inputs are accepted.
/// Returns `Bind` under `route` on unsupported values. SQLite checks parameter counts later.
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

/// Copy ordered labels and refuse exact duplicates before metadata is published.
///
/// Empty labels are allowed if unique; matching is case-sensitive, with no normalization.
/// Duplicate labels produce an `Admission` fault with source/column but no row ordinal.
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

/// Encode labels in SQLite order with zero-based, saturating integer ordinals.
/// An empty input produces an empty `columns` list, not nil.
fn query_metadata_reply(columns: &[String]) -> Reply {
    Reply::Map(vec![(
        "columns".to_owned(),
        Reply::List(
            columns
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    Reply::Map(vec![
                        ("name".to_owned(), Reply::Str(name.clone())),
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
/// Encode the cursor envelope; callers pair done with a nil row and otherwise supply a cell list.
/// This constructor does not enforce that relationship or inspect the supplied row.
pub(super) fn next_reply(done: bool, row: Reply) -> Reply {
    Reply::Map(vec![
        ("done".to_owned(), Reply::Bool(done)),
        ("row".to_owned(), row),
    ])
}
/// Copy all cells in result order, carrying the row ordinal into conversion failures.
/// No partial row is returned; failure to read a cell retains SQLite/source facts.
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
/// Encode one SQLite storage class as a `kind`/`value` map without application-type coercion.
///
/// NULL stays nil, blobs are copied verbatim, and text must decode as UTF-8 or return `Admission`
/// with the zero-based row and column label. Reals are passed through without a finite-value check.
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
