//! Persistent SQLite owner and DB1 query decoding.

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
use std::sync::Arc;
use std::sync::mpsc::Receiver;

pub(super) enum QueryAction {
    Idle,
    Exhausted,
    Exit(Option<ReplyCallback>),
}

/// The next request a session loop should execute.
pub(super) struct Incoming {
    pub(super) route: String,
    pub(super) args: Vec<Arg>,
    pub(super) reply: ReplyCallback,
}

/// Wait for the next request a session loop should execute, refusing to run
/// anything after cancellation.
///
/// `sqlite3_interrupt` aborts only statements that already started, so a
/// session cancelled while its owner is busy must observe the flag before
/// every statement: a queued commit is answered with a cancellation error
/// instead of running.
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

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn run_session(
    handle: i64,
    state: Arc<SessionState>,
    connection: Connection,
    path: String,
    commands: Receiver<SessionCommand>,
) {
    state.set_owner(std::thread::current().id());
    let mut connection = connection;
    user_sql::install(&connection);
    let mut ledger = prepared::TokenLedger::default();
    let mut closed_by_request = false;
    loop {
        let Some(action) =
            prepared::idle_loop(&mut connection, &path, &commands, &state, &mut ledger)
        else {
            break;
        };
        match action {
            prepared::IdleAction::Continue => {}
            prepared::IdleAction::EnterTransaction(begin) => {
                if !prepared::transaction_loop(
                    &mut connection,
                    &path,
                    &commands,
                    &state,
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
    super::registry::drain_unanswered(&commands, &state);
}

#[cfg(test)]
pub(crate) use prepared::churn_active_count as token_ledger_churn_active_count;
#[cfg(test)]
pub(crate) use prepared::{
    prepare_call_count, reprepare_call_count, reset_prepare_calls, reset_reprepare_calls,
};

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
    run_query(path, statement, values, columns, reply, commands, state)
}

#[allow(clippy::needless_pass_by_value)]
fn run_query(
    path: &str,
    mut statement: Statement<'_>,
    values: Vec<Value>,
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

fn column_metadata(statement: &Statement<'_>, path: &str) -> Result<Vec<String>, LeafError> {
    let names = statement
        .column_names()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    for name in &names {
        if !seen.insert(name.clone()) {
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
pub(super) fn next_reply(done: bool, row: Reply) -> Reply {
    Reply::Map(vec![
        ("done".to_owned(), Reply::Bool(done)),
        ("row".to_owned(), row),
    ])
}
fn row_reply(row: &rusqlite::Row<'_>, ordinal: i64, path: &str) -> Result<Reply, LeafError> {
    let mut cells = Vec::with_capacity(row.as_ref().column_count());
    for index in 0..row.as_ref().column_count() {
        let name = row.as_ref().column_name(index).unwrap_or("<unknown>");
        let value = row.get_ref(index).map_err(|error| {
            fault_error(DbFault::sqlite(ROUTE_NEXT, Some(path.to_owned()), &error))
        })?;
        cells.push(cell_reply(value, ordinal, name, path)?);
    }
    Ok(Reply::List(cells))
}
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
