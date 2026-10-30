//! Persistent SQLite owner and lexical query state.

use super::fault::{DbFault, fault_error};
use super::registry::SessionCommand;
use super::{ROUTE_CLOSE, ROUTE_EXECUTE, ROUTE_NEXT, ROUTE_QUERY, Reply, ReplyCallback};
use crate::error::LeafError;
use crate::value::Arg;
use rusqlite::types::{Value, ValueRef};
use rusqlite::{Connection, Statement, params_from_iter};
use std::collections::BTreeSet;
use std::sync::mpsc::Receiver;

enum IdleAction {
    Continue,
    Exhausted,
    Exit(Option<ReplyCallback>),
}

enum QueryAction {
    Idle,
    Exhausted,
    Exit(Option<ReplyCallback>),
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn run_session(
    connection: Connection,
    path: String,
    commands: Receiver<SessionCommand>,
) {
    let mut connection = connection;
    let mut exhausted = false;
    loop {
        let Ok(command) = commands.recv() else {
            break;
        };
        match command {
            SessionCommand::Shutdown => break,
            SessionCommand::Request { route, args, reply } => {
                let action = handle_idle_request(
                    &mut connection,
                    &path,
                    &commands,
                    &route,
                    &args,
                    reply,
                    &mut exhausted,
                );
                match action {
                    IdleAction::Continue => {}
                    IdleAction::Exhausted => exhausted = true,
                    IdleAction::Exit(callback) => {
                        drop(connection);
                        if let Some(callback) = callback {
                            callback(Ok(Reply::Unit));
                        }
                        break;
                    }
                }
            }
        }
    }
}

fn handle_idle_request(
    connection: &mut Connection,
    path: &str,
    commands: &Receiver<SessionCommand>,
    route: &str,
    args: &[Arg],
    reply: ReplyCallback,
    exhausted: &mut bool,
) -> IdleAction {
    match route {
        ROUTE_EXECUTE => {
            *exhausted = false;
            let result = execute(connection, path, args);
            reply(result);
            IdleAction::Continue
        }
        ROUTE_QUERY => {
            *exhausted = false;
            match open_query(connection, path, args, reply, commands) {
                QueryAction::Idle => IdleAction::Continue,
                QueryAction::Exhausted => IdleAction::Exhausted,
                QueryAction::Exit(callback) => IdleAction::Exit(callback),
            }
        }
        ROUTE_NEXT => {
            if *exhausted {
                reply(Ok(next_reply(true, Reply::Nil)));
            } else {
                reply(Err(fault_error(DbFault::closed(
                    ROUTE_NEXT,
                    "no active query",
                ))));
            }
            IdleAction::Continue
        }
        ROUTE_CLOSE => IdleAction::Exit(Some(reply)),
        _ => {
            reply(Err(fault_error(DbFault::bind(
                route,
                "unsupported session route",
            ))));
            IdleAction::Continue
        }
    }
}

fn open_query(
    connection: &mut Connection,
    path: &str,
    args: &[Arg],
    reply: ReplyCallback,
    commands: &Receiver<SessionCommand>,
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
    let statement = match connection.prepare(&sql) {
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
    run_query(path, statement, values, columns, reply, commands)
}

#[allow(clippy::needless_pass_by_value)]
fn run_query(
    path: &str,
    mut statement: Statement<'_>,
    values: Vec<Value>,
    columns: Vec<String>,
    reply: ReplyCallback,
    commands: &Receiver<SessionCommand>,
) -> QueryAction {
    let mut rows = match statement.query(params_from_iter(values.iter())) {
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
    reply(Ok(query_metadata_reply(columns)));
    let mut ordinal = 0_i64;
    loop {
        let Ok(command) = commands.recv() else {
            drop(rows);
            drop(statement);
            return QueryAction::Exit(None);
        };
        match command {
            SessionCommand::Shutdown => {
                drop(rows);
                drop(statement);
                return QueryAction::Exit(None);
            }
            SessionCommand::Request { route, args, reply } => match route.as_str() {
                ROUTE_NEXT => {
                    if let Err(error) = super::handle_argument(ROUTE_NEXT, &args) {
                        reply(Err(error));
                        continue;
                    }
                    match rows.next() {
                        Ok(Some(row)) => match row_reply(row, ordinal, path) {
                            Ok(reply_value) => {
                                ordinal += 1;
                                reply(Ok(next_reply(false, reply_value)));
                            }
                            Err(error) => {
                                let result = Err(error);
                                drop(rows);
                                drop(statement);
                                reply(result);
                                return QueryAction::Idle;
                            }
                        },
                        Ok(None) => {
                            let result = Ok(next_reply(true, Reply::Nil));
                            drop(rows);
                            drop(statement);
                            reply(result);
                            return QueryAction::Exhausted;
                        }
                        Err(error) => {
                            let result = Err(fault_error(DbFault::sqlite(
                                ROUTE_NEXT,
                                Some(path.to_owned()),
                                &error,
                            )));
                            drop(rows);
                            drop(statement);
                            reply(result);
                            return QueryAction::Idle;
                        }
                    }
                }
                ROUTE_EXECUTE | ROUTE_QUERY => {
                    reply(Err(fault_error(DbFault::busy(
                        route.as_str(),
                        "a query is active on this connection",
                    ))));
                }
                ROUTE_CLOSE => {
                    drop(rows);
                    drop(statement);
                    return QueryAction::Exit(Some(reply));
                }
                _ => reply(Err(fault_error(DbFault::bind(
                    route.as_str(),
                    "unsupported active-query route",
                )))),
            },
        }
    }
}

fn execute(connection: &Connection, path: &str, args: &[Arg]) -> Result<Reply, LeafError> {
    let (sql, params) = query_arguments(ROUTE_EXECUTE, args)?;
    let values = bind_values(ROUTE_EXECUTE, params)?;
    let changed = connection
        .execute(&sql, params_from_iter(values.iter()))
        .map_err(|error| {
            fault_error(DbFault::sqlite(
                ROUTE_EXECUTE,
                Some(path.to_owned()),
                &error,
            ))
        })?;
    let rows_changed = i64::try_from(changed).map_err(|_| {
        fault_error(DbFault::new(
            "Execute",
            ROUTE_EXECUTE,
            Some("affected row count exceeded i64".to_owned()),
        ))
    })?;
    Ok(Reply::Map(vec![(
        "rows_changed".to_owned(),
        Reply::Int(rows_changed),
    )]))
}

fn query_arguments(route: &str, args: &[Arg]) -> Result<(String, Vec<Arg>), LeafError> {
    let Some(Arg::Str(sql)) = args.get(1) else {
        return Err(fault_error(DbFault::bind(route, "SQL must be a string")));
    };
    let Some(Arg::List(params)) = args.get(2) else {
        return Err(fault_error(DbFault::bind(
            route,
            "parameters must be a list",
        )));
    };
    if args.len() != 3 {
        return Err(fault_error(DbFault::bind(
            route,
            "expected handle, SQL and parameters",
        )));
    }
    Ok((sql.clone(), params.clone()))
}

fn bind_values(route: &str, params: Vec<Arg>) -> Result<Vec<Value>, LeafError> {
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

fn next_reply(done: bool, row: Reply) -> Reply {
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
