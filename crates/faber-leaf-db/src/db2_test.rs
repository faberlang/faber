//! DB2 persistent transaction and prepared-statement contracts.

use super::*;
use crate::test_support::{handle_table_guard, reserve_temp_file};
use crate::value::{Arg, Reply};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::Duration;

fn database(label: &str) -> PathBuf {
    reserve_temp_file("faber-db2", label, "sqlite")
}

fn invoke(route: &str, args: &[Arg]) -> Result<Reply, LeafError> {
    serve(route, args).expect("DB2 route")
}

fn open(path: &Path) -> i64 {
    match invoke("db:open", &[Arg::Str(path.to_string_lossy().into_owned())]) {
        Ok(Reply::Int(handle)) => handle,
        other => panic!("unexpected open reply: {other:?}"),
    }
}

fn empty() -> Arg {
    Arg::List(Vec::new())
}

fn execute(connection: i64, sql: &str) -> Result<Reply, LeafError> {
    invoke(
        "db:execute",
        &[Arg::Int(connection), Arg::Str(sql.to_owned()), empty()],
    )
}

fn cleanup(path: &Path) {
    reset_handles();
    let _ = fs::remove_file(path);
}

fn map_int(reply: &Reply, key: &str) -> i64 {
    let Reply::Map(fields) = reply else {
        panic!("expected map: {reply:?}")
    };
    let Some(Reply::Int(value)) = fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
    else {
        panic!("missing integer field {key}: {reply:?}");
    };
    *value
}

fn first_cell_int(reply: &Reply) -> i64 {
    let Reply::Map(fields) = reply else {
        panic!("expected next map: {reply:?}")
    };
    let Some(Reply::List(cells)) = fields
        .iter()
        .find(|(name, _)| name == "row")
        .map(|(_, value)| value)
    else {
        panic!("missing row")
    };
    map_int(&cells[0], "value")
}

#[test]
fn transaction_prepared_statement_commits_after_intervening_commands() {
    let _guard = handle_table_guard();
    let path = database("commit");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    let reply = invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(1), Arg::Int(42)]),
        ],
    )
    .unwrap();
    assert_eq!(map_int(&reply, "rows_changed"), 1);
    assert!(
        invoke(
            "db:execute",
            &[
                Arg::Int(connection),
                Arg::Str("INSERT INTO item VALUES (2, 8)".into()),
                empty()
            ]
        )
        .is_err()
    );
    invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    assert!(
        invoke(
            "db:prepared_execute",
            &[
                Arg::Int(connection),
                Arg::Int(tx),
                Arg::Int(stmt),
                Arg::List(vec![Arg::Int(3), Arg::Int(9)])
            ]
        )
        .is_err()
    );
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn transaction_keeps_two_prepared_statements_alive_and_interleaves_them() {
    let _guard = handle_table_guard();
    session::reset_reprepare_calls();
    let path = database("interleaved");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE balance (id INTEGER PRIMARY KEY, amount INTEGER)",
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(insert) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO balance(id,amount) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("insert prepare")
    };
    let Reply::Int(update) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("UPDATE balance SET amount = amount + ?1 WHERE id = ?2".into()),
        ],
    )
    .unwrap() else {
        panic!("update prepare")
    };
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(1), Arg::Int(10)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(5), Arg::Int(1)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(2), Arg::Int(20)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(3), Arg::Int(2)]),
        ],
    )
    .unwrap();
    assert_eq!(
        session::reprepare_call_count(),
        0,
        "interleaved transaction statements stay prepared"
    );
    invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn transaction_rollback_invalidates_children_and_is_idempotent_cleanup() {
    let _guard = handle_table_guard();
    let path = database("rollback");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(1), Arg::Int(7)]),
        ],
    )
    .unwrap();
    invoke("db:rollback", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:rollback", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:tx_cleanup", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(tx), Arg::Int(stmt)],
    )
    .unwrap();
    invoke(
        "db:query",
        &[
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", &[Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn transaction_and_prepared_tokens_are_isolated_between_connections() {
    let _guard = handle_table_guard();
    let first_path = database("isolation-first");
    let second_path = database("isolation-second");
    let first = open(&first_path);
    let second = open(&second_path);
    execute(
        first,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    execute(
        second,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    let Reply::Int(tx) =
        invoke("db:begin", &[Arg::Int(first), Arg::Str("Deferred".into())]).unwrap()
    else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(first),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item VALUES (?1, ?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    let Reply::Int(tx_second) =
        invoke("db:begin", &[Arg::Int(second), Arg::Str("Deferred".into())]).unwrap()
    else {
        panic!("second begin")
    };
    let Reply::Int(stmt_second) = invoke(
        "db:prepare",
        &[
            Arg::Int(second),
            Arg::Int(tx_second),
            Arg::Str("INSERT INTO item VALUES (?1, ?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("second prepare")
    };
    assert!(
        invoke(
            "db:prepared_execute",
            &[
                Arg::Int(second),
                Arg::Int(tx),
                Arg::Int(stmt),
                Arg::List(vec![Arg::Int(1), Arg::Int(9)])
            ]
        )
        .is_err()
    );
    assert!(
        invoke(
            "db:prepared_execute",
            &[
                Arg::Int(first),
                Arg::Int(tx_second),
                Arg::Int(stmt_second),
                Arg::List(vec![Arg::Int(1), Arg::Int(9)]),
            ],
        )
        .is_err()
    );
    invoke("db:rollback", &[Arg::Int(first), Arg::Int(tx)]).unwrap();
    invoke("db:rollback", &[Arg::Int(second), Arg::Int(tx_second)]).unwrap();
    invoke("db:close", &[Arg::Int(first)]).unwrap();
    invoke("db:close", &[Arg::Int(second)]).unwrap();
    cleanup(&first_path);
    cleanup(&second_path);
}

#[test]
fn token_ledger_discards_closed_resources_after_churn() {
    assert_eq!(session::token_ledger_churn_active_count(), 0);
}

#[test]
fn connection_prepared_statement_retains_one_sqlite_statement_and_blocks_begin() {
    let _guard = handle_table_guard();
    session::reset_prepare_calls();
    session::reset_reprepare_calls();
    let path = database("reuse");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    for id in 1..=3 {
        invoke(
            "db:prepared_execute",
            &[
                Arg::Int(connection),
                Arg::Int(0),
                Arg::Int(stmt),
                Arg::List(vec![Arg::Int(id), Arg::Int(id * 10)]),
            ],
        )
        .unwrap();
    }
    assert_eq!(
        session::prepare_call_count(),
        1,
        "one retained statement serves all executes"
    );
    assert_eq!(
        session::reprepare_call_count(),
        0,
        "repeated executions do not reprepare the retained statement"
    );
    assert!(
        invoke(
            "db:begin",
            &[Arg::Int(connection), Arg::Str("Deferred".into())]
        )
        .is_err()
    );
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(stmt)],
    )
    .unwrap();
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(stmt)],
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    invoke("db:rollback", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn connection_keeps_two_prepared_statements_and_interleaves_them() {
    let _guard = handle_table_guard();
    session::reset_prepare_calls();
    let path = database("connection-interleaved");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE balance (id INTEGER PRIMARY KEY, amount INTEGER)",
    )
    .unwrap();
    let Reply::Int(insert) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Str("INSERT INTO balance(id,amount) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("insert prepare")
    };
    let Reply::Int(update) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Str("UPDATE balance SET amount = amount + ?1 WHERE id = ?2".into()),
        ],
    )
    .unwrap() else {
        panic!("update prepare")
    };
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(1), Arg::Int(10)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(5), Arg::Int(1)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(2), Arg::Int(20)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(3), Arg::Int(2)]),
        ],
    )
    .unwrap();
    assert_eq!(
        session::prepare_call_count(),
        2,
        "the two SQL statements are prepared once each"
    );
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(insert)],
    )
    .unwrap();
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(update)],
    )
    .unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn prepared_returning_id_uses_selected_integer_including_zero_and_negative() {
    let _guard = handle_table_guard();
    let path = database("returning");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value TEXT)",
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str(
                "/* leading comment */ WITH new_item(id,value) AS (SELECT ?1,?2) INSERT INTO item(id,value) SELECT id,value FROM new_item RETURNING id".into(),
            ),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    let zero = invoke(
        "db:prepared_returning_id",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(0), Arg::Str("zero".into())]),
        ],
    )
    .unwrap();
    assert_eq!(map_int(&zero, "returned_id"), 0);
    let negative = invoke(
        "db:prepared_returning_id",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(-7), Arg::Str("negative".into())]),
        ],
    )
    .unwrap();
    assert_eq!(map_int(&negative, "returned_id"), -7);
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(tx), Arg::Int(stmt)],
    )
    .unwrap();
    invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn returning_id_rejects_connection_scope_and_rolls_back_invalid_transaction_result() {
    let _guard = handle_table_guard();
    let path = database("returning-errors");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value TEXT)",
    )
    .unwrap();
    let Reply::Int(connection_stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    assert!(
        invoke(
            "db:prepared_returning_id",
            &[
                Arg::Int(connection),
                Arg::Int(0),
                Arg::Int(connection_stmt),
                Arg::List(vec![Arg::Int(1), Arg::Str("no".into())])
            ]
        )
        .is_err()
    );
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(connection_stmt)],
    )
    .unwrap();

    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(tx_stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2) RETURNING value".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    assert!(
        invoke(
            "db:prepared_returning_id",
            &[
                Arg::Int(connection),
                Arg::Int(tx),
                Arg::Int(tx_stmt),
                Arg::List(vec![Arg::Int(2), Arg::Str("bad".into())])
            ]
        )
        .is_err()
    );
    invoke(
        "db:query",
        &[
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", &[Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    assert_eq!(
        invoke("db:next", &[Arg::Int(connection)]).unwrap(),
        Reply::Map(vec![
            ("done".into(), Reply::Bool(true)),
            ("row".into(), Reply::Nil)
        ])
    );

    execute(
        connection,
        "INSERT INTO item(id,value) VALUES (1,'original')",
    )
    .unwrap();
    let Reply::Int(update_tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("update begin")
    };
    let Reply::Int(update_stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(update_tx),
            Arg::Str("UPDATE item SET value = ?1 WHERE id = ?2 RETURNING id".into()),
        ],
    )
    .unwrap() else {
        panic!("update prepare")
    };
    assert!(
        invoke(
            "db:prepared_returning_id",
            &[
                Arg::Int(connection),
                Arg::Int(update_tx),
                Arg::Int(update_stmt),
                Arg::List(vec![Arg::Str("changed".into()), Arg::Int(1)]),
            ],
        )
        .is_err()
    );
    invoke(
        "db:query",
        &[
            Arg::Int(connection),
            Arg::Str("SELECT value = 'original' AS unchanged FROM item WHERE id = 1".into()),
            empty(),
        ],
    )
    .unwrap();
    let unchanged = invoke("db:next", &[Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&unchanged), 1);
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn user_sql_cannot_bypass_owned_transaction_boundaries() {
    let _guard = handle_table_guard();
    let path = database("transaction-control");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();

    assert!(execute(connection, "/* leading comment */\n BEGIN IMMEDIATE").is_err());
    assert!(execute(connection, " \t SAVEPOINT user_scope").is_err());
    execute(
        connection,
        "WITH no_rows(value) AS (SELECT 1) UPDATE item SET value = value WHERE id = (SELECT value FROM no_rows)",
    )
    .unwrap();

    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    assert!(
        invoke(
            "db:prepare",
            &[
                Arg::Int(connection),
                Arg::Int(tx),
                Arg::Str("\n /* whitespace and comment */ COMMIT".into()),
            ],
        )
        .is_err()
    );
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item(id,value) VALUES (?1,?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(1), Arg::Int(7)]),
        ],
    )
    .unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();

    let reopened = open(&path);
    invoke(
        "db:query",
        &[
            Arg::Int(reopened),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", &[Arg::Int(reopened)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    invoke("db:close", &[Arg::Int(reopened)]).unwrap();
    cleanup(&path);
}

#[test]
fn returning_id_reports_zero_affected_rows_for_an_empty_insert() {
    let _guard = handle_table_guard();
    let path = database("returning-empty");
    let connection = open(&path);
    execute(connection, "CREATE TABLE item (id INTEGER PRIMARY KEY)").unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(statement) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item SELECT 1 WHERE 0 RETURNING id".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    let result = invoke(
        "db:prepared_returning_id",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(statement),
            empty(),
        ],
    )
    .unwrap();
    assert_eq!(
        result,
        Reply::Map(vec![
            ("rows_changed".into(), Reply::Int(0)),
            ("returned_id".into(), Reply::Nil)
        ])
    );
    invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

#[test]
fn ordinary_execute_rejects_returning_before_any_mutation() {
    let _guard = handle_table_guard();
    let path = database("execute-returning-refused");
    let connection = open(&path);
    execute(connection, "CREATE TABLE item (id INTEGER PRIMARY KEY)").unwrap();
    assert!(execute(connection, "INSERT INTO item VALUES (1) RETURNING id").is_err());
    let Reply::Int(statement) = invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Str("INSERT INTO item VALUES (1) RETURNING id".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    assert!(
        invoke(
            "db:prepared_execute",
            &[
                Arg::Int(connection),
                Arg::Int(0),
                Arg::Int(statement),
                empty()
            ]
        )
        .is_err()
    );
    invoke(
        "db:prepared_close",
        &[Arg::Int(connection), Arg::Int(0), Arg::Int(statement)],
    )
    .unwrap();
    invoke(
        "db:query",
        &[
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    assert_eq!(
        first_cell_int(&invoke("db:next", &[Arg::Int(connection)]).unwrap()),
        0
    );
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}

fn begin(connection: i64, mode: &str) -> i64 {
    match invoke(
        "db:begin",
        &[Arg::Int(connection), Arg::Str(mode.to_owned())],
    ) {
        Ok(Reply::Int(token)) => token,
        other => panic!("unexpected begin reply: {other:?}"),
    }
}

fn prepare_statement(connection: i64, owner: i64, sql: &str) -> i64 {
    match invoke(
        "db:prepare",
        &[
            Arg::Int(connection),
            Arg::Int(owner),
            Arg::Str(sql.to_owned()),
        ],
    ) {
        Ok(Reply::Int(token)) => token,
        other => panic!("unexpected prepare reply: {other:?}"),
    }
}

fn prepared_execute(
    connection: i64,
    owner: i64,
    statement: i64,
    values: Vec<Arg>,
) -> Result<Reply, LeafError> {
    invoke(
        "db:prepared_execute",
        &[
            Arg::Int(connection),
            Arg::Int(owner),
            Arg::Int(statement),
            Arg::List(values),
        ],
    )
}

fn item_count(connection: i64) -> i64 {
    invoke(
        "db:query",
        &[
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".to_owned()),
            empty(),
        ],
    )
    .unwrap();
    first_cell_int(&invoke("db:next", &[Arg::Int(connection)]).unwrap())
}

#[test]
fn engine_rollback_ends_the_transaction_token_before_the_next_statement() {
    let _guard = handle_table_guard();
    let path = database("engine-rollback");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER)",
    )
    .unwrap();
    execute(connection, "INSERT INTO item VALUES (1, 10)").unwrap();
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(
        connection,
        tx,
        "INSERT OR ROLLBACK INTO item(id,value) VALUES (?1,?2)",
    );
    let conflict =
        prepared_execute(connection, tx, stmt, vec![Arg::Int(1), Arg::Int(20)]).unwrap_err();
    assert_eq!(
        conflict.database_fault().map(|fault| fault.kind.as_str()),
        Some("Constraint")
    );
    // The engine already rolled the transaction back: the token is dead and
    // the next statement must not run in autocommit and silently commit.
    let after = prepared_execute(connection, tx, stmt, vec![Arg::Int(2), Arg::Int(20)]);
    assert!(
        after.is_err(),
        "a rolled-back transaction token must refuse further statements: {after:?}"
    );
    // The dead token cleans up idempotently and refuses to commit.
    invoke("db:tx_cleanup", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    assert!(
        invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).is_err(),
        "a rolled-back transaction token must refuse to commit"
    );
    assert_eq!(item_count(connection), 1);
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    let reopened = open(&path);
    assert_eq!(item_count(reopened), 1);
    invoke("db:close", &[Arg::Int(reopened)]).unwrap();
    cleanup(&path);
}

#[test]
fn a_failed_commit_keeps_the_session_and_its_handle_alive() {
    let _guard = handle_table_guard();
    let path = database("failed-commit");
    let connection = open(&path);
    execute(connection, "CREATE TABLE item (id INTEGER PRIMARY KEY)").unwrap();
    execute(connection, "INSERT INTO item VALUES (1)").unwrap();
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(connection, tx, "INSERT OR ROLLBACK INTO item VALUES (?1)");
    assert!(
        prepared_execute(connection, tx, stmt, vec![Arg::Int(1)]).is_err(),
        "the conflicting insert fails"
    );
    let failed = invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap_err();
    assert_eq!(
        failed.database_fault().map(|fault| fault.kind.as_str()),
        Some("Closed"),
        "a token the engine rolled back is no longer active"
    );
    // The failed commit must not kill the session owner or strand its
    // registry entry: the connection keeps working and close stays valid.
    execute(connection, "INSERT INTO item VALUES (3)").unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    let reopened = open(&path);
    assert_eq!(item_count(reopened), 2);
    invoke("db:close", &[Arg::Int(reopened)]).unwrap();
    cleanup(&path);
}

#[test]
fn a_cancelled_session_runs_no_queued_commit() {
    let _guard = handle_table_guard();
    let path = database("cancel-commit");
    let connection = open(&path);
    execute(connection, "CREATE TABLE item (id INTEGER PRIMARY KEY)").unwrap();
    execute(connection, "INSERT INTO item VALUES (1)").unwrap();
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(connection, tx, "INSERT INTO item VALUES (?1)");
    let (parked_sender, parked) = sync_channel(1);
    let (release, release_receiver) = sync_channel::<()>(1);
    start(
        "db:prepared_execute",
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(2)]),
        ],
        Box::new(move |result| {
            assert!(result.is_ok());
            let _ = parked_sender.send(());
            let _ = release_receiver.recv();
        }),
    )
    .unwrap();
    parked
        .recv_timeout(Duration::from_secs(5))
        .expect("the owner parks inside its reply callback");
    let (commit_sender, committed) = sync_channel(1);
    start(
        "db:commit",
        vec![Arg::Int(connection), Arg::Int(tx)],
        Box::new(move |result| {
            let _ = commit_sender.send(result);
        }),
    )
    .unwrap();
    cancel(connection).expect("cancel the session");
    release.send(()).expect("release the parked owner");
    let result = committed
        .recv_timeout(Duration::from_secs(5))
        .expect("the queued commit is answered exactly once");
    let error = result.expect_err("a cancelled session must not run its queued commit");
    assert_eq!(error.kind().variant_name(), "Cancelled");
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    let reopened = open(&path);
    assert_eq!(item_count(reopened), 1);
    invoke("db:close", &[Arg::Int(reopened)]).unwrap();
    cleanup(&path);
}

#[test]
fn explicit_cleanup_rolls_back_and_invalidates_prepared_child() {
    let _guard = handle_table_guard();
    let path = database("explicit-cleanup");
    let connection = open(&path);
    execute(
        connection,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, value INTEGER UNIQUE)",
    )
    .unwrap();
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(connection, tx, "INSERT INTO item(value) VALUES (?1)");
    prepared_execute(connection, tx, stmt, vec![Arg::Int(31)]).unwrap();
    invoke("db:tx_cleanup", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    let error = prepared_execute(connection, tx, stmt, vec![Arg::Int(32)]).unwrap_err();
    assert_eq!(
        error.database_fault().map(|fault| fault.kind.as_str()),
        Some("Closed")
    );
    assert_eq!(
        map_int(
            &execute(connection, "INSERT INTO item(value) VALUES (31)").unwrap(),
            "rows_changed"
        ),
        1
    );
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(connection, tx, "INSERT INTO item(value) VALUES (?1)");
    let error = prepared_execute(connection, tx, stmt, vec![Arg::Int(31)]).unwrap_err();
    assert_eq!(
        error.database_fault().map(|fault| fault.kind.as_str()),
        Some("Constraint")
    );
    invoke("db:tx_cleanup", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    let tx = begin(connection, "Immediate");
    let stmt = prepare_statement(
        connection,
        tx,
        "INSERT INTO item(id,value) VALUES (?1,?2) RETURNING id",
    );
    let result = invoke(
        "db:prepared_returning_id",
        &[
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(0), Arg::Int(70)]),
        ],
    )
    .unwrap();
    assert_eq!(map_int(&result, "rows_changed"), 1);
    assert_eq!(map_int(&result, "returned_id"), 0);
    invoke("db:commit", &[Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", &[Arg::Int(connection)]).unwrap();
    cleanup(&path);
}
