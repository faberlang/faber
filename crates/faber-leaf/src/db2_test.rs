//! DB2 persistent transaction and prepared-statement contracts.

use super::*;
use crate::test_support::handle_table_guard;
use crate::value::{Arg, Reply};
use std::fs;
use std::path::{Path, PathBuf};

fn database(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("faber-db2-{label}-{}.sqlite", std::process::id()))
}

fn invoke(route: &str, args: Vec<Arg>) -> Result<Reply, LeafError> {
    serve(route, &args).expect("DB2 route")
}

fn open(path: &Path) -> i64 {
    match invoke(
        "db:open",
        vec![Arg::Str(path.to_string_lossy().into_owned())],
    ) {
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
        vec![Arg::Int(connection), Arg::Str(sql.to_owned()), empty()],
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        vec![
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
        vec![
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
            vec![
                Arg::Int(connection),
                Arg::Str("INSERT INTO item VALUES (2, 8)".into()),
                empty()
            ]
        )
        .is_err()
    );
    invoke("db:commit", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    assert!(
        invoke(
            "db:prepared_execute",
            vec![
                Arg::Int(connection),
                Arg::Int(tx),
                Arg::Int(stmt),
                Arg::List(vec![Arg::Int(3), Arg::Int(9)])
            ]
        )
        .is_err()
    );
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(insert) = invoke(
        "db:prepare",
        vec![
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
        vec![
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
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(1), Arg::Int(10)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(5), Arg::Int(1)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(2), Arg::Int(20)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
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
    invoke("db:commit", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![Arg::Int(connection), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        vec![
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
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(1), Arg::Int(7)]),
        ],
    )
    .unwrap();
    invoke("db:rollback", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:rollback", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:tx_cleanup", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke(
        "db:prepared_close",
        vec![Arg::Int(connection), Arg::Int(tx), Arg::Int(stmt)],
    )
    .unwrap();
    invoke(
        "db:query",
        vec![
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", vec![Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
    let Reply::Int(tx) = invoke(
        "db:begin",
        vec![Arg::Int(first), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        vec![
            Arg::Int(first),
            Arg::Int(tx),
            Arg::Str("INSERT INTO item VALUES (?1, ?2)".into()),
        ],
    )
    .unwrap() else {
        panic!("prepare")
    };
    let Reply::Int(tx_second) = invoke(
        "db:begin",
        vec![Arg::Int(second), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("second begin")
    };
    let Reply::Int(stmt_second) = invoke(
        "db:prepare",
        vec![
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
            vec![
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
            vec![
                Arg::Int(first),
                Arg::Int(tx_second),
                Arg::Int(stmt_second),
                Arg::List(vec![Arg::Int(1), Arg::Int(9)]),
            ],
        )
        .is_err()
    );
    invoke("db:rollback", vec![Arg::Int(first), Arg::Int(tx)]).unwrap();
    invoke("db:rollback", vec![Arg::Int(second), Arg::Int(tx_second)]).unwrap();
    invoke("db:close", vec![Arg::Int(first)]).unwrap();
    invoke("db:close", vec![Arg::Int(second)]).unwrap();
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
        vec![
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
            vec![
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
            vec![Arg::Int(connection), Arg::Str("Deferred".into())]
        )
        .is_err()
    );
    invoke(
        "db:prepared_close",
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(stmt)],
    )
    .unwrap();
    invoke(
        "db:prepared_close",
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(stmt)],
    )
    .unwrap();
    let Reply::Int(tx) = invoke(
        "db:begin",
        vec![Arg::Int(connection), Arg::Str("Deferred".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    invoke("db:rollback", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![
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
        vec![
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
        vec![
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(1), Arg::Int(10)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(update),
            Arg::List(vec![Arg::Int(5), Arg::Int(1)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
            Arg::Int(connection),
            Arg::Int(0),
            Arg::Int(insert),
            Arg::List(vec![Arg::Int(2), Arg::Int(20)]),
        ],
    )
    .unwrap();
    invoke(
        "db:prepared_execute",
        vec![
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
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(insert)],
    )
    .unwrap();
    invoke(
        "db:prepared_close",
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(update)],
    )
    .unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        vec![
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
        vec![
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
        vec![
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
        vec![Arg::Int(connection), Arg::Int(tx), Arg::Int(stmt)],
    )
    .unwrap();
    invoke("db:commit", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![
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
            vec![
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
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(connection_stmt)],
    )
    .unwrap();

    let Reply::Int(tx) = invoke(
        "db:begin",
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(tx_stmt) = invoke(
        "db:prepare",
        vec![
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
            vec![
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
        vec![
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", vec![Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    assert_eq!(
        invoke("db:next", vec![Arg::Int(connection)]).unwrap(),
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("update begin")
    };
    let Reply::Int(update_stmt) = invoke(
        "db:prepare",
        vec![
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
            vec![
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
        vec![
            Arg::Int(connection),
            Arg::Str("SELECT value = 'original' AS unchanged FROM item WHERE id = 1".into()),
            empty(),
        ],
    )
    .unwrap();
    let unchanged = invoke("db:next", vec![Arg::Int(connection)]).unwrap();
    assert_eq!(first_cell_int(&unchanged), 1);
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    assert!(
        invoke(
            "db:prepare",
            vec![
                Arg::Int(connection),
                Arg::Int(tx),
                Arg::Str("\n /* whitespace and comment */ COMMIT".into()),
            ],
        )
        .is_err()
    );
    let Reply::Int(stmt) = invoke(
        "db:prepare",
        vec![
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
        vec![
            Arg::Int(connection),
            Arg::Int(tx),
            Arg::Int(stmt),
            Arg::List(vec![Arg::Int(1), Arg::Int(7)]),
        ],
    )
    .unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();

    let reopened = open(&path);
    invoke(
        "db:query",
        vec![
            Arg::Int(reopened),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    let count = invoke("db:next", vec![Arg::Int(reopened)]).unwrap();
    assert_eq!(first_cell_int(&count), 0);
    invoke("db:close", vec![Arg::Int(reopened)]).unwrap();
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
        vec![Arg::Int(connection), Arg::Str("Immediate".into())],
    )
    .unwrap() else {
        panic!("begin")
    };
    let Reply::Int(statement) = invoke(
        "db:prepare",
        vec![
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
        vec![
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
    invoke("db:commit", vec![Arg::Int(connection), Arg::Int(tx)]).unwrap();
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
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
        vec![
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
            vec![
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
        vec![Arg::Int(connection), Arg::Int(0), Arg::Int(statement)],
    )
    .unwrap();
    invoke(
        "db:query",
        vec![
            Arg::Int(connection),
            Arg::Str("SELECT COUNT(*) AS count FROM item".into()),
            empty(),
        ],
    )
    .unwrap();
    assert_eq!(
        first_cell_int(&invoke("db:next", vec![Arg::Int(connection)]).unwrap()),
        0
    );
    invoke("db:close", vec![Arg::Int(connection)]).unwrap();
    cleanup(&path);
}
