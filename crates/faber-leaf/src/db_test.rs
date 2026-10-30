use super::*;
use crate::test_support::handle_table_guard;
use crate::value::{Arg, Reply};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::thread;

fn temp_database(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "faber-db1-{label}-{}-{}.sqlite",
        std::process::id(),
        label.len()
    ))
}

fn invoke(route: &str, args: &[Arg]) -> Result<Reply, LeafError> {
    serve(route, args).expect("database route")
}

fn open(path: &Path) -> i64 {
    let args = vec![Arg::Str(path.to_string_lossy().into_owned())];
    match invoke("db:open", &args) {
        Ok(Reply::Int(handle)) => handle,
        other => panic!("unexpected open result: {other:?}"),
    }
}

fn params(values: Vec<Arg>) -> Arg {
    Arg::List(values)
}

fn execute(handle: i64, sql: &str, values: Vec<Arg>) -> Result<Reply, LeafError> {
    let args = vec![Arg::Int(handle), Arg::Str(sql.to_owned()), params(values)];
    invoke("db:execute", &args)
}

fn query(handle: i64, sql: &str, values: Vec<Arg>) -> Result<Reply, LeafError> {
    let args = vec![Arg::Int(handle), Arg::Str(sql.to_owned()), params(values)];
    invoke("db:query", &args)
}

fn next(handle: i64) -> Result<Reply, LeafError> {
    invoke("db:next", &[Arg::Int(handle)])
}

fn close(handle: i64) -> Result<Reply, LeafError> {
    invoke("db:close", &[Arg::Int(handle)])
}

fn map_value<'a>(reply: &'a Reply, key: &str) -> &'a Reply {
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    for (name, value) in fields {
        if name == key {
            return value;
        }
    }
    panic!("missing map key {key}")
}

fn cell_kind(reply: &Reply) -> &str {
    let Reply::Str(kind) = map_value(reply, "kind") else {
        panic!("cell kind is not text");
    };
    kind
}

fn cleanup(path: &PathBuf) {
    reset_handles();
    if let Err(error) = fs::remove_file(path) {
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
}

#[test]
fn parameterized_values_round_trip_incrementally_and_preserve_order() {
    let _guard = handle_table_guard();
    let path = temp_database("values");
    let handle = open(&path);
    execute(
        handle,
        "CREATE TABLE movement (id INTEGER, label TEXT, nullable TEXT, amount REAL, payload BLOB)",
        Vec::new(),
    )
    .unwrap();
    execute(
        handle,
        "INSERT INTO movement VALUES (?1, ?2, ?3, ?4, ?5)",
        vec![
            Arg::Int(7),
            Arg::Str("alpha".to_owned()),
            Arg::Nil,
            Arg::Float(1.25),
            Arg::Bytes(vec![0, 255, 3]),
        ],
    )
    .unwrap();
    let metadata = query(
        handle,
        "SELECT id, label, nullable, amount, payload FROM movement",
        Vec::new(),
    )
    .unwrap();
    let columns = map_value(&metadata, "columns");
    let Reply::List(columns) = columns else {
        panic!("columns are not a list");
    };
    assert_eq!(columns.len(), 5);
    assert_eq!(map_value(&columns[0], "name"), &Reply::Str("id".to_owned()));
    assert_eq!(
        map_value(&columns[4], "name"),
        &Reply::Str("payload".to_owned())
    );

    let first = next(handle).unwrap();
    let Reply::Bool(done) = map_value(&first, "done") else {
        panic!("done is not bool");
    };
    assert!(!done);
    let Reply::List(cells) = map_value(&first, "row") else {
        panic!("row is not a list");
    };
    assert_eq!(cells.len(), 5);
    assert_eq!(cell_kind(&cells[0]), "integer");
    assert_eq!(cell_kind(&cells[1]), "text");
    assert_eq!(cell_kind(&cells[2]), "null");
    assert_eq!(cell_kind(&cells[3]), "real");
    assert_eq!(cell_kind(&cells[4]), "blob");
    assert_eq!(
        map_value(&cells[4], "value"),
        &Reply::Bytes(vec![0, 255, 3])
    );

    let end = next(handle).unwrap();
    assert_eq!(map_value(&end, "done"), &Reply::Bool(true));
    assert_eq!(map_value(&end, "row"), &Reply::Nil);
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn duplicate_labels_and_constraint_errors_keep_structured_database_facts() {
    let _guard = handle_table_guard();
    let path = temp_database("errors");
    let handle = open(&path);
    execute(
        handle,
        "CREATE TABLE item (id INTEGER PRIMARY KEY, label TEXT UNIQUE)",
        Vec::new(),
    )
    .unwrap();
    execute(
        handle,
        "INSERT INTO item VALUES (?1, ?2)",
        vec![Arg::Int(1), Arg::Str("same".to_owned())],
    )
    .unwrap();
    let constraint = execute(
        handle,
        "INSERT INTO item VALUES (?1, ?2)",
        vec![Arg::Int(2), Arg::Str("same".to_owned())],
    )
    .unwrap_err();
    let fault = constraint.database_fault().expect("database fault");
    assert_eq!(fault.kind, "Constraint");
    assert!(fault.primary_code.is_some());
    assert!(fault.extended_code.is_some());

    let duplicate = query(handle, "SELECT label, label FROM item", Vec::new()).unwrap_err();
    assert_eq!(
        duplicate.database_fault().map(|fault| fault.kind.as_str()),
        Some("Admission")
    );
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn query_requires_readonly_sql_and_reports_prepare_and_bind_stages() {
    let _guard = handle_table_guard();
    let path = temp_database("stages");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();

    let invalid = query(handle, "SELEKT id FROM item", Vec::new()).unwrap_err();
    assert_eq!(
        invalid.database_fault().map(|fault| fault.kind.as_str()),
        Some("Prepare")
    );

    let wrong_bind = execute(
        handle,
        "INSERT INTO item VALUES (?1 + ?2)",
        vec![Arg::Int(1)],
    )
    .unwrap_err();
    assert_eq!(
        wrong_bind.database_fault().map(|fault| fault.kind.as_str()),
        Some("Bind")
    );

    let mutation = query(
        handle,
        "INSERT INTO item VALUES (99) RETURNING id",
        Vec::new(),
    )
    .unwrap_err();
    assert_eq!(
        mutation.database_fault().map(|fault| fault.kind.as_str()),
        Some("Bind")
    );
    let _metadata = query(handle, "SELECT COUNT(*) FROM item", Vec::new()).unwrap();
    let count_row = next(handle).unwrap();
    let Reply::List(cells) = map_value(&count_row, "row") else {
        panic!("expected count row");
    };
    assert_eq!(cells.len(), 1);
    assert_eq!(map_value(&cells[0], "value"), &Reply::Int(0));
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn active_query_rejects_writes_and_close_invalidates_the_handle() {
    let _guard = handle_table_guard();
    let path = temp_database("busy");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    execute(handle, "INSERT INTO item VALUES (1)", Vec::new()).unwrap();
    query(handle, "SELECT id FROM item", Vec::new()).unwrap();
    let busy = execute(handle, "INSERT INTO item VALUES (2)", Vec::new()).unwrap_err();
    assert_eq!(
        busy.database_fault().map(|fault| fault.kind.as_str()),
        Some("Busy")
    );
    close(handle).unwrap();
    let stale = next(handle).unwrap_err();
    assert_eq!(
        stale.database_fault().map(|fault| fault.kind.as_str()),
        Some("Closed")
    );
    cleanup(&path);
}

#[test]
fn close_is_idempotent_for_an_issued_handle_and_eof_stays_exhausted() {
    let _guard = handle_table_guard();
    let path = temp_database("exhausted");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    execute(handle, "INSERT INTO item VALUES (1)", Vec::new()).unwrap();
    query(handle, "SELECT id FROM item", Vec::new()).unwrap();
    let row = next(handle).unwrap();
    assert_eq!(map_value(&row, "done"), &Reply::Bool(false));
    let first_end = next(handle).unwrap();
    assert_eq!(map_value(&first_end, "done"), &Reply::Bool(true));
    let second_end = next(handle).unwrap();
    assert_eq!(map_value(&second_end, "done"), &Reply::Bool(true));
    close(handle).unwrap();
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn rejected_async_routes_preserve_database_faults_without_inline_callbacks() {
    let _guard = handle_table_guard();
    for (route, args, expected_kind) in [
        ("db:close", vec![Arg::Int(9_999_991)], "Closed"),
        ("db:not_a_route", Vec::new(), "Bind"),
    ] {
        let (sender, receiver) = sync_channel(1);
        start(
            route,
            args,
            Box::new(move |result| {
                if sender.send(result).is_err() {
                    // The test receiver remains live for the assertion.
                }
            }),
        )
        .unwrap();
        let result = receiver.recv().unwrap();
        let error = result.unwrap_err();
        assert_eq!(
            error.database_fault().map(|fault| fault.kind.as_str()),
            Some(expected_kind)
        );
    }
}

#[test]
fn cancellation_removes_an_active_session_without_waiting_for_its_callback() {
    let _guard = handle_table_guard();
    let path = temp_database("cancel");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    execute(handle, "INSERT INTO item VALUES (1)", Vec::new()).unwrap();
    query(handle, "SELECT id FROM item", Vec::new()).unwrap();
    cancel(handle).unwrap();
    let stale = next(handle).unwrap_err();
    assert_eq!(
        stale.database_fault().map(|fault| fault.kind.as_str()),
        Some("Closed")
    );
    assert!(cancel(handle).is_ok());
    cleanup(&path);
}

#[test]
fn asynchronous_start_uses_the_persistent_session_owner() {
    let _guard = handle_table_guard();
    let path = temp_database("async");
    let handle = open(&path);
    let caller = thread::current().id();
    let (sender, receiver) = sync_channel(1);
    start(
        "db:execute",
        vec![
            Arg::Int(handle),
            Arg::Str("CREATE TABLE item (id INTEGER)".to_owned()),
            params(Vec::new()),
        ],
        Box::new(move |result| {
            assert!(result.is_ok());
            if sender.send(thread::current().id()).is_err() {
                // The test receiver remains live for the assertion.
            }
        }),
    )
    .unwrap();
    let owner = receiver.recv().unwrap();
    assert_ne!(caller, owner);
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn asynchronous_close_detaches_the_registry_entry() {
    let _guard = handle_table_guard();
    let path = temp_database("async-close");
    let handle = open(&path);
    let (sender, receiver) = sync_channel(1);
    start(
        "db:close",
        vec![Arg::Int(handle)],
        Box::new(move |result| {
            if sender.send(result).is_err() {
                // The test receiver remains live for the assertion.
            }
        }),
    )
    .unwrap();
    assert!(receiver.recv().unwrap().is_ok());
    let stale = next(handle).unwrap_err();
    assert_eq!(
        stale.database_fault().map(|fault| fault.kind.as_str()),
        Some("Closed")
    );
    cleanup(&path);
}

#[test]
fn open_failure_is_reported_before_a_handle_is_returned_and_reset_is_safe() {
    let _guard = handle_table_guard();
    reset_handles();
    let path = PathBuf::from(format!(
        "/definitely/missing/faber-db1-{}",
        std::process::id()
    ));
    let args = vec![Arg::Str(path.to_string_lossy().into_owned())];
    let error = invoke("db:open", &args).unwrap_err();
    assert_eq!(
        error.database_fault().map(|fault| fault.kind.as_str()),
        Some("Open")
    );
    reset_handles();
}
