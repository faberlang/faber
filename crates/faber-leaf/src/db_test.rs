use super::*;
use crate::test_support::{handle_table_guard, reserve_temp_file};
use crate::value::{Arg, Reply};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread;
use std::time::Duration;

fn temp_database(label: &str) -> PathBuf {
    reserve_temp_file("faber-db1", label, "sqlite")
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
    // A cancelled session detaches its owner thread rather than joining it; on Windows,
    // wait briefly for that detached thread to drop its SQLite file handle before unlinking.
    for attempt in 0..100 {
        match fs::remove_file(path) {
            Ok(()) => break,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) if cfg!(windows) && attempt < 99 => thread::sleep(Duration::from_millis(5)),
            Err(error) => panic!("cleanup {} failed: {error}", path.display()),
        }
    }
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let _ = fs::remove_file(sidecar);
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
fn user_sql_rejects_extra_statements_without_running_them() {
    let _guard = handle_table_guard();
    let path = temp_database("multiple-statements");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();

    let errors = [
        (
            "db:execute",
            execute(
                handle,
                "INSERT INTO item VALUES (1); INSERT INTO item VALUES (2)",
                Vec::new(),
            )
            .unwrap_err(),
        ),
        (
            "db:query",
            query(handle, "SELECT 1; SELECT 2", Vec::new()).unwrap_err(),
        ),
    ];
    for (operation, error) in errors {
        let fault = error.database_fault().expect("database fault");
        assert_eq!(fault.kind, "Prepare");
        assert_eq!(fault.operation, operation);
    }

    query(
        handle,
        "SELECT COUNT(*) AS count FROM item; -- trailing comment\n",
        Vec::new(),
    )
    .unwrap();
    let count = next(handle).unwrap();
    let Reply::List(cells) = map_value(&count, "row") else {
        panic!("expected count row");
    };
    assert_eq!(map_value(&cells[0], "value"), &Reply::Int(0));
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn query_rows_must_match_metadata_published_before_a_schema_change() {
    let _guard = handle_table_guard();
    let path = temp_database("schema-change");
    let reader = open(&path);
    let writer = open(&path);
    execute(reader, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    execute(reader, "INSERT INTO item VALUES (1)", Vec::new()).unwrap();

    query(reader, "SELECT * FROM item", Vec::new()).unwrap();
    execute(writer, "ALTER TABLE item ADD COLUMN extra TEXT", Vec::new()).unwrap();
    let error = next(reader).unwrap_err();
    let fault = error.database_fault().expect("database fault");
    assert_eq!(fault.kind, "Admission");
    assert_eq!(fault.row, Some(0));
    assert!(
        fault
            .expected
            .as_deref()
            .is_some_and(|value| value.contains("1 columns"))
    );
    assert!(
        fault
            .observed
            .as_deref()
            .is_some_and(|value| value.contains("2 columns"))
    );

    close(reader).unwrap();
    close(writer).unwrap();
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

/// Park the session owner inside a reply callback and signal when it is
/// parked. Commands sent while the owner is parked queue behind the parked
/// one, which is the only deterministic way to observe queue-order defects.
fn park_owner_in_callback(handle: i64, sql: &str) -> (Receiver<()>, SyncSender<()>) {
    let (parked_sender, parked) = sync_channel(1);
    let (release, release_receiver) = sync_channel(1);
    start(
        "db:execute",
        vec![
            Arg::Int(handle),
            Arg::Str(sql.to_owned()),
            params(Vec::new()),
        ],
        Box::new(move |result| {
            assert!(result.is_ok());
            let _ = parked_sender.send(());
            let _ = release_receiver.recv();
        }),
    )
    .expect("parking request is accepted");
    (parked, release)
}

#[test]
fn synchronous_reentry_from_a_session_callback_is_refused() {
    let _guard = handle_table_guard();
    let path = temp_database("reentry");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    let reentry_args = vec![
        Arg::Int(handle),
        Arg::Str("INSERT INTO item VALUES (2)".to_owned()),
        params(Vec::new()),
    ];
    let (sender, receiver) = sync_channel(1);
    start(
        "db:execute",
        vec![
            Arg::Int(handle),
            Arg::Str("INSERT INTO item VALUES (1)".to_owned()),
            params(Vec::new()),
        ],
        Box::new(move |result| {
            assert!(result.is_ok());
            // This callback runs on the session owner thread: a synchronous
            // request to the same session can never be answered and must be
            // refused instead of deadlocking on its own reply.
            let reentry = serve("db:execute", &reentry_args).expect("the database route is served");
            let fault = reentry
                .map(|_| ())
                .map_err(|error| error.database_fault().map(|fault| fault.kind.clone()));
            let _ = sender.send(fault);
        }),
    )
    .unwrap();
    let outcome = receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("synchronous re-entry must not deadlock the session");
    assert_eq!(outcome, Err(Some("Busy".to_owned())));
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn a_rejected_close_keeps_the_session_registered() {
    let _guard = handle_table_guard();
    let path = temp_database("rejected-close");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    let (parked, release) = park_owner_in_callback(handle, "INSERT INTO item VALUES (1)");
    parked
        .recv_timeout(Duration::from_secs(5))
        .expect("the owner parks inside its reply callback");
    // Fill the bounded command queue while the owner cannot drain it.
    for _ in 0..super::registry::COMMAND_CAPACITY {
        start("db:next", vec![Arg::Int(handle)], Box::new(|_| {}))
            .expect("queue-filling request is accepted");
    }
    let (close_sender, closed) = sync_channel(1);
    start(
        "db:close",
        vec![Arg::Int(handle)],
        Box::new(move |result| {
            let _ = close_sender.send(result);
        }),
    )
    .unwrap();
    let rejected = closed
        .recv_timeout(Duration::from_secs(5))
        .expect("the rejected close is still answered");
    let error = rejected.expect_err("a full command queue rejects the close");
    assert_eq!(
        error.database_fault().map(|fault| fault.kind.as_str()),
        Some("Busy")
    );
    release.send(()).expect("release the parked owner");
    // The rejection must not detach the registry entry: the handle stays
    // usable and a later close still succeeds.
    execute(handle, "INSERT INTO item VALUES (2)", Vec::new()).unwrap();
    close(handle).unwrap();
    cleanup(&path);
}

#[test]
fn requests_queued_behind_a_close_each_receive_exactly_one_reply() {
    let _guard = handle_table_guard();
    let path = temp_database("queued-close");
    let handle = open(&path);
    execute(handle, "CREATE TABLE item (id INTEGER)", Vec::new()).unwrap();
    let (parked, release) = park_owner_in_callback(handle, "INSERT INTO item VALUES (1)");
    parked
        .recv_timeout(Duration::from_secs(5))
        .expect("the owner parks inside its reply callback");
    let (close_sender, closed) = sync_channel(1);
    start(
        "db:close",
        vec![Arg::Int(handle)],
        Box::new(move |result| {
            let _ = close_sender.send(result);
        }),
    )
    .unwrap();
    let (queued_sender, queued) = sync_channel(1);
    start(
        "db:execute",
        vec![
            Arg::Int(handle),
            Arg::Str("INSERT INTO item VALUES (2)".to_owned()),
            params(Vec::new()),
        ],
        Box::new(move |result| {
            let _ = queued_sender.send(result);
        }),
    )
    .unwrap();
    release.send(()).expect("release the parked owner");
    assert!(
        closed
            .recv_timeout(Duration::from_secs(5))
            .expect("the close is answered")
            .is_ok()
    );
    let rejected = queued
        .recv_timeout(Duration::from_secs(5))
        .expect("a request queued behind the close is answered exactly once");
    assert!(rejected.is_err(), "a closed session refuses queued work");
    assert!(
        queued.try_recv().is_err(),
        "the queued request is answered exactly once"
    );
    let reopened = open(&path);
    query(reopened, "SELECT id FROM item", Vec::new()).unwrap();
    let row = next(reopened).unwrap();
    let Reply::List(cells) = map_value(&row, "row") else {
        panic!("expected one row");
    };
    assert_eq!(map_value(&cells[0], "value"), &Reply::Int(1));
    close(reopened).unwrap();
    cleanup(&path);
}
