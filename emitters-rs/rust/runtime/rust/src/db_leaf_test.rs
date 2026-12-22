use super::db_opener_args;
use crate::Valor;
use crate::frame::{self, FrameStatus, HostDispatch, SermoRequest};
use crate::leaf::LeafDispatch;
use faber_leaf::{Arg, Reply};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn native_connection() -> i64 {
    match faber_leaf::db::serve("db:open", &[Arg::Str(":memory:".to_owned())])
        .expect("db open route")
        .expect("db open")
    {
        Reply::Int(handle) => handle,
        reply => panic!("unexpected db open reply: {reply:?}"),
    }
}

fn native_execute(handle: i64, sql: &str) -> Result<Reply, faber_leaf::LeafError> {
    faber_leaf::db::serve(
        "db:execute",
        &[
            Arg::Int(handle),
            Arg::Str(sql.to_owned()),
            Arg::List(Vec::new()),
        ],
    )
    .expect("db execute route")
}

fn native_close(handle: i64) -> Result<Reply, faber_leaf::LeafError> {
    faber_leaf::db::serve("db:close", &[Arg::Int(handle)]).expect("db close route")
}

#[test]
fn db_arguments_preserve_nested_numeric_lists_and_null_slots() {
    let opener = Valor::Lista(vec![
        Valor::Numerus(7),
        Valor::Lista(vec![Valor::Numerus(1), Valor::Numerus(2)]),
        Valor::Nihil,
        Valor::Fractus(1.25),
    ]);
    assert_eq!(
        db_opener_args(&opener).expect("database opener conversion"),
        vec![
            Arg::Int(7),
            Arg::List(vec![Arg::Int(1), Arg::Int(2)]),
            Arg::Nil,
            Arg::Float(1.25),
        ]
    );
}

#[test]
fn db_arguments_admit_only_bindable_parameters() {
    let opener = |parameters: Vec<Valor>| {
        Valor::Lista(vec![
            Valor::Numerus(7),
            Valor::Textus("INSERT INTO item VALUES (?1)".to_owned()),
            Valor::Lista(parameters),
        ])
    };
    // Bool, nested list and non-finite float parameters cannot be bound by
    // the session, so the bridge must reject them at admission instead of
    // letting them fail later at the bind stage.
    assert!(db_opener_args(&opener(vec![Valor::Bivalens(true)])).is_err());
    assert!(db_opener_args(&opener(vec![Valor::Lista(vec![Valor::Numerus(1)])])).is_err());
    assert!(db_opener_args(&opener(vec![Valor::Fractus(f64::NAN)])).is_err());
    assert!(db_opener_args(&opener(vec![Valor::Fractus(f64::INFINITY)])).is_err());
    assert_eq!(
        db_opener_args(&opener(vec![Valor::Nihil, Valor::Fractus(1.25)])).unwrap(),
        vec![
            Arg::Int(7),
            Arg::Str("INSERT INTO item VALUES (?1)".to_owned()),
            Arg::List(vec![Arg::Nil, Arg::Float(1.25)]),
        ]
    );
}

#[test]
fn db_arguments_accept_only_explicit_blob_tag_for_raw_faber_byte_lists() {
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("kind".to_owned(), Valor::Textus("Blob".to_owned()));
    fields.insert(
        "value".to_owned(),
        Valor::Lista(vec![Valor::Numerus(1), Valor::Numerus(255)]),
    );
    let opener = Valor::Tabula(fields.into());
    assert_eq!(
        db_opener_args(&opener).unwrap(),
        vec![Arg::Bytes(vec![1, 255])]
    );
}

#[test]
fn db_arguments_reject_unrecognized_nested_maps_without_dropping_fields() {
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("kind".to_owned(), Valor::Textus("Other".to_owned()));
    fields.insert(
        "value".to_owned(),
        Valor::Lista(vec![Valor::Numerus(1), Valor::Textus("bad".to_owned())]),
    );
    assert!(db_opener_args(&Valor::Tabula(fields.into())).is_err());
}

#[test]
fn db_open_and_close_cross_the_async_leaf_dispatch() {
    let (mut sermo, responses, cancellation) = frame::test_response_sender("db:open");
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: sermo.conversation_id(),
                route: "db:open".to_owned(),
                opener: Valor::Lista(vec![Valor::Textus(":memory:".to_owned())]),
                target: None,
            },
            responses,
            cancellation,
        )
        .expect("db open dispatch");
    let handle = loop {
        let frame = frame::sermo_recv(&mut sermo).expect("db open response");
        if frame.status == FrameStatus::Item {
            let Valor::Numerus(handle) = frame.data else {
                panic!("db open returned a non-handle value");
            };
            break handle;
        }
    };

    let (mut close_sermo, close_responses, close_cancellation) =
        frame::test_response_sender("db:close");
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: close_sermo.conversation_id(),
                route: "db:close".to_owned(),
                opener: Valor::Lista(vec![Valor::Numerus(handle)]),
                target: None,
            },
            close_responses,
            close_cancellation,
        )
        .expect("db close dispatch");
    let terminal = loop {
        let frame = frame::sermo_recv(&mut close_sermo).expect("db close response");
        if frame.status.is_terminal() {
            break frame.status;
        }
    };
    assert_eq!(terminal, FrameStatus::Done);
}

#[test]
fn invalid_db_opener_uses_deferred_structured_bind_fault() {
    let (mut sermo, responses, cancellation) = frame::test_response_sender("db:execute");
    let mut invalid_fields = std::collections::BTreeMap::new();
    invalid_fields.insert("kind".to_owned(), Valor::Textus("Other".to_owned()));
    invalid_fields.insert("value".to_owned(), Valor::Nihil);
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: sermo.conversation_id(),
                route: "db:execute".to_owned(),
                opener: Valor::Lista(vec![Valor::Tabula(invalid_fields.into())]),
                target: None,
            },
            responses,
            cancellation,
        )
        .expect("invalid opener should be deferred, not rejected at dispatch");
    let frame = frame::sermo_recv(&mut sermo).expect("bind fault frame");
    assert_eq!(frame.status, FrameStatus::Error);
    let Valor::Tabula(fields) = frame.data else {
        panic!("database bind fault must be structured");
    };
    assert!(matches!(fields.get("kind"), Some(Valor::Textus(kind)) if kind == "Bind"));
}

#[test]
fn pre_cancelled_db_request_uses_deferred_cancel_terminal() {
    let (mut sermo, responses, cancellation) = frame::test_response_sender("db:open");
    cancellation.cancel();
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: sermo.conversation_id(),
                route: "db:open".to_owned(),
                opener: Valor::Lista(vec![Valor::Textus(":memory:".to_owned())]),
                target: None,
            },
            responses,
            cancellation,
        )
        .expect("pre-cancelled request should be deferred");
    let frame = frame::sermo_recv(&mut sermo).expect("cancel terminal");
    assert_eq!(frame.status, FrameStatus::Cancel);
}

#[test]
fn real_frame_invalid_db_opener_does_not_reenter_the_frame_lock() {
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("kind".to_owned(), Valor::Textus("Other".to_owned()));
    fields.insert("value".to_owned(), Valor::Nihil);
    let mut sermo = frame::sermo_open_with_dispatch("db:execute", Arc::new(LeafDispatch));
    frame::sermo_set_opener(&mut sermo, Valor::Lista(vec![Valor::Tabula(fields.into())]));
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let status = frame::sermo_recv(&mut sermo).map(|frame| frame.status);
        let _ = sender.send(status);
    });
    assert_eq!(
        receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("invalid opener must not deadlock the frame lock"),
        Some(FrameStatus::Error)
    );
}

#[test]
fn real_frame_closed_db_handle_reports_without_reentry() {
    let mut sermo = frame::sermo_open_with_dispatch("db:close", Arc::new(LeafDispatch));
    frame::sermo_set_opener(&mut sermo, Valor::Lista(vec![Valor::Numerus(9_999_999)]));
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let status = frame::sermo_recv(&mut sermo).map(|frame| frame.status);
        let _ = sender.send(status);
    });
    assert_eq!(
        receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("closed handle must not deadlock the frame lock"),
        Some(FrameStatus::Error)
    );
}

#[test]
fn database_resource_cleanup_waits_for_last_caller_after_done() {
    let (sermo, responses, _cancellation) = frame::test_response_sender("db:open");
    let alias = sermo.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let cleanup_calls = Arc::clone(&calls);
    responses
        .set_resource_lease("Connection", 7, move || {
            cleanup_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .expect("resource cleanup installs once");
    responses.done().expect("producer sends done");
    drop(responses);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    drop(sermo);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    drop(alias);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn explicit_sermo_close_runs_database_cleanup_exactly_once() {
    let (sermo, responses, _cancellation) = frame::test_response_sender("db:begin");
    let calls = Arc::new(AtomicUsize::new(0));
    let cleanup_calls = Arc::clone(&calls);
    responses
        .set_resource_lease("Transaction", 9, move || {
            cleanup_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .expect("resource cleanup installs once");
    responses.done().expect("producer sends done");
    drop(responses);
    assert_eq!(frame::sermo_close(&sermo), Ok(true));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(sermo);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn resource_id_requires_the_lease_kind_and_closes_after_cleanup() {
    let (sermo, responses, _cancellation) = frame::test_response_sender("db:open");
    responses
        .set_resource_lease("Connection", 41, || Ok(()))
        .expect("resource lease installs");
    assert_eq!(frame::sermo_resource_id(&sermo, "Connection"), Ok(41));
    assert!(frame::sermo_resource_id(&sermo, "Transaction").is_err());
    responses.done().expect("producer sends done");
    drop(responses);
    assert_eq!(frame::sermo_close(&sermo), Ok(true));
    assert!(frame::sermo_resource_id(&sermo, "Connection").is_err());
}

#[test]
fn native_connection_lease_closes_after_last_materialized_alias() {
    let handle = native_connection();
    let (sermo, responses, _cancellation) = frame::test_response_sender("db:open");
    let alias = sermo.clone();
    responses
        .set_resource_lease("Connection", handle, move || {
            native_close(handle)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
        .expect("resource lease installs");
    responses
        .item(Valor::Numerus(handle))
        .expect("materialized handle frame");
    responses.done().expect("materialized terminal frame");
    drop(responses);
    drop(sermo);
    native_execute(handle, "CREATE TABLE retained (id INTEGER)")
        .expect("an alias keeps the connection alive");
    drop(alias);
    assert!(native_execute(handle, "CREATE TABLE closed (id INTEGER)").is_err());
}

#[test]
fn native_connection_lease_explicit_close_invalidates_retained_alias() {
    let handle = native_connection();
    let (sermo, responses, _cancellation) = frame::test_response_sender("db:open");
    let alias = sermo.clone();
    responses
        .set_resource_lease("Connection", handle, move || {
            native_close(handle)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
        .expect("resource lease installs");
    responses.done().expect("producer sends done");
    drop(responses);
    assert_eq!(frame::sermo_close(&sermo), Ok(true));
    assert!(native_execute(handle, "CREATE TABLE closed (id INTEGER)").is_err());
    drop(alias);
}
