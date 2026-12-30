//! Structured leaf-fault crossing: a missing-file native leaf call
//! materializes as a `FrameError` whose typed fault is `kind` plus `path`.

use crate::HostDispatch;
use crate::Valor;
use crate::frame::{self, FrameStatus, SermoRequest};
use crate::leaf::LeafDispatch;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn missing_file_leaf_fault_exposes_fault_kind_and_fault_path() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/radix-error-channel/fault-kind";

    let mut sermo = frame::sermo_open_with_dispatch(ROUTE, Arc::new(LeafDispatch));
    frame::sermo_set_opener(&mut sermo, Valor::Textus(PATH.into()));
    let err = frame::try_sermo_materialize_textus(&mut sermo)
        .expect_err("a failed leaf reply must fail materialization");

    assert_eq!(err.issue, "frame_materialization_terminal_error");
    assert_eq!(err.fault_kind(), Some("NotFound"));
    assert_eq!(err.fault_path(), Some(PATH));
}

#[test]
fn close_after_leaf_fault_reports_kind_and_path() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/radix-close-fault";

    let mut sermo = frame::sermo_open_with_dispatch(ROUTE, Arc::new(LeafDispatch));
    frame::sermo_set_opener(&mut sermo, Valor::Textus(PATH.into()));
    loop {
        match frame::sermo_recv(&mut sermo) {
            Some(scrinium) if scrinium.status == FrameStatus::Error => break,
            Some(_) => continue,
            None => break,
        }
    }
    assert_eq!(
        frame::sermo_close(&sermo),
        Err("NotFound /nonexistent/radix-close-fault".to_owned())
    );
}

// A dispatch-route handler starts lazily on the first receive, so the fault is
// started against the public test seam instead: the leaf error terminal is
// pushed unread and `sermo_close` must still report it by kind and path.
#[test]
fn close_without_draining_leaf_fault_reports_kind_and_path() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/radix-close-fault";

    let (sermo, responses, cancellation) = frame::test_response_sender(ROUTE);
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: sermo.conversation_id(),
                route: ROUTE.to_owned(),
                opener: Valor::Textus(PATH.into()),
                target: None,
            },
            responses,
            cancellation,
        )
        .expect("the leaf dispatch must accept the route");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !sermo.released() {
        assert!(Instant::now() < deadline, "leaf fault did not release");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        frame::sermo_close(&sermo),
        Err("NotFound /nonexistent/radix-close-fault".to_owned())
    );
}

#[test]
fn byte_sized_number_list_opens_as_bytes() {
    use faber_leaf::Arg;
    let bytes = Valor::Lista(vec![Valor::Numerus(104), Valor::Numerus(105)]);
    assert_eq!(
        super::valor_to_arg(&bytes),
        Some(Arg::Bytes(vec![104, 105]))
    );
    let wide = Valor::Lista(vec![Valor::Numerus(104), Valor::Numerus(300)]);
    assert!(matches!(super::valor_to_arg(&wide), Some(Arg::List(_))));
}

// PERF: a pure clock read must be answered inline on the calling thread — no
// spawned handler, no condvar wait. The non-blocking readiness receive below
// starts dispatch itself and must find the reply already resident, with no
// yield or sleep anywhere in between. On the spawned-handler path this first
// receive deterministically returns `None`: the handler thread's push needs
// the sermo lock this receive holds until it returns, so the reply can only
// land after the assertion has already failed (the narrow scheduling race
// the old path loses by construction). No spawned-handler counter exists to
// also assert the thread count; the resident reply is the red assertion.
#[test]
fn pure_clock_read_reply_is_resident_without_scheduling() {
    let mut sermo = frame::sermo_open("tempus:monotonicum");

    let reply = frame::sermo_recv_ready(&mut sermo)
        .expect("pure clock read answers inline, resident without scheduling");
    assert_eq!(reply.status, FrameStatus::Item);
    match reply.data {
        Valor::Numerus(nanos) => assert!(nanos >= 0, "monotonicum reads are non-negative"),
        other => panic!("monotonicum replies numerus, got {other:?}"),
    }

    let terminal =
        frame::sermo_recv_ready(&mut sermo).expect("inline reply carries its terminal too");
    assert_eq!(terminal.status, FrameStatus::Done);
    assert!(sermo.incoming_drained());
    assert!(sermo.released());
    assert!(!sermo.handler_task_held());
}

// The three pure routes answer inline across repeated calls, each reply a
// plausible clock reading and each conversation closed by its own terminal.
// The non-decrease check binds only the two monotonic clocks: `tempus:nunc`
// reads the wall clock, which the host may legitimately step backwards.
#[test]
fn pure_clock_routes_answer_repeatedly_with_plausible_readings() {
    for route in ["tempus:nunc", "tempus:monotonicum", "tempus:activum"] {
        let monotone = route != "tempus:nunc";
        let mut previous: Option<i64> = None;
        for _ in 0..3 {
            let mut sermo = frame::sermo_open(route);
            let reply = frame::sermo_recv_ready(&mut sermo)
                .unwrap_or_else(|| panic!("{route} reply resident without scheduling"));
            assert_eq!(reply.status, FrameStatus::Item, "{route}");
            let Valor::Numerus(nanos) = reply.data else {
                panic!("{route} replies numerus, got {:?}", reply.data);
            };
            assert!(nanos >= 0, "{route} reads are non-negative");
            if let Some(before) = previous
                && monotone
            {
                assert!(nanos >= before, "{route} must not go backwards");
            }
            previous = Some(nanos);
            let terminal = frame::sermo_recv_ready(&mut sermo).expect("{route} terminal resident");
            assert_eq!(terminal.status, FrameStatus::Done, "{route}");
            assert!(sermo.incoming_drained(), "{route}");
        }
    }
}

#[test]
fn synchronous_pure_clock_reads_finish_repeatedly_with_one_terminal() {
    for route in ["tempus:nunc", "tempus:monotonicum", "tempus:activum"] {
        for _ in 0..3 {
            let mut sermo = frame::sermo_open(route);
            let reply = frame::sermo_recv(&mut sermo)
                .unwrap_or_else(|| panic!("{route} synchronous read returns an item"));
            assert_eq!(reply.status, FrameStatus::Item, "{route}");
            assert!(
                matches!(reply.data, Valor::Numerus(value) if value >= 0),
                "{route}"
            );

            let terminal = frame::sermo_recv(&mut sermo)
                .unwrap_or_else(|| panic!("{route} synchronous read returns a terminal"));
            assert_eq!(terminal.status, FrameStatus::Done, "{route}");
            assert!(sermo.incoming_drained(), "{route}");
            assert!(sermo.released(), "{route}");
            assert!(
                frame::sermo_recv(&mut sermo).is_none(),
                "{route} has one terminal"
            );
        }
    }
}

// The sleeping route is not a pure read: it keeps the asynchronous handler
// path, and its reply arrives through the blocking receive after the sleep.
#[test]
fn dormiet_still_answers_asynchronously() {
    let mut sermo = frame::sermo_open("tempus:dormiet");
    frame::sermo_set_opener(&mut sermo, Valor::Numerus(10));

    let terminal = frame::sermo_recv(&mut sermo).expect("dormiet terminal after the sleep");
    assert_eq!(terminal.status, FrameStatus::Done);
    assert!(sermo.incoming_drained());
    assert!(sermo.released());
}

// A bad `tempus:nunc` opener must produce the identical typed error terminal
// on the inline path (default dispatch) and on the spawned path (explicit
// `LeafDispatch` override): same issue, same fault kind, same fault path.
#[test]
fn nunc_bad_arguments_keep_the_spawned_path_error_terminal() {
    let inline_error = {
        let mut sermo = frame::sermo_open("tempus:nunc");
        frame::sermo_set_opener(&mut sermo, Valor::Textus("bad".into()));
        frame::try_sermo_materialize_valor(&mut sermo)
            .expect_err("bad tempus:nunc arguments must fail")
    };
    let spawned_error = {
        let mut sermo = frame::sermo_open_with_dispatch("tempus:nunc", Arc::new(LeafDispatch));
        frame::sermo_set_opener(&mut sermo, Valor::Textus("bad".into()));
        frame::try_sermo_materialize_valor(&mut sermo)
            .expect_err("bad tempus:nunc arguments must fail")
    };
    assert_eq!(inline_error.issue, spawned_error.issue);
    assert_eq!(inline_error.fault_kind(), Some("InvalidArgument"));
    assert_eq!(inline_error.fault_kind(), spawned_error.fault_kind());
    assert_eq!(inline_error.fault_path(), spawned_error.fault_path());
}

// A non-pure leaf route still takes the spawned `LeafDispatch` handler and
// answers through it (here: the fs fault terminal for a missing file).
#[test]
fn non_pure_leaf_route_still_spawns_and_answers() {
    let mut sermo = frame::sermo_open("solum:lege");
    frame::sermo_set_opener(
        &mut sermo,
        Valor::Textus("/nonexistent/radix-non-pure-spawn".into()),
    );

    let terminal =
        frame::sermo_recv(&mut sermo).expect("fs fault terminal from the spawned handler");
    assert_eq!(terminal.status, FrameStatus::Error);
    assert_eq!(
        frame::sermo_close(&sermo),
        Err("NotFound /nonexistent/radix-non-pure-spawn".to_owned())
    );
}

fn arg_to_reply(arg: &faber_leaf::Arg) -> faber_leaf::Reply {
    use faber_leaf::{Arg, Reply};
    match arg {
        Arg::Nil => Reply::Nil,
        Arg::Str(value) => Reply::Str(value.clone()),
        Arg::Int(value) => Reply::Int(*value),
        Arg::Float(value) => Reply::Float(*value),
        Arg::Bool(value) => Reply::Bool(*value),
        Arg::Bytes(value) => Reply::Bytes(value.clone()),
        Arg::Strs(value) => Reply::Strs(value.clone()),
        Arg::Map(rows) => Reply::Map(
            rows.iter()
                .map(|(k, v)| (k.clone(), arg_to_reply(v)))
                .collect(),
        ),
        Arg::List(items) => Reply::List(items.iter().map(arg_to_reply).collect()),
    }
}

fn mixed_tabula_fixture() -> Valor {
    use crate::Tabula;
    use std::collections::BTreeMap;

    let nested_fields = BTreeMap::from([
        ("count".to_owned(), Valor::Numerus(99)),
        ("empty".to_owned(), Valor::Nihil),
        ("label".to_owned(), Valor::Textus("inner".to_owned())),
    ]);
    let list_child_fields = BTreeMap::from([("ok".to_owned(), Valor::Bivalens(true))]);
    let fields = BTreeMap::from([
        ("str".to_owned(), Valor::Textus("hello".to_owned())),
        ("int".to_owned(), Valor::Numerus(-42)),
        ("float".to_owned(), Valor::Fractus(3.25)),
        ("bool".to_owned(), Valor::Bivalens(true)),
        ("nil".to_owned(), Valor::Nihil),
        ("bytes".to_owned(), Valor::Octeti(vec![0x00, 0x7f, 0xff])),
        (
            "strs".to_owned(),
            Valor::Lista(vec![
                Valor::Textus("alpha".to_owned()),
                Valor::Textus("beta".to_owned()),
            ]),
        ),
        (
            "list".to_owned(),
            Valor::Lista(vec![
                Valor::Numerus(1024),
                Valor::Textus("elem".to_owned()),
                Valor::Bivalens(false),
                Valor::Nihil,
                Valor::Tabula(list_child_fields.into()),
            ]),
        ),
        ("nested".to_owned(), Valor::Tabula(nested_fields.into())),
    ]);
    let order = [
        "str", "int", "float", "bool", "nil", "bytes", "strs", "list", "nested",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    Valor::Tabula(Tabula::ordered(fields, order))
}

#[test]
fn tabula_valor_to_arg_and_reply_round_trip_recursive_mixed_values() {
    use faber_leaf::Arg;

    let tabula = mixed_tabula_fixture();
    let expected_entries = vec![
        ("str".to_owned(), Arg::Str("hello".to_owned())),
        ("int".to_owned(), Arg::Int(-42)),
        ("float".to_owned(), Arg::Float(3.25)),
        ("bool".to_owned(), Arg::Bool(true)),
        ("nil".to_owned(), Arg::Nil),
        ("bytes".to_owned(), Arg::Bytes(vec![0x00, 0x7f, 0xff])),
        (
            "strs".to_owned(),
            Arg::Strs(vec!["alpha".to_owned(), "beta".to_owned()]),
        ),
        (
            "list".to_owned(),
            Arg::List(vec![
                Arg::Int(1024),
                Arg::Str("elem".to_owned()),
                Arg::Bool(false),
                Arg::Nil,
                Arg::Map(vec![("ok".to_owned(), Arg::Bool(true))]),
            ]),
        ),
        (
            "nested".to_owned(),
            Arg::Map(vec![
                ("count".to_owned(), Arg::Int(99)),
                ("empty".to_owned(), Arg::Nil),
                ("label".to_owned(), Arg::Str("inner".to_owned())),
            ]),
        ),
    ];

    let encoded = super::valor_to_arg(&tabula).expect("Tabula must convert to Arg::Map");
    assert_eq!(encoded, Arg::Map(expected_entries.clone()));

    // Round-trip via reply_to_valor -> valor_to_arg (BTreeMap key-sorted order).
    let round_tripped_valor = super::reply_to_valor(arg_to_reply(&encoded));
    assert_eq!(round_tripped_valor, tabula);
    let round_tripped_arg =
        super::valor_to_arg(&round_tripped_valor).expect("round-tripped Tabula converts");
    let mut expected_sorted = expected_entries;
    expected_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(round_tripped_arg, Arg::Map(expected_sorted));
}
