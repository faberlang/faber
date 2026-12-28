//! Leaf-route opener conversion: a `lista<b8>` byte list must reach the leaf
//! as bytes whether it is the whole opener or one element of an argument list.

use super::*;
use crate::host::BufferHost;
use crate::value::LedgerValue;
use std::{cell::RefCell, rc::Rc};

fn list(items: Vec<Value>) -> Value {
    Value::Array(Rc::new(RefCell::new(items)))
}

fn byte_list(bytes: &[u8]) -> Value {
    list(bytes.iter().map(|b| Value::UInt(u64::from(*b))).collect())
}

fn serve(route: &str, opener: &Value) -> Result<Vec<Value>, Value> {
    let mut host = BufferHost::default();
    serve_route(&mut host, route, opener, Span::default()).expect("leaf route")
}

#[test]
fn ledger_value_to_arg_keeps_insertion_order() {
    let mut ledger = LedgerValue::new();
    for (key, text) in [("b", "2"), ("a", "1"), ("c", "3")] {
        ledger.insert(
            MapKey::Str(key.to_owned()),
            Value::Str(text.to_owned().into()),
        );
    }
    let arg = value_to_arg(&Value::Ledger(Rc::new(RefCell::new(ledger))));
    let Some(Arg::Map(fields)) = arg else {
        panic!("ledger did not convert to a map argument");
    };
    let names: Vec<&str> = fields.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["b", "a", "c"]);
}

#[test]
fn consolum_funde_writes_a_whole_opener_byte_list() {
    assert_eq!(serve("consolum:funde", &byte_list(b"ok\n")), Ok(Vec::new()));
}

#[test]
fn consolum_funde_writes_a_signed_int_byte_list() {
    let opener = list(b"ok\n".iter().map(|b| Value::Int(i64::from(*b))).collect());
    assert_eq!(serve("consolum:funde", &opener), Ok(Vec::new()));
}

#[test]
fn consolum_funde_writes_a_single_byte_list() {
    assert_eq!(serve("consolum:funde", &byte_list(b"\n")), Ok(Vec::new()));
}

#[test]
fn solum_funde_writes_a_nested_signed_int_byte_list() {
    // Reviewer repro: a `list<int>` payload must reach the write as bytes,
    // exactly like an explicit `bytes` value — not as a positional list.
    let path =
        std::env::temp_dir().join(format!("radix-routes-test-{}-int.bin", std::process::id()));
    let path_text = path.to_string_lossy().into_owned();
    let opener = list(vec![
        Value::Str(path_text.clone().into()),
        list(vec![Value::Int(0x6f), Value::Int(0x6b)]),
    ]);
    assert_eq!(serve("solum:funde", &opener), Ok(Vec::new()));
    let read = serve("solum:hauri", &Value::Str(path_text.into()));
    std::fs::remove_file(&path).expect("remove scratch file");
    assert_eq!(read, Ok(vec![Value::Bytes(vec![0x6f, 0x6b].into())]));
}

#[test]
fn solum_funde_does_not_convert_a_non_byte_int_list() {
    // A list with an out-of-range element, or a non-integer element, is not
    // a byte list: it keeps the generic list path and the leaf refuses it —
    // nothing is written.
    let path = std::env::temp_dir().join(format!(
        "radix-routes-test-{}-nonbyte.bin",
        std::process::id()
    ));
    let path_text = path.to_string_lossy().into_owned();
    for data in [
        list(vec![Value::Int(300), Value::Int(0x6b)]),
        list(vec![Value::Int(0x6f), Value::Str("not an integer".into())]),
    ] {
        let opener = list(vec![Value::Str(path_text.clone().into()), data]);
        assert!(
            serve("solum:funde", &opener).is_err(),
            "non-byte list must be refused"
        );
    }
    assert!(
        !path.exists(),
        "a refused non-byte list must not write the file"
    );
}

#[test]
fn solum_funde_round_trips_a_nested_byte_list() {
    let path = std::env::temp_dir().join(format!("radix-routes-test-{}.bin", std::process::id()));
    let path_text = path.to_string_lossy().into_owned();
    let data = [0x68_u8, 0x69, 0x00, 0xff];
    let opener = list(vec![Value::Str(path_text.clone().into()), byte_list(&data)]);
    assert_eq!(serve("solum:funde", &opener), Ok(Vec::new()));
    let read = serve("solum:hauri", &Value::Str(path_text.into()));
    std::fs::remove_file(&path).expect("remove scratch file");
    assert_eq!(read, Ok(vec![Value::Bytes(data.to_vec().into())]));
}

#[test]
fn leaf_failure_data_is_a_kind_path_record() {
    const PATH: &str = "/nonexistent/radix-error-channel/x";
    let failure = serve("solum:lege", &Value::Str(PATH.to_owned().into()))
        .expect_err("a missing file must fail");
    let Value::Map(entries) = &failure else {
        panic!("leaf failure data must be a kind/path map: {failure:?}");
    };
    let entries = entries.borrow();
    assert_eq!(
        entries.len(),
        2,
        "the record holds exactly kind and path: {entries:?}"
    );
    assert_eq!(
        entries.get(&MapKey::Str("kind".to_owned())),
        Some(&Value::Str("NotFound".into()))
    );
    assert_eq!(
        entries.get(&MapKey::Str("path".to_owned())),
        Some(&Value::Str(PATH.to_owned().into()))
    );
}

#[test]
fn solum_hauri_reply_reaches_consolum_funde() {
    let path = std::env::temp_dir().join(format!("radix-routes-chain-{}.bin", std::process::id()));
    let path_text = path.to_string_lossy().into_owned();
    let data = b"chain\n".to_vec();
    let opener = list(vec![Value::Str(path_text.clone().into()), byte_list(&data)]);
    assert_eq!(serve("solum:funde", &opener), Ok(Vec::new()));
    let read = serve("solum:hauri", &Value::Str(path_text.into())).expect("read bytes");
    std::fs::remove_file(&path).expect("remove scratch file");
    assert_eq!(read, vec![Value::Bytes(data.into())]);
    // The `solum.read_bytes` reply value is accepted by `consolum` write as a
    // whole-opener byte value, with no re-wrapping or text round trip.
    assert_eq!(serve("consolum:funde", &read[0]), Ok(Vec::new()));
}

#[test]
fn solum_append_octetos_round_trips_chunks() {
    let path = std::env::temp_dir().join(format!("radix-append-chunks-{}.bin", std::process::id()));
    let name = path.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&path);
    for chunk in [&b"HD"[..], &[0, 255, 0xc0][..], &[][..], &[0x80, 7][..]] {
        let opener = list(vec![Value::Str(name.clone().into()), byte_list(chunk)]);
        assert_eq!(serve("solum:apponet", &opener), Ok(Vec::new()));
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        [72, 68, 0, 255, 0xc0, 0x80, 7]
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn faber_exit_delegates_to_host_exit() {
    let result = std::panic::catch_unwind(|| {
        let mut host = BufferHost::default();
        let _ = serve_route(&mut host, "faber:exit", &Value::Int(7), Span::default());
    });
    assert!(result.is_err(), "faber:exit must invoke Host::exit");
    assert!(
        serve("faber:exit", &Value::Str("bad".into())).is_err(),
        "non-integer faber:exit opener must fail"
    );
}

#[test]
fn faber_db_routes_use_strict_opener_and_cleanup() {
    let conn = serve("faber:db/open", &Value::Str(":memory:".into())).expect("open memory db");
    let [Value::Int(id)] = conn.as_slice() else {
        panic!("expected integer connection handle, got {conn:?}");
    };
    let lease = crate::sermo::db_resource_cleanup(
        "faber:db/open",
        &Value::Str(":memory:".into()),
        Some(*id),
    );
    assert!(
        lease.is_some(),
        "faber:db/open must register connection cleanup lease"
    );
    let _ = serve("faber:db/close", &Value::Int(*id));
}

fn arg_to_reply(arg: &Arg) -> Reply {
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

fn assert_recursive_map_entries(entries: &[(String, Arg)]) {
    let find = |rows: &[(String, Arg)], key: &str| -> Arg {
        rows.iter()
            .find(|(k, _)| k == key)
            .map_or_else(|| panic!("missing key {key}"), |(_, v)| v.clone())
    };
    assert_eq!(entries.len(), 9);
    assert_eq!(find(entries, "str"), Arg::Str("hello".to_owned()));
    assert_eq!(find(entries, "int"), Arg::Int(-42));
    assert_eq!(find(entries, "float"), Arg::Float(3.25));
    assert_eq!(find(entries, "bool"), Arg::Bool(true));
    assert_eq!(find(entries, "nil"), Arg::Nil);
    assert_eq!(find(entries, "bytes"), Arg::Bytes(vec![0x00, 0x7f, 0xff]));
    assert_eq!(
        find(entries, "strs"),
        Arg::Strs(vec!["alpha".to_owned(), "beta".to_owned()])
    );
    assert_eq!(
        find(entries, "list"),
        Arg::List(vec![
            Arg::Int(1024),
            Arg::Str("elem".to_owned()),
            Arg::Bool(false),
            Arg::Nil,
            Arg::Map(vec![("ok".to_owned(), Arg::Bool(true))]),
        ])
    );
    let Arg::Map(nested_entries) = find(entries, "nested") else {
        panic!("expected nested Arg::Map");
    };
    assert_eq!(find(&nested_entries, "count"), Arg::Int(99));
    assert_eq!(find(&nested_entries, "empty"), Arg::Nil);
    assert_eq!(find(&nested_entries, "label"), Arg::Str("inner".to_owned()));
}

#[test]
fn map_and_ledger_encode_recursive_mixed_values_losslessly() {
    let mut inner_map = FxHashMap::default();
    inner_map.insert(MapKey::Str("count".to_owned()), Value::Int(99));
    inner_map.insert(MapKey::Str("empty".to_owned()), Value::Nil);
    inner_map.insert(MapKey::Str("label".to_owned()), Value::Str("inner".into()));

    let mut list_map = FxHashMap::default();
    list_map.insert(MapKey::Str("ok".to_owned()), Value::Bool(true));

    let mut ledger = LedgerValue::new();
    ledger.insert(MapKey::Str("str".to_owned()), Value::Str("hello".into()));
    ledger.insert(MapKey::Str("int".to_owned()), Value::Int(-42));
    ledger.insert(MapKey::Str("float".to_owned()), Value::Float(3.25));
    ledger.insert(MapKey::Str("bool".to_owned()), Value::Bool(true));
    ledger.insert(MapKey::Str("nil".to_owned()), Value::Nil);
    ledger.insert(
        MapKey::Str("bytes".to_owned()),
        Value::Bytes(vec![0x00, 0x7f, 0xff].into()),
    );
    ledger.insert(
        MapKey::Str("strs".to_owned()),
        list(vec![Value::Str("alpha".into()), Value::Str("beta".into())]),
    );
    ledger.insert(
        MapKey::Str("list".to_owned()),
        list(vec![
            Value::Int(1024),
            Value::Str("elem".into()),
            Value::Bool(false),
            Value::Nil,
            Value::Map(Rc::new(RefCell::new(list_map))),
        ]),
    );
    ledger.insert(
        MapKey::Str("nested".to_owned()),
        Value::Map(Rc::new(RefCell::new(inner_map))),
    );
    // Non-string keys are skipped cleanly without dropping valid entries.
    ledger.insert(MapKey::Int(7), Value::Int(8));

    let ledger_arg = value_to_arg(&Value::Ledger(Rc::new(RefCell::new(ledger))))
        .expect("ledger must convert to Arg::Map");
    let Arg::Map(entries) = &ledger_arg else {
        panic!("expected Arg::Map, got {ledger_arg:?}");
    };
    let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
            "str", "int", "float", "bool", "nil", "bytes", "strs", "list", "nested"
        ]
    );
    assert_recursive_map_entries(entries);

    // Round-trip through reply_to_value -> Value::Map -> value_to_arg.
    let round_tripped_val =
        reply_to_value(arg_to_reply(&ledger_arg)).expect("reply_to_value produces Value::Map");
    let round_tripped_arg =
        value_to_arg(&round_tripped_val).expect("round-tripped Value::Map converts to Arg::Map");
    let Arg::Map(rt_entries) = round_tripped_arg else {
        panic!("expected round-tripped Arg::Map");
    };
    assert_recursive_map_entries(&rt_entries);
}
