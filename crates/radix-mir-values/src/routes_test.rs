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
