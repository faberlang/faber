use super::db_opener_args;
use crate::value::Value;
use crate::{MapKey, serve_route};
use faber_leaf::Arg;
use std::cell::RefCell;
use std::rc::Rc;

fn list(values: Vec<Value>) -> Value {
    Value::Array(Rc::new(RefCell::new(values)))
}

#[test]
fn db_arguments_keep_numeric_lists_as_lists_and_preserve_null() {
    let opener = list(vec![
        Value::Int(7),
        list(vec![Value::Int(1), Value::Int(2)]),
        Value::Nil,
        Value::Float(1.25),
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
fn db_arguments_accept_only_explicit_blob_tag_for_raw_faber_byte_lists() {
    let mut fields = handroll::FxHashMap::default();
    fields.insert(MapKey::Str("kind".to_owned()), Value::Str("Blob".into()));
    fields.insert(
        MapKey::Str("value".to_owned()),
        list(vec![Value::Int(1), Value::Int(255)]),
    );
    let opener = Value::Map(Rc::new(RefCell::new(fields)));
    assert_eq!(
        db_opener_args(&opener).unwrap(),
        vec![Arg::Bytes(vec![1, 255])]
    );
}

#[test]
fn db_arguments_reject_unrecognized_nested_maps_without_dropping_fields() {
    let mut fields = handroll::FxHashMap::default();
    fields.insert(MapKey::Str("kind".to_owned()), Value::Str("Other".into()));
    fields.insert(
        MapKey::Str("value".to_owned()),
        list(vec![Value::Int(1), Value::Str("bad".into())]),
    );
    assert!(db_opener_args(&Value::Map(Rc::new(RefCell::new(fields)))).is_err());
}

#[test]
fn db_runner_route_reuses_a_session_for_execute_query_and_next() {
    let mut host = crate::host::BufferHost::default();
    let open = serve_route(
        &mut host,
        "db:open",
        &Value::Str(":memory:".into()),
        radix_lexer::Span::default(),
    )
    .expect("db open route")
    .expect("db open success");
    let Value::Int(handle) = &open[0] else {
        panic!("db open must return an integer handle: {open:?}");
    };
    let mut execute = |sql: &str| {
        let args = list(vec![
            Value::Int(*handle),
            Value::Str(sql.to_owned().into()),
            list(Vec::new()),
        ]);
        serve_route(&mut host, "db:execute", &args, radix_lexer::Span::default())
            .expect("db execute route")
            .expect("db execute success")
    };
    execute("CREATE TABLE item (id INTEGER PRIMARY KEY, note TEXT, amount REAL, raw BLOB)");
    execute("INSERT INTO item(note, amount, raw) VALUES (NULL, 1.25, x'0102')");
    let query = list(vec![
        Value::Int(*handle),
        Value::Str("SELECT note, amount, raw FROM item".into()),
        list(Vec::new()),
    ]);
    let metadata = serve_route(&mut host, "db:query", &query, radix_lexer::Span::default())
        .expect("db query route")
        .expect("db query success");
    assert!(matches!(metadata.first(), Some(Value::Map(_))));
    let next = serve_route(
        &mut host,
        "db:next",
        &list(vec![Value::Int(*handle)]),
        radix_lexer::Span::default(),
    )
    .expect("db next route")
    .expect("db next success");
    let Value::Map(row) = &next[0] else {
        panic!("db next must return a row map: {next:?}");
    };
    assert!(row.borrow().contains_key(&MapKey::Str("done".to_owned())));
    let _ = serve_route(
        &mut host,
        "db:close",
        &list(vec![Value::Int(*handle)]),
        radix_lexer::Span::default(),
    )
    .expect("db close route")
    .expect("db close success");
}

#[test]
fn db_transaction_lease_cleanup_rolls_back_and_invalidates_child() {
    let mut host = crate::host::BufferHost::default();
    let mut call = |route: &str, opener: Value| {
        serve_route(&mut host, route, &opener, radix_lexer::Span::default())
            .expect("database route")
    };
    let open = call("db:open", Value::Str(":memory:".into())).unwrap();
    let Value::Int(connection) = open[0] else {
        panic!("connection")
    };
    let execute = |sql: &str| {
        list(vec![
            Value::Int(connection),
            Value::Str(sql.into()),
            list(vec![]),
        ])
    };
    call(
        "db:execute",
        execute("CREATE TABLE item (value INTEGER UNIQUE)"),
    )
    .unwrap();
    let begin = list(vec![Value::Int(connection), Value::Str("Immediate".into())]);
    let tx_reply = call("db:begin", begin.clone()).unwrap();
    let Value::Int(tx) = tx_reply[0] else {
        panic!("transaction")
    };
    let prepare = list(vec![
        Value::Int(connection),
        Value::Int(tx),
        Value::Str("INSERT INTO item VALUES (?1)".into()),
    ]);
    let prepared = call("db:prepare", prepare).unwrap();
    let Value::Int(stmt) = prepared[0] else {
        panic!("statement")
    };
    let args = |n| {
        list(vec![
            Value::Int(connection),
            Value::Int(tx),
            Value::Int(stmt),
            list(vec![Value::Int(n)]),
        ])
    };
    call("db:prepared_execute", args(31)).unwrap();
    let mut lease = crate::sermo::db_resource_cleanup("db:begin", &begin, Some(tx)).unwrap();
    lease.cleanup.take().unwrap()().unwrap();
    assert!(call("db:prepared_execute", args(32)).is_err());
    let result = call("db:execute", execute("INSERT INTO item VALUES (31)")).unwrap();
    let Value::Map(fields) = &result[0] else {
        panic!("result")
    };
    assert!(matches!(
        fields.borrow().get(&MapKey::Str("rows_changed".into())),
        Some(Value::Int(1))
    ));
    assert!(call("db:execute", execute("INSERT INTO item VALUES (31)")).is_err());
    call("db:close", list(vec![Value::Int(connection)])).unwrap();
}
