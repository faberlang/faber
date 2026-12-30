//! Unit tests for `Arg::Map` recursion and `Arg::as_string_map` validation.

use super::Arg;

#[test]
fn as_string_map_extracts_flat_string_maps_preserving_order_and_duplicates() {
    let empty = Arg::Map(Vec::new());
    assert_eq!(empty.as_string_map(), Some(Vec::new()));

    let flat = Arg::Map(vec![
        ("X-First".to_owned(), Arg::Str("a".to_owned())),
        ("X-Dup".to_owned(), Arg::Str("1".to_owned())),
        ("X-Dup".to_owned(), Arg::Str("2".to_owned())),
    ]);
    assert_eq!(
        flat.as_string_map(),
        Some(vec![
            ("X-First".to_owned(), "a".to_owned()),
            ("X-Dup".to_owned(), "1".to_owned()),
            ("X-Dup".to_owned(), "2".to_owned()),
        ])
    );
}

#[test]
fn as_string_map_rejects_non_map_and_non_string_values() {
    for non_map in [
        Arg::Nil,
        Arg::Str("x".to_owned()),
        Arg::Int(1),
        Arg::Float(1.5),
        Arg::Bool(true),
        Arg::Bytes(vec![1, 2]),
        Arg::Strs(vec!["a".to_owned()]),
        Arg::List(vec![Arg::Str("a".to_owned())]),
    ] {
        assert_eq!(non_map.as_string_map(), None);
    }

    for bad_value in [
        Arg::Nil,
        Arg::Int(7),
        Arg::Float(2.5),
        Arg::Bool(false),
        Arg::Bytes(vec![0xab]),
        Arg::Strs(vec!["a".to_owned()]),
        Arg::List(vec![Arg::Str("a".to_owned())]),
        Arg::Map(vec![("inner".to_owned(), Arg::Str("v".to_owned()))]),
    ] {
        let mixed = Arg::Map(vec![
            ("ok".to_owned(), Arg::Str("yes".to_owned())),
            ("bad".to_owned(), bad_value),
        ]);
        assert_eq!(mixed.as_string_map(), None);
    }
}

#[test]
fn recursive_arg_map_holds_all_value_variants() {
    let nested = Arg::Map(vec![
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
                Arg::Int(1000),
                Arg::Str("item".to_owned()),
                Arg::Nil,
                Arg::Map(vec![("flag".to_owned(), Arg::Bool(false))]),
            ]),
        ),
        (
            "child".to_owned(),
            Arg::Map(vec![
                ("count".to_owned(), Arg::Int(3)),
                ("ratio".to_owned(), Arg::Float(0.5)),
            ]),
        ),
    ]);

    assert_eq!(nested.clone(), nested);
    assert_eq!(nested.as_string_map(), None);
}
