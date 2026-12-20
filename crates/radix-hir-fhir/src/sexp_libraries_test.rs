use super::*;
use radix_hir::{
    LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider, LibraryRegistry,
};

fn registry(reverse: bool) -> LibraryRegistry {
    let mut registry = LibraryRegistry::default();
    let ids = if reverse {
        [DefId(10002), DefId(10001)]
    } else {
        [DefId(10001), DefId(10002)]
    };
    for id in ids {
        let identity = LibraryIdentity {
            provider: if id.0 == 10001 {
                LibraryProvider::Builtin("core".into())
            } else {
                LibraryProvider::Package("pkg".into())
            },
            module_path: vec!["m".into(), id.0.to_string()],
        };
        registry.bindings.insert(
            id,
            LibraryBinding {
                local_def_id: id,
                identity: identity.clone(),
                rust_runtime_module: Some("runtime".into()),
                rust_runtime_methods: [("z".into(), "f".into()), ("a".into(), "g".into())]
                    .into_iter()
                    .collect(),
            },
        );
        registry.items.insert(
            id,
            LibraryItem {
                def_id: id,
                identity,
                exported_name: "name".into(),
                kind: if id.0 == 10001 {
                    LibraryItemKind::Function
                } else {
                    LibraryItemKind::Struct
                },
                is_failable: true,
                is_async: false,
                rust_runtime_type: None,
                elide_rust_decl: true,
            },
        );
        let names = if reverse { ["z", "a"] } else { ["a", "z"] };
        registry
            .exports
            .insert(id, names.into_iter().map(str::to_owned).collect());
        registry.reexports.insert((id, "z".into()), "target".into());
        registry.reexports.insert((id, "a".into()), "other".into());
    }
    registry
}

#[test]
fn sexp_libraries_roundtrip_and_order() {
    let first = registry(false);
    let second = registry(true);
    let encoded = encode_libraries(&first).unwrap().to_string_compact();
    assert_eq!(
        encoded,
        encode_libraries(&second).unwrap().to_string_compact()
    );
    assert!(
        encoded
            .find(&encode_def_id(DefId(10001)).unwrap().to_string_compact())
            .unwrap()
            < encoded
                .find(&encode_def_id(DefId(10002)).unwrap().to_string_compact())
                .unwrap()
    );
    assert!(encoded.contains("(names \"a\" \"z\")"));
    assert_eq!(
        decode_libraries(&parse_text(&encoded).unwrap()).unwrap(),
        first
    );
    let empty = LibraryRegistry::default();
    assert_eq!(
        decode_libraries(&encode_libraries(&empty).unwrap()).unwrap(),
        empty
    );
}

#[test]
fn sexp_libraries_reject_duplicates_and_bad_rows() {
    for input in [
        "(libraries (bindings) (items) (exports (export (def builtin 1) (names \"x\" \"x\"))) (reexports))",
        "(libraries (bindings) (items) (exports) (reexports (reexport (def builtin 1) \"x\" \"y\") (reexport (def builtin 1) \"x\" \"z\")))",
        "(libraries (bindings) (items) (exports) (reexports (reexport (def builtin 0) \"x\" \"y\")))",
        "(libraries (bindings) (items) (exports) (reexports) (extra))",
        "(libraries (bindings (binding (def builtin 1) (def builtin 1) (identity (package \"p\") (path)) nil (methods (method \"m\" \"a\") (method \"m\" \"b\")))) (items) (exports) (reexports))",
    ] {
        assert!(
            decode_libraries(&parse_text(input).unwrap()).is_err(),
            "{input}"
        );
    }
}

#[test]
fn sexp_libraries_canonical_encoding_uses_neutral_reexports_and_empty_legacy_slots() {
    let mut registry = LibraryRegistry::default();
    let id = DefId(10001);
    let identity = LibraryIdentity {
        provider: LibraryProvider::Builtin("norma".into()),
        module_path: vec!["http".into(), "response".into()],
    };
    registry.bindings.insert(
        id,
        LibraryBinding {
            local_def_id: id,
            identity: identity.clone(),
            rust_runtime_module: None,
            rust_runtime_methods: std::collections::BTreeMap::new(),
        },
    );
    registry.items.insert(
        id,
        LibraryItem {
            def_id: id,
            identity,
            exported_name: "fetch".into(),
            kind: LibraryItemKind::Function,
            is_failable: false,
            is_async: true,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    registry
        .reexports
        .insert((id, "response".into()), "norma:http/response".into());

    let encoded = encode_libraries(&registry).unwrap().to_string_compact();
    assert!(
        !encoded.contains("::"),
        "canonical libraries section must not contain Rust `::` paths: {encoded}"
    );
    assert!(encoded.contains("nil (methods)"));
    assert!(encoded.contains("#t nil #f"));
    assert!(encoded.contains("\"norma:http/response\""));
    assert_eq!(
        decode_libraries(&parse_text(&encoded).unwrap()).unwrap(),
        registry
    );
}
