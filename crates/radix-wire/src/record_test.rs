use radix_sexp::sexp::{self, Sexp};

use super::{
    RecordBuilder, RecordError, RecordLimits, RecordSchema, RecordView, UnknownKeyPolicy,
    is_valid_kebab_key, validate_bounded_value, validate_format2_sections, validate_keyed_tree,
};
use crate::envelope::parse_format2_envelope;

const HIR_ROOT_SCHEMA: RecordSchema = RecordSchema::new(
    "hir",
    &["interner", "module", "source", "type-table"],
    &["callable-discipline", "function-facts", "presentation"],
);

const INTERNER_SCHEMA: RecordSchema = RecordSchema::new("interner", &[], &["symbols"]);
const MODULE_SCHEMA: RecordSchema = RecordSchema::new("module", &[], &["entry", "items"]);
const SOURCE_SCHEMA: RecordSchema = RecordSchema::new("source", &[], &["content-hash", "path"]);
const TYPE_TABLE_SCHEMA: RecordSchema = RecordSchema::new("type-table", &[], &["types"]);
const ITEM_SCHEMA: RecordSchema = RecordSchema::new("item", &["def", "id", "kind", "span"], &[]);

fn lookup_test_schema(tag: &str) -> Option<RecordSchema> {
    match tag {
        "interner" => Some(INTERNER_SCHEMA),
        "module" => Some(MODULE_SCHEMA),
        "source" => Some(SOURCE_SCHEMA),
        "type-table" => Some(TYPE_TABLE_SCHEMA),
        "item" => Some(ITEM_SCHEMA),
        _ => None,
    }
}

#[test]
fn kebab_key_validation_and_builder_default_omission() {
    assert!(is_valid_kebab_key("a"));
    assert!(is_valid_kebab_key("content-hash"));
    assert!(is_valid_kebab_key("type-table-2"));
    for bad in [
        "",
        "A",
        "1a",
        "-a",
        "content_hash",
        "content.hash",
        "fooBar",
    ] {
        assert!(!is_valid_kebab_key(bad), "expected invalid key: {bad}");
    }

    let fn_schema = RecordSchema::new(
        "function",
        &["name"],
        &["body", "is-async", "parameters", "path", "slot-count"],
    );
    let mut builder = RecordBuilder::new(fn_schema, "hir/module/fn[0]").unwrap();
    builder.field("name", Sexp::Str("main".to_owned()));
    builder.flag("is-async", false);
    builder.opt("body", None);
    builder.non_empty_list("parameters", Vec::new());
    builder.non_empty_str("path", "");
    builder.non_zero_u64("slot-count", 0);
    let emitted = builder.build().unwrap();
    assert_eq!(emitted.to_string_compact(), "(function (name \"main\"))");

    // Non-default values are emitted in strictly ascending raw UTF-8 byte order.
    let mut full = RecordBuilder::new(fn_schema, "hir/module/fn[1]").unwrap();
    full.non_zero_u64("slot-count", 4);
    full.non_empty_str("path", "a.fab");
    full.non_empty_list("parameters", vec![Sexp::Symbol("p".to_owned())]);
    full.flag("is-async", true);
    full.opt("body", Some(Sexp::Symbol("b".to_owned())));
    full.field("name", Sexp::Str("run".to_owned()));
    let built = full.build().unwrap();

    let view = RecordView::parse_with_schema(
        &built,
        fn_schema,
        UnknownKeyPolicy::Reject,
        &RecordLimits::default(),
        "hir/module/fn[1]",
    )
    .unwrap();
    assert_eq!(view.tag(), "function");
    assert!(view.flag("is-async").unwrap());
    assert_eq!(view.str_or_empty("path").unwrap(), "a.fab");
    assert_eq!(view.u64_or_zero("slot-count").unwrap(), 4);
    assert_eq!(
        view.list_or_empty("parameters").unwrap(),
        &[Sexp::Symbol("p".to_owned())]
    );
    let keys: Vec<&str> = view.iter().map(|(k, _)| k).collect();
    assert_eq!(
        keys,
        vec![
            "body",
            "is-async",
            "name",
            "parameters",
            "path",
            "slot-count"
        ]
    );
}

#[test]
fn builder_rejects_meta_duplicates_unsupported_and_missing_required() {
    assert_eq!(
        RecordBuilder::new(RecordSchema::new("meta", &[], &[]), "hir/meta").err(),
        Some(RecordError::ForbiddenMeta {
            path: "hir/meta".to_owned()
        })
    );

    let mut meta_field = RecordBuilder::unconstrained("source", "hir/source").unwrap();
    meta_field.field("meta", Sexp::Bool(true));
    assert_eq!(
        meta_field.build(),
        Err(RecordError::ForbiddenMeta {
            path: "hir/source/meta".to_owned()
        })
    );

    let mut nested_meta = RecordBuilder::new(SOURCE_SCHEMA, "hir/source").unwrap();
    nested_meta.field("path", sexp::parse("(wrap (meta 1))").unwrap());
    assert_eq!(
        nested_meta.build(),
        Err(RecordError::ForbiddenMeta {
            path: "hir/source/path".to_owned()
        })
    );

    let mut dup = RecordBuilder::new(SOURCE_SCHEMA, "hir/source").unwrap();
    dup.field("path", Sexp::Str("a".to_owned()));
    dup.field("path", Sexp::Str("b".to_owned()));
    assert!(matches!(dup.build(), Err(RecordError::DuplicateKey { .. })));

    let mut bad_field = RecordBuilder::new(SOURCE_SCHEMA, "hir/source").unwrap();
    bad_field.field("bogus", Sexp::Uint(1));
    assert!(matches!(
        bad_field.build(),
        Err(RecordError::UnsupportedField { .. })
    ));

    let missing_req = RecordBuilder::new(ITEM_SCHEMA, "hir/item").unwrap();
    assert!(matches!(
        missing_req.build(),
        Err(RecordError::MissingRequiredField { .. })
    ));
}

#[test]
fn format2_conformance_vectors_valid_and_invalid() {
    // 1. valid-minimal-bare
    let valid_minimal = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (path "minimal.fab"))
  (type-table)
)
"#;
    let (_, min_sections) = parse_format2_envelope(valid_minimal, "hir", 2, 0).unwrap();
    validate_format2_sections(
        &min_sections,
        HIR_ROOT_SCHEMA,
        lookup_test_schema,
        UnknownKeyPolicy::Skip,
        &RecordLimits::default(),
        "hir",
    )
    .expect("valid-minimal-bare passes");

    // 2. valid-unknown-advisory-key: passes under Skip, fails under Reject.
    let valid_unknown = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (path "minimal.fab") (z-advisory-hint "safe-to-skip"))
  (type-table)
  (z-future-advisory-section (note "unknown optional root section"))
)
"#;
    let (_, unknown_sections) = parse_format2_envelope(valid_unknown, "hir", 2, 0).unwrap();
    validate_format2_sections(
        &unknown_sections,
        HIR_ROOT_SCHEMA,
        lookup_test_schema,
        UnknownKeyPolicy::Skip,
        &RecordLimits::default(),
        "hir",
    )
    .expect("valid-unknown-advisory-key passes with unknown skipping");

    // Verify RecordView cleanly skips the unknown advisory key while keeping known fields intact.
    let source_view = RecordView::parse_with_schema(
        &unknown_sections[2],
        SOURCE_SCHEMA,
        UnknownKeyPolicy::Skip,
        &RecordLimits::unknown_field_default(),
        "hir/source",
    )
    .unwrap();
    assert_eq!(source_view.str_or_empty("path").unwrap(), "minimal.fab");
    assert_eq!(source_view.skipped_unknown_count(), 1);
    assert!(source_view.get("z-advisory-hint").is_none());

    assert!(matches!(
        validate_format2_sections(
            &unknown_sections,
            HIR_ROOT_SCHEMA,
            lookup_test_schema,
            UnknownKeyPolicy::Reject,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::UnsupportedField { .. })
    ));

    // 3. invalid-unsorted-keys
    let invalid_unsorted = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (path "bad.fab") (content-hash "abc"))
  (type-table)
)
"#;
    let (_, unsorted_sections) = parse_format2_envelope(invalid_unsorted, "hir", 2, 0).unwrap();
    assert!(matches!(
        validate_format2_sections(
            &unsorted_sections,
            HIR_ROOT_SCHEMA,
            lookup_test_schema,
            UnknownKeyPolicy::Skip,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::UnsortedKeys { ref previous, ref key, .. })
            if previous == "path" && key == "content-hash"
    ));

    // 4. invalid-duplicate-keys
    let invalid_dup = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (path "a.fab") (path "b.fab"))
  (type-table)
)
"#;
    let (_, dup_sections) = parse_format2_envelope(invalid_dup, "hir", 2, 0).unwrap();
    assert!(matches!(
        validate_format2_sections(
            &dup_sections,
            HIR_ROOT_SCHEMA,
            lookup_test_schema,
            UnknownKeyPolicy::Skip,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::DuplicateKey { ref key, .. }) if key == "path"
    ));

    // 5. invalid-forbidden-meta
    let invalid_meta = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (meta (hint #true)) (path "bad.fab"))
  (type-table)
)
"#;
    let (_, meta_sections) = parse_format2_envelope(invalid_meta, "hir", 2, 0).unwrap();
    assert!(matches!(
        validate_format2_sections(
            &meta_sections,
            HIR_ROOT_SCHEMA,
            lookup_test_schema,
            UnknownKeyPolicy::Skip,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::ForbiddenMeta { .. })
    ));

    // 6. Unknown advisory key containing nested `(meta ...)` MUST still be rejected.
    let nested_meta_in_unknown = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module)
  (source (path "ok.fab") (z-advisory-hint (nested (meta (x 1)))))
  (type-table)
)
"#;
    let (_, nested_meta_sections) =
        parse_format2_envelope(nested_meta_in_unknown, "hir", 2, 0).unwrap();
    assert!(matches!(
        validate_format2_sections(
            &nested_meta_sections,
            HIR_ROOT_SCHEMA,
            lookup_test_schema,
            UnknownKeyPolicy::Skip,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::ForbiddenMeta { .. })
    ));
}

#[test]
fn bounded_validator_enforces_depth_and_node_limits_iteratively() {
    let deep = sexp::parse("(((1)))").unwrap();
    assert_eq!(
        validate_bounded_value(
            &deep,
            &RecordLimits {
                max_depth: 3,
                max_nodes: 100
            },
            "probe"
        ),
        Ok(())
    );
    assert_eq!(
        validate_bounded_value(
            &deep,
            &RecordLimits {
                max_depth: 2,
                max_nodes: 100
            },
            "probe"
        ),
        Err(RecordError::DepthLimitExceeded {
            path: "probe".to_owned(),
            max_depth: 2,
        })
    );
    assert_eq!(
        validate_bounded_value(
            &deep,
            &RecordLimits {
                max_depth: 10,
                max_nodes: 3
            },
            "probe"
        ),
        Err(RecordError::NodeLimitExceeded {
            path: "probe".to_owned(),
            max_nodes: 3,
        })
    );

    // Unknown advisory field exceeding depth limit inside a keyed tree fails closed.
    let tree = sexp::parse("(source (path \"a.fab\") (z-ext (a (b (c 1)))))").unwrap();
    assert!(matches!(
        validate_keyed_tree(
            &tree,
            lookup_test_schema,
            UnknownKeyPolicy::Skip,
            &RecordLimits {
                max_depth: 4,
                max_nodes: 100
            },
            "hir/source"
        ),
        Err(RecordError::DepthLimitExceeded { .. })
    ));
}

#[test]
fn valid_plain_nested_records_and_compact_variants_validate_end_to_end() {
    let valid_plain = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner (symbols ("main")))
  (module
    (items
      (
        (item
          (def (def user 0))
          (id 0)
          (kind (function (is-pure #true) (name "main")))
          (span (span 0 10))
        )
      )
    )
  )
  (source (content-hash "deadbeef") (path "plain.fab"))
  (type-table)
)
"#;
    let fn_schema = RecordSchema::new("function", &["name"], &["is-pure"]);
    let (hdr, sections) = parse_format2_envelope(valid_plain, "hir", 2, 0).unwrap();
    assert_eq!(hdr.requires, Vec::<String>::new());
    validate_format2_sections(
        &sections,
        HIR_ROOT_SCHEMA,
        |tag| match tag {
            "function" => Some(fn_schema),
            other => lookup_test_schema(other),
        },
        UnknownKeyPolicy::Reject,
        &RecordLimits::default(),
        "hir",
    )
    .expect("valid-plain nested records validate cleanly");

    // Nested invalid record inside compact `(kind ...)` wrapper is caught.
    let bad_nested = r#"
(
  hir
  (format 2 0)
  (requires ())
  (interner)
  (module
    (items
      (
        (item
          (def (def user 0))
          (id 0)
          (kind (function (is-pure #true)))
          (span (span 0 10))
        )
      )
    )
  )
  (source (path "bad.fab"))
  (type-table)
)
"#;
    let (_, bad_sections) = parse_format2_envelope(bad_nested, "hir", 2, 0).unwrap();
    assert!(matches!(
        validate_format2_sections(
            &bad_sections,
            HIR_ROOT_SCHEMA,
            |tag| match tag {
                "function" => Some(fn_schema),
                other => lookup_test_schema(other),
            },
            UnknownKeyPolicy::Skip,
            &RecordLimits::default(),
            "hir",
        ),
        Err(RecordError::MissingRequiredField { ref tag, ref key, .. })
            if tag == "function" && key == "name"
    ));
}
