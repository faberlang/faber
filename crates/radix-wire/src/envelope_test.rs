use radix_sexp::sexp::{self, Sexp};

use super::{
    EnvelopeError, FieldError, Format2Header, encode_format2_envelope, encode_legacy_envelope,
    extract_fields, parse_format2_envelope, parse_legacy_envelope, required_fields,
};
use crate::features::{FeatureListError, check_requires};

#[test]
fn legacy_schema_envelope_round_trip_and_errors() {
    let doc = encode_legacy_envelope(
        "air",
        1,
        [
            Sexp::List(vec![Sexp::Symbol("types".to_owned())]),
            Sexp::List(vec![Sexp::Symbol("origins".to_owned())]),
        ],
    );
    let text = doc.to_string_pretty();
    let fields = parse_legacy_envelope(&text, "air", 1).expect("valid legacy air envelope");
    assert_eq!(fields.len(), 2);

    assert_eq!(
        parse_legacy_envelope("(air (schema 2) (types))", "air", 1),
        Err(EnvelopeError::UnsupportedSchema {
            found: 2,
            expected: 1,
        })
    );
    for malformed in [
        "atom",
        "()",
        "(mir (schema 1))",
        "(air)",
        "(air (format 1))",
        "(air (schema 1 2))",
        "(air (schema \"1\"))",
    ] {
        assert!(
            matches!(
                parse_legacy_envelope(malformed, "air", 1),
                Err(EnvelopeError::InvalidEnvelope { .. })
            ),
            "expected InvalidEnvelope for `{malformed}`"
        );
    }
    assert!(matches!(
        parse_legacy_envelope("(air (schema 1)", "air", 1),
        Err(EnvelopeError::Syntax(_))
    ));
}

#[test]
fn required_and_optional_fields_match_out_of_order_and_reject_bad_shapes() {
    let fields =
        parse_legacy_envelope("(mir (schema 2) (context 2) (program 1))", "mir", 2).unwrap();
    let matched = required_fields(&fields, &["program", "context"]).expect("matched fields");
    assert_eq!(matched, vec![&[Sexp::Uint(1)][..], &[Sexp::Uint(2)][..]]);

    let extracted = extract_fields(&fields, &["program"], &["context", "extra"]).unwrap();
    assert_eq!(extracted.required, vec![&[Sexp::Uint(1)][..]]);
    assert_eq!(extracted.optional, vec![Some(&[Sexp::Uint(2)][..]), None]);

    let malformed_atom = vec![Sexp::Symbol("bare".to_owned())];
    assert_eq!(
        required_fields(&malformed_atom, &["program"]),
        Err(FieldError::InvalidField { index: 0 })
    );

    let unnamed_list = vec![Sexp::List(vec![Sexp::Uint(1)])];
    assert_eq!(
        required_fields(&unnamed_list, &["program"]),
        Err(FieldError::InvalidField { index: 0 })
    );

    let unknown =
        parse_legacy_envelope("(mir (schema 2) (program 1) (bogus 3))", "mir", 2).unwrap();
    assert_eq!(
        required_fields(&unknown, &["program"]),
        Err(FieldError::UnknownField {
            name: "bogus".to_owned()
        })
    );

    let duplicate =
        parse_legacy_envelope("(mir (schema 2) (program 1) (program 2))", "mir", 2).unwrap();
    assert_eq!(
        required_fields(&duplicate, &["program"]),
        Err(FieldError::DuplicateField {
            name: "program".to_owned()
        })
    );

    let missing = parse_legacy_envelope("(mir (schema 2) (program 1))", "mir", 2).unwrap();
    assert_eq!(
        required_fields(&missing, &["program", "context"]),
        Err(FieldError::MissingField {
            name: "context".to_owned()
        })
    );
}

#[test]
fn format2_envelope_round_trip_and_conformance_vectors() {
    let encoded = encode_format2_envelope(
        "hir",
        2,
        0,
        &["rational-v1"],
        [sexp::parse("(interner)").unwrap()],
    )
    .expect("encode format2 envelope");
    let (header, sections) =
        parse_format2_envelope(&encoded.to_string_pretty(), "hir", 2, 0).unwrap();
    assert_eq!(
        header,
        Format2Header {
            tier: "hir".to_owned(),
            format: 2,
            revision: 0,
            requires: vec!["rational-v1".to_owned()],
        }
    );
    assert_eq!(sections.len(), 1);

    // Conformance vector: valid-minimal-bare
    let minimal = r#"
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
    let (hdr, body) = parse_format2_envelope(minimal, "hir", 2, 0).expect("valid-minimal-bare");
    assert_eq!(hdr.requires, Vec::<String>::new());
    assert_eq!(body.len(), 4);

    // Conformance vector: invalid-missing-format
    let missing_format = r"
(
  hir
  (requires ())
  (interner)
  (module)
  (source)
  (type-table)
)
";
    assert_eq!(
        parse_format2_envelope(missing_format, "hir", 2, 0),
        Err(EnvelopeError::MissingFormatHeader)
    );

    // Conformance vector: invalid-unsupported-format (3 0)
    let unsupported_format = r"
(
  hir
  (format 3 0)
  (requires ())
  (interner)
  (module)
  (source)
  (type-table)
)
";
    assert_eq!(
        parse_format2_envelope(unsupported_format, "hir", 2, 0),
        Err(EnvelopeError::UnsupportedFormat {
            found_format: 3,
            found_revision: 0,
            expected_format: 2,
            expected_revision: 0,
        })
    );

    // Conformance vector: invalid-unsupported-revision (2 1)
    let unsupported_revision = r"
(
  hir
  (format 2 1)
  (requires ())
  (interner)
  (module)
  (source)
  (type-table)
)
";
    assert_eq!(
        parse_format2_envelope(unsupported_revision, "hir", 2, 0),
        Err(EnvelopeError::UnsupportedFormat {
            found_format: 2,
            found_revision: 1,
            expected_format: 2,
            expected_revision: 0,
        })
    );

    // Conformance vector: invalid-unsorted-requires
    let unsorted_requires = r#"
(
  hir
  (format 2 0)
  (requires (targeted-break-v1 rational-v1))
  (interner)
  (module)
  (source (path "unsorted_req.fab"))
  (type-table)
)
"#;
    assert_eq!(
        parse_format2_envelope(unsorted_requires, "hir", 2, 0),
        Err(EnvelopeError::RequiresList(FeatureListError::UnsortedTag {
            previous: "targeted-break-v1".to_owned(),
            tag: "rational-v1".to_owned(),
        }))
    );

    // Conformance vector: invalid-unsupported-requires
    let unsupported_requires = r#"
(
  hir
  (format 2 0)
  (requires (future-feature-v1))
  (interner)
  (module)
  (source (path "needs_future.fab"))
  (type-table)
)
"#;
    let (req_hdr, _) = parse_format2_envelope(unsupported_requires, "hir", 2, 0).unwrap();
    assert_eq!(
        check_requires(&req_hdr.requires, &["rational-v1"]),
        Err(vec!["future-feature-v1".to_owned()])
    );

    // Encoder rejects invalid/unsorted requires as well
    assert_eq!(
        encode_format2_envelope("hir", 2, 0, &["z-v1", "a-v1"], []),
        Err(EnvelopeError::RequiresList(FeatureListError::UnsortedTag {
            previous: "z-v1".to_owned(),
            tag: "a-v1".to_owned(),
        }))
    );
}
