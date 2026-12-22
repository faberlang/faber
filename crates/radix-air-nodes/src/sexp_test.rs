use super::{
    DOCUMENT_SECTIONS, DocumentError, EnvelopeError, FieldError, SCHEMA_VERSION, assemble_document,
    parse_document_sections, parse_envelope, required_fields,
};
use radix_sexp::sexp::Sexp;

#[test]
fn sexp_envelope_schema_gate() {
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(
        parse_envelope("(air (schema 1) (types))"),
        Ok(vec![Sexp::List(vec![Sexp::Symbol("types".into())])])
    );
    assert_eq!(
        parse_envelope("(air (schema 2))"),
        Err(EnvelopeError::UnsupportedSchema(2))
    );
    assert_eq!(
        parse_envelope("(air (schema 0) (types))"),
        Err(EnvelopeError::UnsupportedSchema(0))
    );
    for input in [
        "air",
        "(air)",
        "(mir (schema 1))",
        "(air (schema +1))",
        "(air (schema 1 2))",
        "(air (types) (schema 1))",
    ] {
        assert_eq!(
            parse_envelope(input),
            Err(EnvelopeError::InvalidEnvelope),
            "{input}"
        );
    }
    assert!(matches!(
        parse_envelope("(air (schema 1)"),
        Err(EnvelopeError::Syntax(_))
    ));
    assert!(matches!(
        parse_envelope("(air (schema 1)) trailing"),
        Err(EnvelopeError::Syntax(_))
    ));
}

#[test]
fn sexp_required_fields_fail_closed() {
    let fields =
        parse_envelope("(air (schema 1) (functions) (companions) (origins) (types))").unwrap();
    assert_eq!(
        required_fields(&fields, &DOCUMENT_SECTIONS),
        Ok(vec![&[][..], &[][..], &[][..], &[][..],])
    );

    for (input, expected) in [
        (
            "(air (schema 1) (types) (origins) (functions) (companions) (types))",
            FieldError::DuplicateField {
                name: "types".into(),
            },
        ),
        (
            "(air (schema 1) (types) (origins) (functions) (companions) (extra))",
            FieldError::UnknownField {
                name: "extra".into(),
            },
        ),
        (
            "(air (schema 1) (types) (origins) (functions))",
            FieldError::MissingField {
                name: "companions".into(),
            },
        ),
        (
            "(air (schema 1) (types) (origins) (companions))",
            FieldError::MissingField {
                name: "functions".into(),
            },
        ),
        ("(air (schema 1) ())", FieldError::InvalidField { index: 0 }),
        (
            "(air (schema 1) (1))",
            FieldError::InvalidField { index: 0 },
        ),
        (
            "(air (schema 1) types)",
            FieldError::InvalidField { index: 0 },
        ),
    ] {
        assert_eq!(
            required_fields(&parse_envelope(input).unwrap(), &DOCUMENT_SECTIONS),
            Err(expected),
            "{input}"
        );
    }
}

#[test]
fn sexp_document_sections_accept_any_order_return_canonical() {
    let reordered = "\
(air (schema 1)
  (companions (c0))
  (functions (f0))
  (types (t0))
  (origins (o0)))";
    let sections = parse_document_sections(reordered).unwrap();
    assert_eq!(
        sections,
        vec![
            vec![Sexp::List(vec![Sexp::Symbol("t0".into())])],
            vec![Sexp::List(vec![Sexp::Symbol("o0".into())])],
            vec![Sexp::List(vec![Sexp::Symbol("f0".into())])],
            vec![Sexp::List(vec![Sexp::Symbol("c0".into())])],
        ]
    );
}

#[test]
fn sexp_assemble_document_fixed_section_order() {
    let types = [Sexp::List(vec![Sexp::Symbol("t0".into())])];
    let origins = [Sexp::List(vec![Sexp::Symbol("o0".into())])];
    let functions = [Sexp::List(vec![Sexp::Symbol("f0".into())])];
    let companions = [Sexp::List(vec![Sexp::Symbol("c0".into())])];

    let document = assemble_document([&types, &origins, &functions, &companions]);
    let Sexp::List(fields) = &document else {
        panic!("assembled document must be a list");
    };
    assert_eq!(fields[0], Sexp::Symbol("air".into()));
    assert_eq!(
        fields[1],
        Sexp::List(vec![
            Sexp::Symbol("schema".into()),
            Sexp::Uint(SCHEMA_VERSION),
        ])
    );
    for (index, name) in DOCUMENT_SECTIONS.iter().enumerate() {
        let Sexp::List(section) = &fields[index + 2] else {
            panic!("section {name} must be a list");
        };
        assert_eq!(section[0], Sexp::Symbol((*name).into()));
    }

    let pretty = document.to_string_pretty();
    let types_at = pretty.find("(types").expect("types section");
    let origins_at = pretty.find("(origins").expect("origins section");
    let functions_at = pretty.find("(functions").expect("functions section");
    let companions_at = pretty.find("(companions").expect("companions section");
    assert!(types_at < origins_at);
    assert!(origins_at < functions_at);
    assert!(functions_at < companions_at);
}

#[test]
fn sexp_assemble_then_parse_round_trips_section_bodies() {
    let types = [Sexp::Symbol("alpha".into())];
    let origins = [Sexp::Symbol("beta".into())];
    let functions = [Sexp::Uint(7)];
    let companions: [Sexp; 0] = [];
    let text = assemble_document([&types, &origins, &functions, &companions]).to_string_pretty();

    let parsed = parse_document_sections(&text).unwrap();
    assert_eq!(parsed[0], types);
    assert_eq!(parsed[1], origins);
    assert_eq!(parsed[2], functions);
    assert_eq!(parsed[3], companions);

    // Reordered input still yields canonical assemble order when re-emitted.
    let reshuffled = "\
(air (schema 1)
  (functions 7)
  (companions)
  (origins beta)
  (types alpha))";
    let from_shuffled = parse_document_sections(reshuffled).unwrap();
    let rebuilt = assemble_document([
        from_shuffled[0].as_slice(),
        from_shuffled[1].as_slice(),
        from_shuffled[2].as_slice(),
        from_shuffled[3].as_slice(),
    ]);
    assert_eq!(rebuilt.to_string_pretty(), text);
}

#[test]
fn sexp_parse_document_sections_maps_envelope_and_field_errors() {
    assert_eq!(
        parse_document_sections("(air (schema 9) (types) (origins) (functions) (companions))"),
        Err(DocumentError::Envelope(EnvelopeError::UnsupportedSchema(9)))
    );
    assert_eq!(
        parse_document_sections("(air (schema 1) (types) (origins) (functions))"),
        Err(DocumentError::Field(FieldError::MissingField {
            name: "companions".into(),
        }))
    );
}
