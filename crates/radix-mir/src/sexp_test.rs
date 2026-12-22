use super::{EnvelopeError, SCHEMA_VERSION, parse_envelope};
use radix_sexp::sexp::Sexp;

#[test]
fn sexp_envelope_schema_gate() {
    assert_eq!(SCHEMA_VERSION, 2);
    assert_eq!(
        parse_envelope("(mir (schema 2) (program))"),
        Ok(vec![Sexp::List(vec![Sexp::Symbol("program".into())])])
    );
    assert_eq!(
        parse_envelope("(mir (schema 1))"),
        Err(EnvelopeError::UnsupportedSchema(1))
    );
    for input in [
        "mir",
        "(mir)",
        "(kir (schema 2))",
        "(mir (schema +1))",
        "(mir (schema 1 2))",
        "(mir (program) (schema 2))",
    ] {
        assert_eq!(
            parse_envelope(input),
            Err(EnvelopeError::InvalidEnvelope),
            "{input}"
        );
    }
    assert!(matches!(
        parse_envelope("(mir (schema 2)"),
        Err(EnvelopeError::Syntax(_))
    ));
    assert!(matches!(
        parse_envelope("(mir (schema 2)) trailing"),
        Err(EnvelopeError::Syntax(_))
    ));
}

#[test]
fn sexp_required_fields_fail_closed() {
    use super::{FieldError, required_fields};

    let fields = parse_envelope("(mir (schema 2) (context 2) (program 1))").unwrap();
    assert_eq!(
        required_fields(&fields, &["program", "context"]),
        Ok(vec![&[Sexp::Uint(1)][..], &[Sexp::Uint(2)][..]])
    );
    for (input, expected) in [
        (
            "(mir (schema 2) (program) (program))",
            FieldError::DuplicateField {
                name: "program".into(),
            },
        ),
        (
            "(mir (schema 2) (program) (extra))",
            FieldError::UnknownField {
                name: "extra".into(),
            },
        ),
        (
            "(mir (schema 2) (program))",
            FieldError::MissingField {
                name: "context".into(),
            },
        ),
        ("(mir (schema 2) ())", FieldError::InvalidField { index: 0 }),
        (
            "(mir (schema 2) (1))",
            FieldError::InvalidField { index: 0 },
        ),
        (
            "(mir (schema 2) program)",
            FieldError::InvalidField { index: 0 },
        ),
    ] {
        assert_eq!(
            required_fields(&parse_envelope(input).unwrap(), &["program", "context"]),
            Err(expected),
            "{input}"
        );
    }
}
