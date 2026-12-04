use super::{EnvelopeError, SCHEMA_VERSION, parse_envelope};
use handroll::sexp::Sexp;

#[test]
fn sexp_envelope_schema_gate() {
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(
        parse_envelope("(mir (schema 1) (program))"),
        Ok(vec![Sexp::List(vec![Sexp::Symbol("program".into())])])
    );
    assert_eq!(
        parse_envelope("(mir (schema 2))"),
        Err(EnvelopeError::UnsupportedSchema(2))
    );
    for input in [
        "mir",
        "(mir)",
        "(kir (schema 1))",
        "(mir (schema +1))",
        "(mir (schema 1 2))",
        "(mir (program) (schema 1))",
    ] {
        assert_eq!(
            parse_envelope(input),
            Err(EnvelopeError::InvalidEnvelope),
            "{input}"
        );
    }
    assert!(matches!(
        parse_envelope("(mir (schema 1)"),
        Err(EnvelopeError::Syntax(_))
    ));
    assert!(matches!(
        parse_envelope("(mir (schema 1)) trailing"),
        Err(EnvelopeError::Syntax(_))
    ));
}
