use super::{AVAILABLE, SCHEMA, validate};

#[test]
fn validation_respects_codec_availability() {
    let valid = format!("(air (schema {SCHEMA}) (types) (origins) (functions) (companions))");
    if AVAILABLE {
        assert!(validate(&valid).is_ok());
        assert!(validate("(air (schema 99))").is_err());
    } else {
        assert_eq!(
            validate(&valid).unwrap_err(),
            "AIR preparation is unavailable"
        );
    }
}
