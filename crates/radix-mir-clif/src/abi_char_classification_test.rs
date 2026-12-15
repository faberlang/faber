use super::*;
use radix_types::CharClassification::*;

#[test]
fn char_classification_symbols_are_distinct_boolean_imports() {
    let cases = [
        (Digit, "__faber_clif_v1_char_is_digit"),
        (Letter, "__faber_clif_v1_char_is_letter"),
        (Space, "__faber_clif_v1_char_is_space"),
        (Upper, "__faber_clif_v1_char_is_upper"),
        (Lower, "__faber_clif_v1_char_is_lower"),
        (Control, "__faber_clif_v1_char_is_control"),
        (Ascii, "__faber_clif_v1_char_is_ascii"),
    ];
    for (predicate, name) in cases {
        let symbol = char_classification_symbol(predicate);
        assert_eq!(symbol.name, name);
        assert_eq!(symbol.params, &[AbiTy::Ptr]);
        assert_eq!(symbol.ret, Some(AbiTy::I8));
        assert!(RUNTIME_SYMBOLS.iter().any(|row| row.name == symbol.name));
    }
    // Digit-value extraction is a different operation with an integer result.
    assert_ne!(char_classification_symbol(Digit).name, CHAR_DIGIT.name);
    assert_eq!(CHAR_DIGIT.ret, Some(AbiTy::I64));
}
