use crate::Valor;
use crate::display::{
    bivalens, fractus, option, option_bivalens, option_fractus, option_vacuum, text_payload, valor,
};
use std::collections::BTreeMap;

#[test]
fn display_fractus_keeps_integral_decimal_marker() {
    assert_eq!(fractus(0.0_f64), "0.0");
    assert_eq!(fractus(1.0_f32), "1.0");
}

#[test]
fn display_fractus_preserves_width_native_stringification() {
    assert_eq!(fractus(3.25_f64), "3.25");
    assert_eq!(fractus(3.25_f32), "3.25");
}

#[test]
fn display_fractus_matches_tiny_linear_tensor_values() {
    let values = [
        (9.1_f32, "9.1"),
        (12.2_f32, "12.2"),
        (18.1_f32, "18.1"),
        (24.2_f32, "24.2"),
        (27.1_f32, "27.1"),
        (36.2_f32, "36.2"),
        (36.1_f32, "36.1"),
        (48.2_f32, "48.2"),
        (0.0_f32, "0.0"),
    ];

    for (value, expected) in values {
        assert_eq!(fractus(value), expected, "display of {value:?}");
    }
}

#[test]
fn display_fractus_f32_integral_keeps_shortest_digits_plus_point_zero() {
    // The MIR runner (the oracle) prints an integral `f32` as its shortest
    // round-trip digits plus `.0`, never the exact binary expansion.
    assert_eq!(
        fractus(f32::MAX),
        "340282350000000000000000000000000000000.0"
    );
    assert_eq!(fractus(1.0e20_f32), "100000000000000000000.0");
    assert_eq!(fractus(16_777_216.0_f32), "16777216.0");
    assert_eq!(fractus(-0.0_f32), "-0.0");
    assert_eq!(option_fractus(Some(f32::MAX)), fractus(f32::MAX));
}

#[test]
fn display_fractus_f64_integral_keeps_the_exact_expansion() {
    assert_eq!(fractus(1.0e21_f64), "1000000000000000000000.0");
    assert_eq!(
        fractus(18_446_744_073_709_551_616.0_f64),
        "18446744073709551616.0"
    );
    assert_eq!(fractus(-0.0_f64), "-0.0");
}

#[test]
fn display_bivalens_uses_faber_words() {
    assert_eq!(bivalens(true), "verum");
    assert_eq!(bivalens(false), "falsum");
}

#[test]
fn display_text_payload_returns_payload_without_debug_wrapper() {
    assert_eq!(text_payload("pg:query"), "pg:query");
}

#[test]
fn display_valor_nihil() {
    assert_eq!(valor(&Valor::Nihil), "nihil");
}

#[test]
fn display_valor_bivalens() {
    assert_eq!(valor(&Valor::Bivalens(true)), "verum");
}

#[test]
fn display_valor_numerus() {
    assert_eq!(valor(&Valor::Numerus(42)), "42");
}

#[test]
fn display_valor_fractus() {
    assert_eq!(valor(&Valor::Fractus(1.0)), "1.0");
}

#[test]
fn display_valor_textus() {
    assert_eq!(valor(&Valor::Textus("salve".into())), "salve");
    assert_eq!(valor(&Valor::Textus(String::new())), "", "empty textus");
}

#[test]
fn display_valor_formats_aggregate_payloads_without_carrier_tags() {
    let mut map = BTreeMap::new();
    map.insert("n".to_owned(), Valor::Numerus(7));

    assert_eq!(
        valor(&Valor::Lista(vec![
            Valor::Numerus(1),
            Valor::Textus("a".into())
        ])),
        "[1, a]"
    );
    assert_eq!(valor(&Valor::Tabula(map.into())), r#"{"n": 7}"#);
}

#[test]
fn display_valor_tabula_uses_the_recorded_field_order() {
    let mut fields = BTreeMap::new();
    fields.insert("x".to_owned(), Valor::Numerus(3));
    fields.insert("y".to_owned(), Valor::Numerus(4));
    let tabula = crate::Tabula::ordered(fields, vec!["y".to_owned(), "x".to_owned()]);
    assert_eq!(valor(&Valor::Tabula(tabula)), r#"{"y": 4, "x": 3}"#);
}

#[test]
fn display_valor_empty_lista() {
    assert_eq!(valor(&Valor::Lista(vec![])), "[]");
}

#[test]
fn display_valor_empty_tabula() {
    assert_eq!(valor(&Valor::Tabula(BTreeMap::new().into())), "{}");
}

#[test]
fn display_option_uses_payload_or_nihil() {
    let text = "Roma".to_owned();

    assert_eq!(option(Some(&text)), "Roma");
    assert_eq!(option::<String>(None), "nihil");
}

#[test]
fn display_option_bivalens_some_verum() {
    assert_eq!(option_bivalens(Some(true)), "verum");
}

#[test]
fn display_option_bivalens_none_nihil() {
    assert_eq!(option_bivalens(None), "nihil");
}

#[test]
fn display_option_fractus_some_preserves_spelling() {
    assert_eq!(option_fractus(Some(1.0_f64)), "1.0");
}

#[test]
fn display_option_fractus_none_nihil() {
    assert_eq!(option_fractus::<f64>(None), "nihil");
}

#[test]
fn display_option_vacuum_some_vacuum() {
    assert_eq!(option_vacuum(Some(())), "vacuum");
}

#[test]
fn display_option_vacuum_none_nihil() {
    assert_eq!(option_vacuum::<()>(None), "nihil");
}

const ENGLISH: crate::display::DisplayTokens = crate::display::DisplayTokens {
    true_: "true",
    false_: "false",
    none: "none",
    tuple: "tuple",
};

#[test]
fn display_with_tokens_prints_english_words() {
    use crate::display::{
        bivalens_with, option_bivalens_with, option_fractus_with, option_vacuum_with, option_with,
        valor_with,
    };
    assert_eq!(bivalens_with(true, &ENGLISH), "true");
    assert_eq!(bivalens_with(false, &ENGLISH), "false");
    assert_eq!(option_with::<String>(None, &ENGLISH), "none");
    assert_eq!(option_bivalens_with(Some(true), &ENGLISH), "true");
    assert_eq!(option_bivalens_with(None, &ENGLISH), "none");
    assert_eq!(option_fractus_with::<f64>(None, &ENGLISH), "none");
    assert_eq!(option_vacuum_with::<()>(None, &ENGLISH), "none");
    assert_eq!(valor_with(&Valor::Nihil, &ENGLISH), "none");
    let nested = Valor::Lista(vec![Valor::Bivalens(false), Valor::Nihil]);
    assert_eq!(valor_with(&nested, &ENGLISH), "[false, none]");
    assert_eq!(crate::dec::fmt_option_with(None, &ENGLISH), "none");
}

#[test]
fn display_plain_functions_stay_latin() {
    use crate::display::DisplayTokens;
    assert_eq!(DisplayTokens::LATIN.tuple, "iuncta");
    assert_eq!(bivalens(true), "verum");
    assert_eq!(
        valor(&Valor::Lista(vec![Valor::Bivalens(false), Valor::Nihil])),
        "[falsum, nihil]"
    );
    assert_eq!(crate::dec::fmt_option(None), "nihil");
}

#[test]
fn display_set_prints_list_shape_through_the_element_renderer() {
    use crate::display::set;
    use std::collections::HashSet;
    let one: HashSet<i64> = HashSet::from([3]);
    assert_eq!(set(&one, |item| format!("{item:?}")), "[3]");
    let word: HashSet<String> = HashSet::from(["x".to_owned()]);
    assert_eq!(set(&word, |item| format!("{item:?}")), "[\"x\"]");
    let flags: HashSet<bool> = HashSet::from([true]);
    assert_eq!(set(&flags, |item| bivalens(*item).to_owned()), "[verum]");
    let empty: HashSet<i64> = HashSet::new();
    assert_eq!(set(&empty, |item| format!("{item:?}")), "[]");
}
