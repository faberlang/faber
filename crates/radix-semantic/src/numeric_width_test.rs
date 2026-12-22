//! Tests for numeric width parsing, sugar-marker mapping, and width errors.
//!
//! These tests prove that width markers (f32, i64, etc.) map to the correct
//! `NumericWidth` variant and family (float/number), and that invalid
//! or mismatched widths produce `WidthError` diagnostics.

use super::numeric_width::{
    NumericWidth, WidthError, is_numeric_width_type_sugar, lista_sugar_width_marker,
    sparsa_sugar_width_marker, standalone_width_type, tensor_sugar_width_marker,
};
use crate::{Primitive, TypeTable};

#[test]
fn standalone_width_type_maps_markers_to_families() {
    assert_eq!(
        standalone_width_type("f32"),
        Some((Primitive::Float, NumericWidth::F32))
    );
    assert_eq!(
        standalone_width_type("i64"),
        Some((Primitive::Int, NumericWidth::I64))
    );
    assert!(standalone_width_type("textus").is_none());
}

#[test]
fn tensor_sugar_width_marker_strips_t_prefix() {
    assert_eq!(tensor_sugar_width_marker("tf32"), Some("f32"));
    assert_eq!(tensor_sugar_width_marker("tu8"), Some("u8"));
    assert!(tensor_sugar_width_marker("table").is_none());
    assert!(tensor_sugar_width_marker("tensor").is_none());
}

#[test]
fn sparse_sugar_width_marker_strips_s_prefix() {
    assert_eq!(sparsa_sugar_width_marker("sf32"), Some("f32"));
    assert_eq!(sparsa_sugar_width_marker("su32"), Some("u32"));
    assert_eq!(sparsa_sugar_width_marker("si64"), Some("i64"));
    assert!(sparsa_sugar_width_marker("sparsa").is_none());
    assert!(sparsa_sugar_width_marker("string").is_none());
}

#[test]
fn is_numeric_width_type_sugar_recognizes_bare_and_prefixed_markers() {
    assert!(is_numeric_width_type_sugar("f32"));
    assert!(is_numeric_width_type_sugar("tf32"));
    assert!(is_numeric_width_type_sugar("sf32"));
    assert!(is_numeric_width_type_sugar("lu32"));
    assert!(!is_numeric_width_type_sugar("textus"));
    assert!(!is_numeric_width_type_sugar("lista"));
}

#[test]
fn list_sugar_width_marker_strips_l_prefix() {
    assert_eq!(lista_sugar_width_marker("lf32"), Some("f32"));
    assert_eq!(lista_sugar_width_marker("lu32"), Some("u32"));
    assert_eq!(lista_sugar_width_marker("li64"), Some("i64"));
    assert!(lista_sugar_width_marker("lista").is_none());
    assert!(lista_sugar_width_marker("link").is_none());
}

#[test]
fn parses_signed_and_unsigned_integer_widths() {
    assert_eq!(
        NumericWidth::from_marker("i32", Primitive::Int).ok(),
        Some(NumericWidth::I32)
    );
    assert_eq!(
        NumericWidth::from_marker("u64", Primitive::Int).ok(),
        Some(NumericWidth::U64)
    );
}

#[test]
fn rejects_float_markers_on_integer() {
    assert_eq!(
        NumericWidth::from_marker("f32", Primitive::Int),
        Err(WidthError::FloatOnInt)
    );
}

#[test]
fn widening_lattice_allows_i32_to_i64() {
    assert!(NumericWidth::is_widening_assignable(
        NumericWidth::I32,
        NumericWidth::I64
    ));
    assert!(!NumericWidth::is_widening_assignable(
        NumericWidth::U8,
        NumericWidth::I8
    ));
}

#[test]
fn bare_integer_equals_i64_sized_form() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Int);
    let sized = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert!(types.equals(bare, sized));
}

#[test]
fn tensor_element_rejects_text() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    assert!(!super::is_tensor_element_type(&types, text));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    assert!(super::is_tensor_element_type(&types, float));
}

#[test]
fn tensor_element_conversion_allows_same_family_widen() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    assert!(super::tensor_element_conversio_allowed(&types, i32, i64));
    assert!(super::tensor_element_conversio_allowed(&types, f32, f64));
}

#[test]
fn tensor_element_conversion_allows_same_family_narrow() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    assert!(super::tensor_element_conversio_allowed(&types, i64, i32));
    assert!(super::tensor_element_conversio_allowed(&types, f64, f32));
}

#[test]
fn tensor_element_conversion_allows_cross_primitive_float_to_integer() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    assert!(super::tensor_element_conversio_allowed(&types, f64, i32));
}

#[test]
fn standalone_width_type_empty_string_is_none() {
    assert!(standalone_width_type("").is_none());
}

#[test]
fn is_numeric_width_type_sugar_rejects_empty_string() {
    assert!(!is_numeric_width_type_sugar(""));
}

#[test]
fn tensor_element_conversion_rejects_cross_family_sized_pair() {
    let mut types = TypeTable::new();
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    assert!(!super::tensor_element_conversio_allowed(&types, i64, u8));
    assert!(!super::tensor_element_conversio_allowed(&types, i32, f32));
}

#[test]
fn list_bits_sugar_is_interchangeable_with_long_types() {
    use crate::test_support::assert_accepts_la;
    for marker in ["b8", "b16", "b32", "b64"] {
        assert_accepts_la(&format!(
            "genus Box {{ sit l{marker} data }}\n\
             functio short(lista<{marker}> x) → l{marker} {{ redde x }}\n\
             functio long(l{marker} x) → lista<{marker}> {{ redde x }}\n\
             functio nested(lista<l{marker}> x) → lista<lista<{marker}>> {{ redde x }}\n\
             functio probe(l{marker} x) {{\n\
                 sit lista<{marker}> a ← short(x)\n\
                 sit l{marker} b ← long(a)\n\
                 sit Box box ← Box {{ data = b }}\n\
             }}\n"
        ));
    }
}

#[test]
fn list_bits_sugar_does_not_reserve_value_identifiers() {
    use crate::test_support::assert_accepts_la;
    for name in ["lb8", "lb16", "lb32", "lb64"] {
        assert_accepts_la(&format!(
            "functio {name}(signatus x) → signatus {{ redde x }}\n\
             functio probe(signatus {name}) → signatus {{ redde {name} }}\n\
             functio indexed(lista<signatus> {name}) → signatus {{ redde {name}[0] }}\n\
             functio local() → signatus {{\n\
                 sit lista<signatus> {name} ← [7]\n\
                 redde indexed({name})\n\
             }}\n\
             incipit {{\n\
                 sit signatus value ← {name}(probe(local()))\n\
                 nota value\n\
             }}\n"
        ));
    }
}

#[test]
fn non_list_bits_prefixes_are_unknown_types() {
    use crate::SemanticErrorKind;
    use crate::test_support::analyze_source_la;
    for prefix in ['t', 's', 'v', 'm'] {
        for marker in ["b8", "b16", "b32", "b64"] {
            let result = analyze_source_la(&format!("functio f({prefix}{marker} x) → vacuum {{}}"));
            assert!(
                result.diagnostics.iter().any(|error| {
                    error.kind == SemanticErrorKind::TypeUndefined
                        && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownType)
                }),
                "{prefix}{marker}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn bits_markers_resolve_as_bare_markers_and_stay_apart_from_numbers() {
    use crate::test_support::{analyze_source_la, assert_accepts_la};
    for marker in ["b8", "b16", "b32", "b64"] {
        assert!(
            is_numeric_width_type_sugar(marker),
            "{marker} is bare marker sugar"
        );
        assert_accepts_la(&format!(
            "functio f({marker} x) → {marker} {{\n    redde x\n}}\n"
        ));
    }
    // Bits are not numbers and widths do not mix: no implicit edge either way.
    for (param, ret) in [("b8", "u8"), ("u8", "b8"), ("b8", "b16"), ("b64", "i64")] {
        let result = analyze_source_la(&format!(
            "functio f({param} x) → {ret} {{\n    redde x\n}}\n"
        ));
        assert!(
            !result.is_ok(),
            "{param} must not convert to {ret} implicitly"
        );
    }
    // Non-list prefix sugar families do not extend to bits.
    assert!(!is_numeric_width_type_sugar("tb8"));
    assert!(standalone_width_type("b8").is_none());
}

#[test]
fn retired_integer_widths_are_unknown_but_parameterized_widths_resolve() {
    use crate::test_support::{analyze_source_la, assert_accepts_la};
    for marker in ["i7", "u4", "i13", "ti7", "tu4", "li7", "vu4"] {
        let result = analyze_source_la(&format!("functio f({marker} x) → vacuum {{}}"));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|error| error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::UnknownType)),
            "{marker}: {:?}",
            result.diagnostics
        );
    }
    assert_accepts_la(
        "functio f(signatus[7] x, insignatus[4] y, ti8[2] z) → signatus[7] { redde x }",
    );
}

#[test]
fn parameterized_integer_policy_and_ranges_preserve_non_byte_widths() {
    use crate::test_support::{analyze_source_la, assert_accepts_la};
    assert_accepts_la(
        "functio f(modulus<insignatus[6]> a, saturatus<signatus[7]> b, exactus<insignatus[4]> c, exactus<insignatus[6], 10‥50> d, modulus<signatus[7], -10‥10> e, saturatus<insignatus[4], 0‥12> f) → vacuum {} ",
    );
    assert_accepts_la(
        "fixum magnitudo W = 6\nfunctio g(modulus<insignatus[W]> x, exactus<insignatus[W], 0‥10> y) → vacuum {}",
    );
    let invalid = analyze_source_la("functio f(exactus<insignatus[4], 0‥20> x) → vacuum {}");
    assert!(
        invalid.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::RangedPolicyRangeOutsideWidth)),
        "{:?}",
        invalid.diagnostics
    );
    for (source, expected) in [
        (
            "functio f(modulus<insignatus[0]> x) → vacuum {}",
            radix_diagnostics::DiagnosticId::ParamIntInvalidWidth,
        ),
        (
            "functio f(saturatus<signatus[1]> x) → vacuum {}",
            radix_diagnostics::DiagnosticId::ParamIntInvalidWidth,
        ),
        (
            "functio f(exactus<insignatus[_]> x) → vacuum {}",
            radix_diagnostics::DiagnosticId::ParamIntExtentNotStatic,
        ),
    ] {
        let invalid_width = analyze_source_la(source);
        assert!(
            invalid_width
                .diagnostics
                .iter()
                .any(|error| error.diagnostic_id == Some(expected)),
            "{source}: {:?}",
            invalid_width.diagnostics
        );
    }
}
