//! Unit pins for the non-native integer width carriers on the Rust target:
//! the next-native register carrier per width band, the packed tensor
//! element queries, and the words-list pair predicates.

use crate::types::{numeric_carrier_rust_type, packed_tensor_element_width};
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn non_native_widths_ride_their_next_native_carrier() {
    // u1..u63 and i2..i63 bands: 8, 16, 32 and 64 bits.
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(1)),
        "u8"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(8)),
        "u8"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(9)),
        "u16"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(16)),
        "u16"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(17)),
        "u32"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(32)),
        "u32"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(33)),
        "u64"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::UnsignedBits(63)),
        "u64"
    );
    assert_eq!(numeric_carrier_rust_type(NumericWidth::SignedBits(2)), "i8");
    assert_eq!(numeric_carrier_rust_type(NumericWidth::SignedBits(8)), "i8");
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::SignedBits(9)),
        "i16"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::SignedBits(17)),
        "i32"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::SignedBits(33)),
        "i64"
    );
    assert_eq!(
        numeric_carrier_rust_type(NumericWidth::SignedBits(63)),
        "i64"
    );
    // Native widths and floats spell their own Rust type.
    assert_eq!(numeric_carrier_rust_type(NumericWidth::I8), "i8");
    assert_eq!(numeric_carrier_rust_type(NumericWidth::U64), "u64");
    assert_eq!(numeric_carrier_rust_type(NumericWidth::F32), "f32");
    // The Faber marker keeps the width's own spelling.
    assert_eq!(NumericWidth::UnsignedBits(6).faber_marker(), "unsigned[6]");
    assert_eq!(NumericWidth::SignedBits(24).faber_marker(), "signed[24]");
}

#[test]
fn packed_tensor_element_widths_cover_every_admitted_width() {
    let mut types = TypeTable::new();
    let unsigned = [1u8, 6, 12, 24, 34, 48, 63];
    for bits in unsigned {
        let elem = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(u16::from(bits)));
        let (packed_bits, carrier) = packed_tensor_element_width(elem, &types).expect("packed");
        assert_eq!(packed_bits, bits);
        let expected = match bits {
            1..=8 => "u8",
            9..=16 => "u16",
            17..=32 => "u32",
            _ => "u64",
        };
        assert_eq!(carrier, expected);
    }
    let signed = [2u8, 4, 12, 24, 34, 48, 63];
    for bits in signed {
        let elem = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(u16::from(bits)));
        let (packed_bits, carrier) = packed_tensor_element_width(elem, &types).expect("packed");
        assert_eq!(packed_bits, bits);
        let expected = match bits {
            2..=8 => "i8",
            9..=16 => "i16",
            17..=32 => "i32",
            _ => "i64",
        };
        assert_eq!(carrier, expected);
    }
    // Native widths, floats and non-numeric elements are not packed.
    for width in [
        NumericWidth::U8,
        NumericWidth::I32,
        NumericWidth::U64,
        NumericWidth::F32,
        NumericWidth::F64,
    ] {
        let elem = types.sized_numeric(Primitive::Int, width);
        assert!(packed_tensor_element_width(elem, &types).is_none());
    }
}

#[test]
fn tensor_carrier_spells_the_packed_type_for_non_native_elements() {
    let interner = radix_lexer::Interner::new();
    let program = radix_hir::HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut types = TypeTable::new();
    let codegen = crate::module::RustCodegen::new(&program, &interner);
    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(8));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let packed_elem = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let packed_tensor = types.tensor_with_shape(packed_elem, shape);
    assert!(
        crate::types::type_to_rust(&codegen, packed_tensor, &types)
            .starts_with("faber::TensorPacked")
    );
    assert_eq!(
        crate::types::packed_planata(packed_elem, &types),
        ".planata::<u8>()"
    );
    let signed_packed_elem = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(12));
    assert_eq!(
        crate::types::packed_planata(signed_packed_elem, &types),
        ".planata::<i16>()"
    );
    let dense_elem = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let dense_tensor = types.tensor_with_shape(dense_elem, shape);
    assert_eq!(
        crate::types::packed_planata(dense_elem, &types),
        ".planata()"
    );
    assert_eq!(
        crate::types::type_to_rust(&codegen, dense_tensor, &types),
        "faber::Tensor<u8> /* tensor<u8, [2, 8]> */"
    );
    // A non-native scalar binding spells its native register carrier.
    assert_eq!(
        crate::types::type_to_rust(&codegen, packed_elem, &types),
        "u8"
    );
}
