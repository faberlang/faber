//! #2561 Phase 2 wave 1: MIR layout facts for non-native fixed-width integers
//! (`u1`–`u63`, `i2`–`i63` excluding `{8, 16, 32}`).
//!
//! A standalone scalar maps to its next native register; the store-policy
//! wrappers share that carrier; `tensor<uK|iK>` resolves a bit-packed
//! `MirDeviceViewElement::PackedInt` element while `vector`/`matrix`/`sparsa`
//! of the same widths fail closed (no SIMD or sparse carrier).

use crate::{
    MirDeviceViewElement, MirLayoutKind, MirLayoutTable, MirScalarLayout, MirType,
    non_native_int_carrier,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

/// The width matrix across every straddle/carrier regime (issue #2664):
/// `(width, signed, expected carrier)`.
const WIDTH_MATRIX: [(NumericWidth, bool, MirScalarLayout); 12] = [
    (NumericWidth::UnsignedBits(1), false, MirScalarLayout::U8),
    (NumericWidth::SignedBits(2), true, MirScalarLayout::I8),
    (NumericWidth::UnsignedBits(4), false, MirScalarLayout::U8),
    (NumericWidth::UnsignedBits(6), false, MirScalarLayout::U8),
    (NumericWidth::SignedBits(7), true, MirScalarLayout::I8),
    (NumericWidth::UnsignedBits(12), false, MirScalarLayout::U16),
    (NumericWidth::SignedBits(24), true, MirScalarLayout::I32),
    (NumericWidth::UnsignedBits(33), false, MirScalarLayout::U64),
    (NumericWidth::UnsignedBits(34), false, MirScalarLayout::U64),
    (NumericWidth::SignedBits(48), true, MirScalarLayout::I64),
    (NumericWidth::UnsignedBits(63), false, MirScalarLayout::U64),
    (NumericWidth::SignedBits(63), true, MirScalarLayout::I64),
];

fn scalar_layout(width: NumericWidth) -> MirLayoutKind {
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Int, width);
    let table = MirLayoutTable::from_types(&types);
    table
        .layout_for_type(MirType::semantic(ty))
        .unwrap_or_else(|err| panic!("scalar layout for {}: {err:?}", width.faber_marker()))
        .kind
}

#[test]
fn standalone_scalars_map_to_their_next_native_register() {
    for (width, signed, carrier) in WIDTH_MATRIX {
        assert_eq!(
            scalar_layout(width),
            MirLayoutKind::Scalar(carrier),
            "numerus<{}>",
            width.faber_marker()
        );
        assert_eq!(
            non_native_int_carrier(
                u8::try_from(width.int_bit_width().unwrap()).unwrap(),
                signed
            ),
            carrier,
            "carrier helper agrees for {}",
            width.faber_marker()
        );
    }
}

#[test]
fn store_policy_wrappers_share_the_native_carrier_layout() {
    let mut types = TypeTable::new();
    let wrapping_u6 = types.intern(Type::ModularWord(NumericWidth::UnsignedBits(6)));
    let saturating_i7 = types.intern(Type::SaturatingWord(NumericWidth::SignedBits(7)));
    let trapping_u12 = types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::UnsignedBits(12),
        lo: 0,
        hi: 4095,
    });
    let zero = types.intern_index(IndexExpr::Literal(0));
    let ten = types.intern_index(IndexExpr::Literal(10));
    let witness_i48 = types.intern(Type::WitnessRangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::SignedBits(48),
        lo: zero,
        hi: ten,
    });
    let table = MirLayoutTable::from_types(&types);
    let expected = [
        (wrapping_u6, MirScalarLayout::U8),
        (saturating_i7, MirScalarLayout::I8),
        (trapping_u12, MirScalarLayout::U16),
        (witness_i48, MirScalarLayout::I64),
    ];
    for (ty, carrier) in expected {
        assert_eq!(
            table
                .layout_for_type(MirType::semantic(ty))
                .expect("policy wrapper layout fact")
                .kind,
            MirLayoutKind::Scalar(carrier)
        );
    }
}

fn packed_tensor(types: &mut TypeTable, width: NumericWidth, dims: &[u64]) -> radix_types::TypeId {
    let element = types.sized_numeric(Primitive::Int, width);
    let ids: Vec<radix_types::IndexId> = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(ids));
    types.tensor_with_shape(element, shape)
}

#[test]
fn packed_tensors_resolve_packed_int_elements() {
    for (width, signed, _) in WIDTH_MATRIX {
        let mut types = TypeTable::new();
        let tensor = packed_tensor(&mut types, width, &[2, 8, 5]);
        let table = MirLayoutTable::from_types(&types);
        let layout = table
            .layout_for_type(MirType::semantic(tensor))
            .unwrap_or_else(|err| panic!("tensor<{}> layout: {err:?}", width.faber_marker()));
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            panic!(
                "tensor<{}> is not a device view: {layout:?}",
                width.faber_marker()
            )
        };
        assert_eq!(
            view.element,
            MirDeviceViewElement::PackedInt {
                bits: u8::try_from(width.int_bit_width().unwrap()).unwrap(),
                signed,
            },
            "tensor<{}>",
            width.faber_marker()
        );
        assert_eq!(view.rank, 3);
        // A packed element is not one scalar cell per element.
        assert_eq!(view.element.scalar(), None);
    }
}

#[test]
fn packed_tensor_resolves_through_an_element_alias() {
    let mut types = TypeTable::new();
    let u6 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let alias = types.intern(Type::Alias(radix_types::DefId(30), u6));
    let dims: Vec<radix_types::IndexId> = [2_u64, 8]
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    let tensor = types.tensor_with_shape(alias, shape);
    let table = MirLayoutTable::from_types(&types);
    let layout = table
        .layout_for_type(MirType::semantic(tensor))
        .expect("tensor<alias u6> layout fact");
    let MirLayoutKind::DeviceView(view) = layout.kind else {
        panic!("expected a device view, got {layout:?}")
    };
    assert_eq!(
        view.element,
        MirDeviceViewElement::PackedInt {
            bits: 6,
            signed: false
        }
    );
}

#[test]
fn simd_and_sparse_families_fail_closed_with_the_width_named() {
    let width = NumericWidth::UnsignedBits(6);
    let mut types = TypeTable::new();
    let u6 = types.sized_numeric(Primitive::Int, width);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let two = types.intern_index(IndexExpr::Literal(2));
    let matrix_shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let figura = extent;
    let refused = [
        types.intern(Type::Vector(u6, extent)),
        types.intern(Type::Matrix(u6, matrix_shape)),
        types.intern(Type::Sparse(u6, figura)),
    ];
    let table = MirLayoutTable::from_types(&types);
    for ty in refused {
        let error = table
            .layout_for_type(MirType::semantic(ty))
            .expect_err("a non-native integer has no SIMD or sparse carrier");
        assert_eq!(error.issue, "mir_layout_missing_type_fact", "{error:?}");
        assert!(
            error
                .args
                .contains(&("reason", "non_native_int_family_unsupported".to_owned())),
            "named reason: {error:?}"
        );
        assert!(error.args.contains(&("width", "u6".to_owned())));
    }
}

#[test]
fn fractus_and_malformed_non_native_widths_stay_loud() {
    let mut types = TypeTable::new();
    let float_u6 = types.sized_numeric(Primitive::Float, NumericWidth::UnsignedBits(6));
    // `i1`/`u64`-shaped `UnsignedBits` never come from the frontend; the
    // resolver still refuses them loudly rather than guessing a carrier.
    let malformed_i1 = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(1),
    ));
    let malformed_u64 = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(64),
    ));
    let table = MirLayoutTable::from_types(&types);
    for ty in [float_u6, malformed_i1, malformed_u64] {
        let error = table
            .layout_for_type(MirType::semantic(ty))
            .expect_err("unsupported width must fail loudly");
        assert_eq!(error.issue, "mir_layout_missing_type_fact", "{error:?}");
        assert!(
            error
                .args
                .contains(&("reason", "no_named_layout_arm".to_owned())),
            "named reason: {error:?}"
        );
    }
}

#[test]
fn packed_tensor_with_unresolvable_shape_stays_runtime_carried() {
    let mut types = TypeTable::new();
    let u6 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let shape = types.intern_index(IndexExpr::Unspecified);
    let tensor = types.tensor_with_shape(u6, shape);
    let table = MirLayoutTable::from_types(&types);
    let layout = table
        .layout_for_type(MirType::semantic(tensor))
        .expect("tensor runtime layout fact");
    // Same law as a scalar-element tensor: an unresolvable rank leaves the
    // value runtime-carried with no physical fact.
    assert!(matches!(
        layout.kind,
        MirLayoutKind::Aggregate(aggregate)
            if aggregate.family == crate::MirAggregateFamily::TensorRuntime
    ));
}

// The variant order of `MirDeviceViewElement` is wire state (MIR/FMIR serde
// images): `PackedInt` is appended, so every earlier variant keeps its serde
// identity and the new variant round-trips.
#[test]
fn packed_int_is_an_append_only_serde_variant() {
    use serde::Deserialize;

    let earlier = [
        serde_json::to_string(&MirDeviceViewElement::Scalar(MirScalarLayout::F32)).unwrap(),
        serde_json::to_string(&MirDeviceViewElement::Record(radix_types::TypeId(7))).unwrap(),
    ];
    assert_eq!(
        earlier,
        [
            r#"{"Scalar":"F32"}"#.to_owned(),
            r#"{"Record":7}"#.to_owned()
        ],
        "earlier variants serialize unchanged"
    );

    let packed = MirDeviceViewElement::PackedInt {
        bits: 33,
        signed: true,
    };
    let json = serde_json::to_string(&packed).unwrap();
    assert_eq!(json, r#"{"PackedInt":{"bits":33,"signed":true}}"#);
    assert_eq!(
        MirDeviceViewElement::deserialize(&mut serde_json::Deserializer::from_str(&json)).unwrap(),
        packed
    );
}

#[test]
fn packed_element_width_peels_aliases_but_not_policy_wrappers() {
    let mut types = TypeTable::new();
    let i24 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    let alias = types.intern(Type::Alias(radix_types::DefId(300), i24));
    let alias2 = types.intern(Type::Alias(radix_types::DefId(301), alias));
    let bits = types.intern(Type::Bits(radix_types::BitsWidth::Width(13)));
    let wrapper = types.intern(Type::ModularWord(NumericWidth::SignedBits(24)));
    let native = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    assert_eq!(
        crate::non_native_int_element_width(&types, alias2),
        Some((24, true))
    );
    assert_eq!(
        crate::non_native_int_element_width(&types, bits),
        Some((13, false))
    );
    assert_eq!(crate::non_native_int_element_width(&types, wrapper), None);
    assert_eq!(crate::non_native_int_element_width(&types, native), None);
}
