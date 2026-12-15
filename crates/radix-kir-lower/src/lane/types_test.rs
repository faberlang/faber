//! The `d64` recognition the reduction and scan lowerings share.

use super::is_d64;
use super::types::{
    Carrier, VectorShape, carrier, cell, non_native_width, plain_int_range, policy_float,
    ranged_int_spec, rounds_f32, vector_cell, witness_ranged_int_policy,
};
use radix_kir::ScalarType;
use radix_kir::ir::StorePolicy;
use radix_mir::MirType;
use radix_types::{
    DefId, FloatPolicy, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeTable,
};

use super::ReduceValue;

#[test]
fn a_d64_type_is_d64_and_other_numeri_are_not() {
    let mut types = TypeTable::new();
    let d64 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let i64 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let f64 = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    assert!(is_d64(&types, d64));
    assert_eq!(ReduceValue::of(&types, d64), ReduceValue::D64);
    assert!(!is_d64(&types, i64));
    assert_eq!(ReduceValue::of(&types, i64), ReduceValue::Number);
    assert!(!is_d64(&types, f64));
    assert_eq!(ReduceValue::of(&types, f64), ReduceValue::Number);
}

#[test]
fn an_alias_to_d64_is_d64_through_its_resolution() {
    let mut types = TypeTable::new();
    let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let alias_id = types.intern(Type::Alias(DefId(9_001), d64_id));
    let alias = MirType::semantic(alias_id);
    assert!(matches!(types.get(alias_id), Type::Alias(_, _)));
    assert!(is_d64(&types, alias));
    assert_eq!(ReduceValue::of(&types, alias), ReduceValue::D64);
    // A tensor of `d64` cells is not itself a `d64` value.
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.tensor_with_shape(d64_id, shape));
    assert!(!is_d64(&types, tensor));
    assert_eq!(ReduceValue::of(&types, tensor), ReduceValue::Number);
}

/// The three helpers carry distinct classes, and the form is the whole text:
/// the class does not change what a refusal displays.
#[test]
fn refusal_classes_differ_while_the_display_text_is_equal() {
    let limit = super::impossible("a form");
    let gap = super::not_yet("a form");
    let inconsistency = super::internal("a form");
    let class = |error: &crate::LowerError| match error {
        crate::LowerError::Unsupported { class, .. } => *class,
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    };
    assert_eq!(class(&limit), crate::RefusalClass::Impossible);
    assert_eq!(class(&gap), crate::RefusalClass::NotYet);
    assert_eq!(class(&inconsistency), crate::RefusalClass::Internal);
    assert_ne!(class(&limit), class(&gap));
    assert_ne!(class(&limit), class(&inconsistency));
    assert_ne!(class(&gap), class(&inconsistency));
    assert_eq!(
        limit.to_string(),
        "lane kernel form not lowered to KIR: a form"
    );
    assert_eq!(limit.to_string(), gap.to_string());
    assert_eq!(limit.to_string(), inconsistency.to_string());
}

#[test]
fn non_native_widths_map_to_the_exact_carrier_and_next_native_cells() {
    let types = &mut TypeTable::new();
    let of = |types: &mut TypeTable, bits: u8, signed: bool| {
        MirType::semantic(types.sized_numeric(
            Primitive::Int,
            if signed {
                NumericWidth::SignedBits(u16::from(bits))
            } else {
                NumericWidth::UnsignedBits(u16::from(bits))
            },
        ))
    };
    // A slot is the exact integer it is: every admitted width (u63 tops at
    // 2^63 - 1) fits the signed carrier. The interning is sequential: the
    // table is only read between the constructions.
    for bits in [1_u8, 4, 6, 12, 24, 33, 48, 63] {
        // The signed family starts at i2 (there is no i1).
        let signed_bits = bits.max(2);
        let (unsigned, signed) = (of(types, bits, false), of(types, signed_bits, true));
        assert_eq!(carrier(&types, unsigned).unwrap(), Carrier::Int);
        assert_eq!(carrier(&types, signed).unwrap(), Carrier::Int);
    }
    // A standalone scalar occupies its next native KIR width (prior work ruling).
    for (bits, signed, scalar) in [
        (1_u8, false, ScalarType::U8),
        (6_u8, false, ScalarType::U8),
        (12_u8, false, ScalarType::U16),
        (24_u8, true, ScalarType::I32),
        (33_u8, false, ScalarType::U64),
        (48_u8, true, ScalarType::I64),
        (63_u8, true, ScalarType::I64),
    ] {
        let ty = of(types, bits, signed);
        let cell = cell(&types, ty).unwrap();
        assert_eq!(cell.scalar, scalar, "{bits} signed={signed}");
        assert_eq!(cell.policy, StorePolicy::Trapping);
        assert_eq!(
            cell.carrier,
            if scalar == ScalarType::U64 {
                Carrier::UInt
            } else {
                Carrier::Int
            }
        );
    }
    // A tensor of a non-native element is packed storage, never a wider cell
    // buffer: the width is recognized for the packed projection.
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(element, shape);
    assert_eq!(
        non_native_width(
            &types,
            match types.get(tensor) {
                Type::Tensor(element, _) => MirType::semantic(*element),
                _ => panic!("a tensor"),
            }
        ),
        Some((6, false))
    );
    assert_eq!(non_native_width_alias(types), Some((7, true)));
}

/// An alias to a non-native width still resolves through `non_native_width`.
fn non_native_width_alias(types: &mut TypeTable) -> Option<(u8, bool)> {
    let inner = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(7));
    let alias = types.intern(Type::Alias(DefId(9_007), inner));
    super::types::non_native_width(types, MirType::semantic(alias))
}

#[test]
fn ranged_and_witness_ranged_integers_map_to_carriers_and_cells() {
    let mut types = TypeTable::new();
    let sat_u32 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Saturating,
        width: NumericWidth::U32,
        lo: 0,
        hi: 7,
    }));
    let wrap_u64 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::U64,
        lo: 2,
        hi: 9,
    }));
    let trap_i32 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I32,
        lo: -2,
        hi: 3,
    }));
    let hi = types.intern_index(IndexExpr::Literal(8));
    let lo = types.intern_index(IndexExpr::Literal(0));
    let witness_i32 = MirType::semantic(types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I32,
        lo,
        hi,
    }));

    assert_eq!(carrier(&types, sat_u32).unwrap(), Carrier::Int);
    assert_eq!(carrier(&types, wrap_u64).unwrap(), Carrier::UInt);
    assert_eq!(carrier(&types, trap_i32).unwrap(), Carrier::Int);
    assert_eq!(carrier(&types, witness_i32).unwrap(), Carrier::Int);

    let sat_cell = cell(&types, sat_u32).unwrap();
    assert_eq!(sat_cell.scalar, ScalarType::U32);
    assert_eq!(sat_cell.policy, StorePolicy::Saturating);
    assert_eq!(sat_cell.range, Some((0, 7)));

    let wrap_cell = cell(&types, wrap_u64).unwrap();
    assert_eq!(wrap_cell.scalar, ScalarType::U64);
    assert_eq!(wrap_cell.policy, StorePolicy::Wrapping);
    assert_eq!(wrap_cell.range, Some((2, 9)));

    let trap_cell = cell(&types, trap_i32).unwrap();
    assert_eq!(trap_cell.scalar, ScalarType::I32);
    assert_eq!(trap_cell.policy, StorePolicy::Trapping);
    assert_eq!(trap_cell.range, Some((-2, 3)));

    let witness_cell = cell(&types, witness_i32).unwrap();
    assert_eq!(witness_cell.scalar, ScalarType::I32);
    assert_eq!(witness_cell.policy, StorePolicy::Trapping);
    assert_eq!(witness_cell.range, None);

    assert_eq!(plain_int_range(&types, trap_i32), Some((-2, 3)));
    assert_eq!(plain_int_range(&types, sat_u32), None);
    assert_eq!(
        ranged_int_spec(&types, sat_u32),
        Some((IntPolicy::Saturating, NumericWidth::U32, 0, 7))
    );
    assert_eq!(
        witness_ranged_int_policy(&types, witness_i32),
        Some((IntPolicy::Trapping, NumericWidth::I32))
    );
}

/// A policy float is the bare float of its width: a slot holds the carrier of
/// its width whatever its policy (a half format stays refused as a slot), a
/// cell stores through its width's scalar under the cell's own policy (only
/// `trapping` faults), and `f32` arithmetic sees a `trapping<f32>` as `f32`.
#[test]
fn a_policy_float_is_the_bare_float_of_its_width_with_the_cell_policy() {
    let types = &mut TypeTable::new();
    let of = |types: &mut TypeTable, policy, width| {
        MirType::semantic(types.intern(Type::PolicyFloat(policy, width)))
    };
    let (trap_f32, sat_f32, trap_f64) = (
        of(types, FloatPolicy::Trapping, NumericWidth::F32),
        of(types, FloatPolicy::Saturating, NumericWidth::F32),
        of(types, FloatPolicy::Trapping, NumericWidth::F64),
    );
    assert_eq!(carrier(types, trap_f32).unwrap(), Carrier::F32);
    assert_eq!(carrier(types, sat_f32).unwrap(), Carrier::F32);
    assert_eq!(carrier(types, trap_f64).unwrap(), Carrier::F64);
    // A half format is refused as a slot, by name.
    let trap_f16 = of(types, FloatPolicy::Trapping, NumericWidth::F16);
    assert!(carrier(types, trap_f16).is_err());

    // A cell is the storage scalar of its width under the cell's policy.
    let trapping = cell(types, trap_f32).unwrap();
    assert_eq!(trapping.scalar, ScalarType::F32);
    assert_eq!(trapping.policy, StorePolicy::Trapping);
    assert_eq!(trapping.carrier, Carrier::F32);
    assert_eq!(trapping.range, None);
    let saturating = cell(types, sat_f32).unwrap();
    assert_eq!(saturating.scalar, ScalarType::F32);
    assert_eq!(saturating.policy, StorePolicy::Plain);
    let wide = cell(types, trap_f64).unwrap();
    assert_eq!(wide.scalar, ScalarType::F64);
    assert_eq!(wide.policy, StorePolicy::Trapping);
    assert_eq!(wide.carrier, Carrier::F64);
    let half = cell(types, trap_f16).unwrap();
    assert_eq!(half.scalar, ScalarType::F16);
    assert_eq!(half.policy, StorePolicy::Trapping);
    // A half-format cell stores through a widened carrier, like a plain one.
    assert_eq!(half.carrier, Carrier::F32);
    let brain_ty = of(types, FloatPolicy::Saturating, NumericWidth::BF16);
    let brain = cell(types, brain_ty).unwrap();
    assert_eq!(brain.scalar, ScalarType::Bf16);
    assert_eq!(brain.policy, StorePolicy::Plain);

    // The helper answers for the type and through an alias, and none else.
    assert_eq!(
        policy_float(types, trap_f32),
        Some((FloatPolicy::Trapping, NumericWidth::F32))
    );
    let alias = types.intern(Type::Alias(DefId(9_100), trap_f32.semantic_id()));
    assert_eq!(
        policy_float(types, MirType::semantic(alias)),
        Some((FloatPolicy::Trapping, NumericWidth::F32))
    );
    assert_eq!(
        carrier(types, MirType::semantic(alias)).unwrap(),
        Carrier::F32
    );
    assert_eq!(
        policy_float(types, MirType::semantic(types.primitive(Primitive::Float))),
        None
    );

    // `f32` arithmetic sees a `trapping<f32>`; a `trapping<f64>` is not one.
    assert!(rounds_f32(types, trap_f32));
    assert!(rounds_f32(types, sat_f32));
    assert!(!rounds_f32(types, trap_f64));

    // A vector cell takes the lane type's cell: a trapping lane keeps its
    // trapping policy through the packed form (the store faults on a
    // non-finite lane, and a lane read carries the finite fact).
    let shape = VectorShape {
        element: trap_f32,
        width: 2,
    };
    let vector = vector_cell(types, shape).unwrap();
    assert_eq!(vector.scalar, ScalarType::F32);
    assert_eq!(vector.policy, StorePolicy::Trapping);
    assert_eq!(vector.carrier, Carrier::F32);
    // The width-3 stride rule still applies whatever the lane policy is:
    // four-byte lanes pass, eight-byte lanes refuse.
    let triple = VectorShape {
        element: trap_f32,
        width: 3,
    };
    assert!(vector_cell(types, triple).is_ok());
    let triple_wide = VectorShape {
        element: trap_f64,
        width: 3,
    };
    assert!(vector_cell(types, triple_wide).is_err());
}
