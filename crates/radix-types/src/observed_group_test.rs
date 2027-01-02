//! Focused internal unit tests for bounded observed-group key tables and fields (`#5052`).
//!
//! Covers every #4944 / #5052 invariant not yet reachable from Faber syntax:
//! - `(2012, 4), (2010, 3), (2012, 5)` -> only `2012 ↦ 9` and `2010 ↦ 3` (no `2011` cell)
//! - observed zero total vs absent key vs reserved-but-unpopulated slot
//! - four widely separated keys sized strictly by `input_bound`, never numeric key span
//! - filtered-empty / zero-observation domain
//! - permutations compared strictly by key identity, never slot order
//! - key-to-slot round trips, `SpaceDomainSpec` agreement, and guarded invalid reads
//! - explicit refusal of unsupported key types (nullable, union, float, bool, text, `inf`, `u128`)

use crate::observed_group::{
    ObservedGroupError, ObservedGroupField, ObservedGroupKeyError, ObservedGroupKeyTable,
    classify_observed_group_key_type, validate_input_bound,
};
use crate::space::{
    EXACT_COUNT_BUDGET, FieldAddress, MemberOrdinal, SpaceAxisValue, SpaceCardinality,
};
use crate::{DefId, IntPolicy, NumericWidth, Primitive, TypeTable};
use radix_lexer::Symbol;

#[test]
fn ruled_example_retains_only_observed_keys_and_round_trips_domain() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let rows = [(2012_i128, 4_i64), (2010, 3), (2012, 5)];
    let mut field = ObservedGroupField::<i64>::with_input_bound(rows.len(), i64_ty, &types)
        .expect("bounded field");

    for (key, value) in rows {
        let _ = field.observe_sum_i64(key, value).expect("observe row");
    }

    assert_eq!(field.len(), 2);
    assert_eq!(field.present_count(), 2);
    assert!(!field.is_empty());
    assert_eq!(field.slot_capacity(), 3);
    assert_eq!(field.get_by_key(2012), Some(&9));
    assert_eq!(field.get_by_key(2010), Some(&3));
    assert_eq!(field.get_by_key(2011), None);
    assert_eq!(
        field.get_checked_by_key(2011),
        Err(ObservedGroupError::AbsentKey { key: 2011 })
    );

    // Key-to-slot and address round trips.
    let slot_2012 = field.key_table().slot_for_key(2012).expect("2012 slot");
    let slot_2010 = field.key_table().slot_for_key(2010).expect("2010 slot");
    assert_ne!(slot_2012, slot_2010);
    assert_eq!(field.key_table().key_for_slot(slot_2012), Ok(2012));
    assert_eq!(field.key_table().key_for_slot(slot_2010), Ok(2010));
    assert_eq!(
        field.address_for_key(2012),
        Some(FieldAddress::CompactOrdinal(slot_2012))
    );
    assert_eq!(
        field.address_for_key(2010),
        Some(FieldAddress::CompactOrdinal(slot_2010))
    );
    assert_eq!(field.address_for_key(2011), None);

    // Materialized SpaceDomainSpec agrees 1-to-1 with compact slots and excludes 2011.
    let domain = field
        .to_observed_space_domain(&mut types, DefId(10), DefId(11), Symbol(12))
        .expect("space domain");
    let metrics = domain.metrics(&types).expect("metrics");
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(crate::space_count::SpaceCount::from(2_u128))
    );
    assert_eq!(domain.axes.len(), 1);
    let axis = &domain.axes[0];
    for key in [2012_i128, 2010] {
        let slot = field.key_table().slot_for_key(key).expect("slot");
        let pos = axis
            .encode_value(&SpaceAxisValue::Int(key), &types)
            .expect("encode");
        assert_eq!(u128::from(pos), slot.0);
        assert_eq!(
            axis.decode_index(pos, &types).expect("decode"),
            SpaceAxisValue::Int(key)
        );
    }
    assert!(
        axis.encode_value(&SpaceAxisValue::Int(2011), &types)
            .is_err()
    );
}

#[test]
fn observed_zero_is_distinct_from_absent_and_unpopulated_slots() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let mut field =
        ObservedGroupField::<i64>::with_input_bound(4, i64_ty, &types).expect("bounded field");

    // Key 2015 totals zero via cancelling contributions.
    let s2015 = field.observe_sum_i64(2015, 7).expect("first");
    assert_eq!(field.observe_sum_i64(2015, -7), Ok(s2015));

    // Key 2016 is reserved with placeholder payload 0, but validity bit remains false.
    let (s2016, is_new) = field.reserve_slot(2016, 0).expect("reserve");
    assert!(is_new);

    assert!(field.is_present_key(2015));
    assert_eq!(field.get_by_key(2015), Some(&0));
    assert_eq!(field.get_by_slot(s2015), Ok((2015, &0)));

    assert!(!field.is_present_key(2016));
    assert_eq!(field.get_by_key(2016), None);
    assert_eq!(
        field.get_checked_by_key(2016),
        Err(ObservedGroupError::SlotAbsent { slot: s2016 })
    );
    assert_eq!(
        field.get_by_slot(s2016),
        Err(ObservedGroupError::SlotAbsent { slot: s2016 })
    );
    assert_eq!(field.address_for_key(2016), None);

    // Key 2017 was never observed at all.
    assert!(!field.is_present_key(2017));
    assert_eq!(
        field.get_checked_by_key(2017),
        Err(ObservedGroupError::AbsentKey { key: 2017 })
    );

    // Populating the reserved slot later sets its validity bit independently.
    field.set_slot_value(s2016, 0).expect("set 0");
    assert!(field.is_present_key(2016));
    assert_eq!(field.get_by_key(2016), Some(&0));
    assert_eq!(field.present_count(), 2);

    let layout = field.to_masked_layout().expect("masked layout");
    assert_eq!(layout.shape, vec![2]);
    assert_eq!(layout.capacity, 2);
    assert_eq!(layout.mask_bits, vec![0b0000_0011]);
}

#[test]
fn four_widely_separated_keys_size_by_input_bound_not_span() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let keys = [
        i128::from(i64::MIN),
        -1_000_000_000_000,
        2012,
        i128::from(i64::MAX),
    ];
    let mut field =
        ObservedGroupField::<i64>::with_input_bound(keys.len(), i64_ty, &types).expect("field");

    for (i, &key) in keys.iter().enumerate() {
        let _ = field.observe_sum_i64(key, (i as i64) + 1).expect("observe");
    }

    assert_eq!(field.len(), 4);
    assert_eq!(field.present_count(), 4);
    assert_eq!(field.input_bound(), 4);
    assert_eq!(field.slot_capacity(), 4);
    assert_eq!(field.mask_bits().len(), 1);
    for (i, &key) in keys.iter().enumerate() {
        assert_eq!(field.get_by_key(key), Some(&((i as i64) + 1)));
    }

    // Adding a fifth distinct key must fail instead of reallocating.
    assert_eq!(
        field.observe_sum_i64(99, 1),
        Err(ObservedGroupError::CapacityExceeded { input_bound: 4 })
    );
}

#[test]
fn filtered_empty_source_yields_empty_domain_and_guards_reads() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let field = ObservedGroupField::<i64>::with_input_bound(0, i64_ty, &types).expect("empty");
    assert!(field.is_empty());
    assert_eq!(field.len(), 0);
    assert_eq!(field.present_count(), 0);
    assert_eq!(field.slot_capacity(), 0);
    assert_eq!(
        field.get_by_slot(MemberOrdinal(0)),
        Err(ObservedGroupError::SlotOutOfRange {
            slot: MemberOrdinal(0),
            len: 0,
        })
    );
    assert_eq!(
        field.get_checked_by_key(2010),
        Err(ObservedGroupError::AbsentKey { key: 2010 })
    );

    let domain = field
        .to_observed_space_domain(&mut types, DefId(20), DefId(21), Symbol(22))
        .expect("empty domain");
    let metrics = domain.metrics(&types).expect("metrics");
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(crate::space_count::SpaceCount::ZERO)
    );
    let layout = field.to_masked_layout().expect("empty mask");
    assert_eq!(layout.shape, vec![0]);
    assert_eq!(layout.capacity, 0);
    assert!(layout.mask_bits.is_empty());
}

#[test]
fn permutations_compare_equal_by_key_independent_of_slot_order() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let order_a = [(2012_i128, 4_i64), (2010, 3), (2012, 5)];
    let order_b = [(2010_i128, 3_i64), (2012, 5), (2012, 4)];
    let order_c = [(2012_i128, 4_i64), (2010, 3), (2012, 5), (2015, 0)];

    let build = |rows: &[(i128, i64)]| {
        let mut field =
            ObservedGroupField::<i64>::with_input_bound(rows.len(), i64_ty, &types).expect("field");
        for &(k, v) in rows {
            let _ = field.observe_sum_i64(k, v).expect("observe");
        }
        field
    };

    let a = build(&order_a);
    let b = build(&order_b);
    let c = build(&order_c);

    // Internal slot assignments differ between permutations, yet key-based comparison agrees.
    assert_ne!(
        a.key_table().slot_for_key(2012),
        b.key_table().slot_for_key(2012)
    );
    assert!(a.same_observed_entries(&b));
    assert!(b.same_observed_entries(&a));
    // Extra observed zero key is NOT equal to absent key.
    assert!(!a.same_observed_entries(&c));
    assert!(!c.same_observed_entries(&a));
}

#[test]
fn invalid_reads_width_bounds_and_overflow_are_guarded() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let mut field =
        ObservedGroupField::<i64>::with_input_bound(2, u8_ty, &types).expect("u8 field");

    assert_eq!(
        field.observe_sum_i64(-1, 1),
        Err(ObservedGroupError::KeyOutOfWidthRange {
            key: -1,
            width: NumericWidth::U8,
        })
    );
    assert_eq!(
        field.observe_sum_i64(256, 1),
        Err(ObservedGroupError::KeyOutOfWidthRange {
            key: 256,
            width: NumericWidth::U8,
        })
    );

    let slot0 = field.observe_sum_i64(7, i64::MAX).expect("max");
    assert_eq!(
        field.observe_sum_i64(7, 1),
        Err(ObservedGroupError::Overflow)
    );
    assert_eq!(field.get_by_slot(slot0), Ok((7, &i64::MAX)));
    assert_eq!(
        field.get_by_slot(MemberOrdinal(1)),
        Err(ObservedGroupError::SlotOutOfRange {
            slot: MemberOrdinal(1),
            len: 1,
        })
    );
    assert_eq!(
        field.get_by_slot(MemberOrdinal(u128::MAX)),
        Err(ObservedGroupError::SlotOutOfRange {
            slot: MemberOrdinal(u128::MAX),
            len: 1,
        })
    );
}

#[test]
fn unsupported_key_types_are_explicitly_refused() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let f64_ty = types.primitive(Primitive::Float);
    let bool_ty = types.primitive(Primitive::Bool);
    let text_ty = types.primitive(Primitive::String);
    let opt_i64 = types.option(i64_ty);
    let union_ty = types.union_absorb_never(vec![i64_ty, text_ty]);
    let u128_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128));
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let wrapping_u8 = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U8, 0, 255);

    assert_eq!(
        classify_observed_group_key_type(&types, i64_ty),
        Ok(NumericWidth::I64)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, signed_ty),
        Ok(NumericWidth::I64)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, unsigned_ty),
        Ok(NumericWidth::U64)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, i32_ty),
        Ok(NumericWidth::I32)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, u16_ty),
        Ok(NumericWidth::U16)
    );

    assert_eq!(
        classify_observed_group_key_type(&types, opt_i64),
        Err(ObservedGroupKeyError::NullableKey)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, union_ty),
        Err(ObservedGroupKeyError::UnionKey)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, inf_ty),
        Err(ObservedGroupKeyError::UnboundedInteger)
    );
    assert_eq!(
        classify_observed_group_key_type(&types, u128_ty),
        Err(ObservedGroupKeyError::WidthExceedsI128(
            NumericWidth::UnsignedBits(128)
        ))
    );
    for unsupported in [f64_ty, bool_ty, text_ty, wrapping_u8] {
        assert_eq!(
            classify_observed_group_key_type(&types, unsupported),
            Err(ObservedGroupKeyError::NotSupportedInteger)
        );
        assert!(matches!(
            ObservedGroupKeyTable::new(4, unsupported, &types),
            Err(ObservedGroupError::KeyType(
                ObservedGroupKeyError::NotSupportedInteger
            ))
        ));
    }
}

#[test]
fn field_from_prepopulated_key_table_aligns_slots_and_observes_without_panicking() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);

    // Pre-populate a key table with one interned key before constructing the field.
    let mut table = ObservedGroupKeyTable::new(4, i64_ty, &types).expect("bounded table");
    let (pre_slot, is_new) = table.intern_key(2012).expect("intern 2012");
    assert!(is_new);
    assert_eq!(pre_slot, MemberOrdinal(0));

    let mut field = ObservedGroupField::<i64>::new(table);
    assert_eq!(field.len(), 1);
    assert_eq!(field.present_count(), 0);
    assert!(field.is_empty());
    assert!(!field.is_present_slot(pre_slot));
    assert!(!field.is_present_key(2012));
    assert_eq!(field.get_by_key(2012), None);
    assert_eq!(
        field.get_checked_by_key(2012),
        Err(ObservedGroupError::SlotAbsent { slot: pre_slot })
    );
    assert_eq!(
        field.get_by_slot(pre_slot),
        Err(ObservedGroupError::SlotAbsent { slot: pre_slot })
    );

    // Observing the pre-interned key must align with slot 0 without panicking.
    assert_eq!(field.observe_sum_i64(2012, 4), Ok(pre_slot));
    assert_eq!(field.observe_sum_i64(2012, 5), Ok(pre_slot));
    assert_eq!(field.len(), 1);
    assert_eq!(field.present_count(), 1);
    assert_eq!(field.get_by_key(2012), Some(&9));
    assert_eq!(field.get_by_slot(pre_slot), Ok((2012, &9)));

    // Observing a second new key and reserving a third keeps slots aligned.
    let second_slot = field.observe_sum_i64(2010, 3).expect("observe second key");
    assert_eq!(second_slot, MemberOrdinal(1));
    let (reserved_slot, reserved_new) = field.reserve_slot(2015, 0).expect("reserve third key");
    assert!(reserved_new);
    assert_eq!(reserved_slot, MemberOrdinal(2));

    assert_eq!(field.len(), 3);
    assert_eq!(field.present_count(), 2);
    assert_eq!(field.get_by_key(2010), Some(&3));
    assert_eq!(field.get_by_slot(second_slot), Ok((2010, &3)));
    assert_eq!(
        field.get_by_slot(reserved_slot),
        Err(ObservedGroupError::SlotAbsent {
            slot: reserved_slot,
        })
    );

    let present: Vec<(i128, MemberOrdinal, i64)> =
        field.iter_present().map(|(k, s, &v)| (k, s, v)).collect();
    assert_eq!(
        present,
        vec![(2012, MemberOrdinal(0), 9), (2010, MemberOrdinal(1), 3)]
    );
}

#[test]
fn field_from_prepopulated_key_table_supports_set_slot_value() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let mut table = ObservedGroupKeyTable::new(2, i64_ty, &types).expect("table");
    let (slot0, _) = table.intern_key(7).expect("intern 7");

    let mut field = ObservedGroupField::<i64>::new(table);
    field.set_slot_value(slot0, 42).expect("set slot 0");
    assert_eq!(field.present_count(), 1);
    assert_eq!(field.get_by_key(7), Some(&42));
    assert_eq!(field.get_by_slot(slot0), Ok((7, &42)));
}

#[test]
fn oversized_input_bound_is_rejected_without_allocating() {
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let budget = usize::try_from(EXACT_COUNT_BUDGET).expect("budget fits usize");

    // Exact budget boundary is accepted.
    assert!(ObservedGroupKeyTable::new(budget, i64_ty, &types).is_ok());
    assert!(ObservedGroupField::<i64>::with_input_bound(budget, i64_ty, &types).is_ok());

    for invalid in [budget + 1, usize::MAX / 8, usize::MAX] {
        assert_eq!(
            ObservedGroupKeyTable::new(invalid, i64_ty, &types).unwrap_err(),
            ObservedGroupError::InvalidInputBound {
                input_bound: invalid,
            }
        );
        assert_eq!(
            ObservedGroupField::<i64>::with_input_bound(invalid, i64_ty, &types).unwrap_err(),
            ObservedGroupError::InvalidInputBound {
                input_bound: invalid,
            }
        );
    }

    // Even within the element count budget, byte allocation exceeding isize::MAX is refused.
    assert_eq!(
        validate_input_bound(16, (isize::MAX as usize / 16) + 1),
        Err(ObservedGroupError::InvalidInputBound { input_bound: 16 })
    );
}
