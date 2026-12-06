use super::*;

#[test]
fn convert_dyn_map_value_widens_and_narrows_with_nearest_even_rounding() {
    let exact_tie = 9_007_199_254_740_993_i64;
    let widened = convert_dyn_map_value(TAG_FLOAT, TAG_INT, exact_tie).unwrap();
    assert_eq!(widened.0, TAG_FLOAT);
    assert_eq!(
        f64::from_bits(widened.1.cast_unsigned()),
        9_007_199_254_740_992.0
    );

    let narrowed = convert_dyn_map_value(TAG_FLOAT32, TAG_INT, 16_777_217).unwrap();
    assert_eq!(narrowed.0, TAG_FLOAT32);
    assert_eq!(f64::from_bits(narrowed.1.cast_unsigned()), 16_777_216.0);
}

#[test]
fn open_data_boxing_erases_narrow_float_and_small_unsigned_tags() {
    let arena = crate::test_arena_ptr();
    for (tag, bits, expected_tag) in [
        (TAG_FLOAT32, 1.5_f64.to_bits().cast_signed(), TAG_FLOAT),
        (TAG_FLOAT, (-2.5_f64).to_bits().cast_signed(), TAG_FLOAT),
        (TAG_U64, 7, TAG_INT),
        (TAG_U64, u64::MAX.cast_signed(), TAG_U64),
    ] {
        let boxed = unsafe { __faber_clif_v1_dyn_box(arena, tag, bits) };
        let present = unsafe { &*boxed };
        assert_eq!((present.tag, present.bits), (expected_tag, bits));
    }
}

/// Boxing a text-keyed map into open data retags its narrow float value cells to the
/// open-data float tag, so reading a boxed `map<string, f16>`/`f32` back as floats works.
/// Keys keep their own tags and the payload bits are already an f64 carrier.
#[test]
fn open_data_map_boxing_erases_narrow_float_value_tags() {
    let arena = crate::test_arena_ptr();
    let key = crate::text::text_new(arena, b"key") as i64;
    let bits = 1.5_f64.to_bits().cast_signed();
    let map = map_new_from_entries(arena, false, false, &[(TAG_TEXT, key, TAG_FLOAT32, bits)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, map as i64) };
    let present = unsafe { &*boxed };
    assert_eq!((present.tag, present.bits), (TAG_MAP, present.bits));
    let snapshot = unsafe { &*(present.bits as *const Map) };
    assert_eq!(
        snapshot.entries.as_slice(),
        &[(TAG_TEXT, key, TAG_FLOAT, bits)]
    );
}

#[test]
fn bare_int_unsigned_json_record_fields_preserve_high_values_and_reject_negatives() {
    let arena = crate::test_arena_ptr();
    let name = text_new(arena, b"Row");
    let schema = text_new(arena, b"u0000000500000005countcount");
    let count_key = text_new(arena, b"count") as i64;
    let map_key = text_new(arena, b"item") as i64;

    for (tag, bits, expected) in [
        (TAG_U64, u64::MAX.cast_signed(), u64::MAX.cast_signed()),
        (
            TAG_U64,
            (1_u64 << 63).cast_signed(),
            (1_u64 << 63).cast_signed(),
        ),
        (TAG_INT, 0, 0),
        (TAG_INT, 42, 42),
    ] {
        let source = crate::map::__faber_clif_v1_map_new(arena, 0);
        unsafe {
            crate::map::__faber_clif_v1_map_set(arena, source, TAG_TEXT, count_key, tag, bits)
        };
        let rows = list_new_from(arena, &[(TAG_MAP, source as i64)]);
        let boxed_rows = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, rows as i64) };
        let decoded_list =
            unsafe { __faber_clif_v1_dyn_json_record_list(arena, boxed_rows, name, schema) };
        assert!(
            !decoded_list.is_null(),
            "u64 json record list should decode"
        );
        let (rec_tag, rec_bits) = unsafe { list_ref(decoded_list) }.items[0];
        assert_eq!(rec_tag, TAG_STRUCT);
        let record = unsafe { &*(rec_bits as *const Record) };
        assert_eq!(record.fields[0].tag, TAG_U64);
        assert_eq!(record.fields[0].bits, expected);

        let index = crate::map::__faber_clif_v1_map_new(arena, 0);
        unsafe {
            crate::map::__faber_clif_v1_map_set(
                arena,
                index,
                TAG_TEXT,
                map_key,
                TAG_MAP,
                source as i64,
            )
        };
        let boxed_map = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, index as i64) };
        let decoded_map =
            unsafe { __faber_clif_v1_dyn_json_record_map(arena, boxed_map, name, schema) };
        assert!(!decoded_map.is_null(), "u64 json record map should decode");
        let (_, _, entry_tag, entry_bits) = unsafe { &*decoded_map }.entries[0];
        assert_eq!(entry_tag, TAG_STRUCT);
        let map_record = unsafe { &*(entry_bits as *const Record) };
        assert_eq!(map_record.fields[0].tag, TAG_U64);
        assert_eq!(map_record.fields[0].bits, expected);
    }

    // Boxing a `TAG_U64` value directly into open data preserves its tag and high bits.
    let boxed_u64 = unsafe { __faber_clif_v1_dyn_box(arena, TAG_U64, u64::MAX.cast_signed()) };
    let present = unsafe { boxed_u64.as_ref() }.expect("boxed u64 is present");
    assert_eq!(present.tag, TAG_U64);
    assert_eq!(present.bits, u64::MAX.cast_signed());

    // Negative signed integers and non-integer tags must fail `'u'` schema decoding.
    for (bad_tag, bad_bits) in [(TAG_INT, -1), (TAG_TEXT, text_new(arena, b"nope") as i64)] {
        let source = crate::map::__faber_clif_v1_map_new(arena, 0);
        unsafe {
            crate::map::__faber_clif_v1_map_set(
                arena, source, TAG_TEXT, count_key, bad_tag, bad_bits,
            )
        };
        let rows = list_new_from(arena, &[(TAG_MAP, source as i64)]);
        let boxed_rows = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, rows as i64) };
        assert!(
            unsafe { __faber_clif_v1_dyn_json_record_list(arena, boxed_rows, name, schema) }
                .is_null(),
            "invalid unsigned json field ({bad_tag}, {bad_bits}) must be rejected"
        );
    }
}

#[test]
fn dynamic_module_has_no_clippy_suppressions() {
    assert!(!include_str!("dynamic.rs").contains("clippy::"));
}

#[test]
fn wide_integer_boxing_is_exact_and_bits_remain_bits() {
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_i128, __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = crate::test_arena_ptr();
    let mut slot = [0_u64; 3];
    let ptr = slot.as_mut_ptr().cast::<u8>();
    unsafe {
        __faber_clif_v1_wide_limbs_from_i128(arena, ptr, 0, 1, 128, 0, 0);
        let source = list_new_from(arena, &[(TAG_WIDE_INT, ptr as i64)]);
        let boxed = __faber_clif_v1_dyn_box(arena, TAG_LIST, source as i64);
        __faber_clif_v1_wide_limbs_from_u64(arena, ptr, 7, 128, 0, 0);
        let elements = __faber_clif_v1_dyn_list(arena, boxed);
        let (tag, cell) = list_ref(elements).items[0];
        assert_eq!(tag, TAG_OPT);
        let item = &*(cell as *const Present);
        assert_eq!(item.tag, TAG_INF);
        assert_eq!(inf::text(item.bits as *const u8), "18446744073709551616");
        let small = &*__faber_clif_v1_dyn_box(arena, TAG_WIDE_INT, ptr as i64);
        assert_eq!((small.tag, small.bits), (TAG_INT, 7));
        __faber_clif_v1_wide_limbs_from_u64(arena, ptr, 7, 128, 0, 1);
        let bits = &*__faber_clif_v1_dyn_box(arena, TAG_WIDE_BITS, ptr as i64);
        assert_eq!(bits.tag, TAG_WIDE_BITS);
    }
}
