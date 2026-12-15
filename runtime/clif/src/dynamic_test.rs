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

#[test]
fn matrix_boxing_snapshots_map_keys() {
    let arena = crate::test_arena_ptr();
    let key = crate::values::__faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe {
        (*key).cells.as_mut_slice()[0] = 7;
    }
    let probe = crate::values::__faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe {
        (*probe).cells.as_mut_slice()[0] = 7;
    }
    let keys = [
        (TAG_MATRIX, key as i64, probe as i64),
        (
            TAG_LIST,
            list_new_from(arena, &[(TAG_MATRIX, key as i64)]) as i64,
            list_new_from(arena, &[(TAG_MATRIX, probe as i64)]) as i64,
        ),
        (
            TAG_OPT,
            crate::values::__faber_clif_v1_opt_some(arena, TAG_MATRIX, key as i64) as i64,
            crate::values::__faber_clif_v1_opt_some(arena, TAG_MATRIX, probe as i64) as i64,
        ),
    ];
    let snapshots: Vec<_> = keys
        .iter()
        .map(|&(tag, key, _)| {
            let source = map_new_from_entries(arena, false, false, &[(tag, key, TAG_INT, 1)]);
            let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, source as i64) };
            unsafe { &*((*boxed).bits as *const Map) }
        })
        .collect();
    unsafe {
        (*key).cells.as_mut_slice()[0] = 8;
    }
    for (snapshot, &(tag, key, probe)) in snapshots.into_iter().zip(&keys) {
        assert_eq!(map_find(snapshot, tag, probe), Some(0));
        assert_eq!(map_find(snapshot, tag, key), None);
    }
}

#[test]
fn matrix_boxing_snapshots_flat_cells_and_nested_map_values() {
    use crate::values::{__faber_clif_v1_matrix_new, TAG_MATRIX};

    let arena = crate::test_arena_ptr();
    let matrix = __faber_clif_v1_matrix_new(arena, 2, 2, TAG_FLOAT32);
    unsafe {
        (*matrix).cells.as_mut_slice().copy_from_slice(&[
            1.0_f64.to_bits().cast_signed(),
            2.0_f64.to_bits().cast_signed(),
            3.0_f64.to_bits().cast_signed(),
            4.0_f64.to_bits().cast_signed(),
        ]);
    }
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MATRIX, matrix as i64) };
    let present = unsafe { &*boxed };
    assert_eq!(present.tag, TAG_LIST);
    let cells = unsafe { list_ref(present.bits as *const List) }
        .items
        .as_slice();
    assert_eq!(cells.len(), 4);
    for (index, &(tag, bits)) in cells.iter().enumerate() {
        assert_eq!(tag, TAG_OPT);
        let cell = unsafe { &*(bits as *const Present) };
        assert_eq!(cell.tag, TAG_FLOAT);
        assert_eq!(
            f64::from_bits(cell.bits.cast_unsigned()),
            (index + 1) as f64
        );
    }
    unsafe { (*matrix).cells.as_mut_slice()[0] = 0 };
    assert_eq!(
        unsafe { &*(cells[0].1 as *const Present) }.bits,
        1.0_f64.to_bits().cast_signed()
    );

    let key = text_new(arena, b"matrix") as i64;
    let map = map_new_from_entries(
        arena,
        false,
        false,
        &[(TAG_TEXT, key, TAG_MATRIX, matrix as i64)],
    );
    let boxed_map = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, map as i64) };
    let snapshot = unsafe { &*((*boxed_map).bits as *const Map) };
    let entry = snapshot.entries.as_slice()[0];
    assert_eq!(entry.2, TAG_LIST);
    assert_eq!(unsafe { list_ref(entry.3 as *const List) }.items.len(), 4);

    for (rows, columns) in [(0, 2), (2, 0)] {
        let empty = __faber_clif_v1_matrix_new(arena, rows, columns, TAG_INT);
        let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MATRIX, empty as i64) };
        let present = unsafe { &*boxed };
        assert_eq!(present.tag, TAG_LIST);
        assert!(
            unsafe { list_ref(present.bits as *const List) }
                .items
                .is_empty()
        );
    }
}

#[test]
fn matrix_boxing_snapshots_borrowed_wide_and_nested_lists() {
    use crate::values::{__faber_clif_v1_matrix_new, TAG_MATRIX};
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_i128, __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = crate::test_arena_ptr();
    let mut wide = [0_u64; 3];
    let ptr = wide.as_mut_ptr().cast::<u8>();
    unsafe { __faber_clif_v1_wide_limbs_from_i128(arena, ptr, 0, 1, 128, 0, 0) };
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_WIDE_INT);
    unsafe { (*matrix).cells.as_mut_slice()[0] = ptr as i64 };
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MATRIX, matrix as i64) };
    unsafe { __faber_clif_v1_wide_limbs_from_u64(arena, ptr, 7, 128, 0, 0) };
    let list = unsafe { list_ref((*boxed).bits as *const List) };
    let cell = unsafe { &*(list.items[0].1 as *const Present) };
    assert_eq!(cell.tag, TAG_INF);
    assert_eq!(
        unsafe { inf::text(cell.bits as *const u8) },
        "18446744073709551616"
    );

    let child = list_new_from(arena, &[(TAG_INT, 42)]);
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_LIST);
    unsafe { (*matrix).cells.as_mut_slice()[0] = child as i64 };
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MATRIX, matrix as i64) };
    unsafe { crate::list::__faber_clif_v1_list_set(arena, child, 0, TAG_INT, 99) };
    let list = unsafe { list_ref((*boxed).bits as *const List) };
    let nested = unsafe { &*(list.items[0].1 as *const Present) };
    assert_eq!(nested.tag, TAG_LIST);
    let nested = unsafe { list_ref(nested.bits as *const List) };
    let child_cell = unsafe { &*(nested.items[0].1 as *const Present) };
    assert_eq!((child_cell.tag, child_cell.bits), (TAG_INT, 42));
}

#[test]
fn matrix_boxing_normalizes_optional_payloads_in_lists_and_maps() {
    use crate::values::{__faber_clif_v1_matrix_new, TAG_MATRIX};

    let arena = crate::test_arena_ptr();
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe { (*matrix).cells.as_mut_slice()[0] = 42 };
    let optional = crate::__faber_clif_v1_opt_some(arena, TAG_MATRIX, matrix as i64);
    let list = list_new_from(arena, &[(TAG_OPT, optional as i64), (TAG_OPT, 0)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, list as i64) };
    let cells = unsafe { list_ref((*boxed).bits as *const List) }
        .items
        .as_slice();
    let matrix_box = unsafe { &*(cells[0].1 as *const Present) };
    assert_eq!((cells[0].0, matrix_box.tag), (TAG_OPT, TAG_LIST));
    assert_eq!(cells[1], (TAG_OPT, 0));
    let flat = unsafe { list_ref(matrix_box.bits as *const List) };
    let value = unsafe { &*(flat.items[0].1 as *const Present) };
    assert_eq!((value.tag, value.bits), (TAG_INT, 42));
    let key = text_new(arena, b"matrix") as i64;
    let map = map_new_from_entries(
        arena,
        false,
        false,
        &[(TAG_TEXT, key, TAG_OPT, optional as i64)],
    );
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, map as i64) };
    let snapshot = unsafe { &*((*boxed).bits as *const Map) };
    let (_, _, tag, bits) = snapshot.entries[0];
    assert_eq!(tag, TAG_OPT);
    assert_eq!(unsafe { (*(bits as *const Present)).tag }, TAG_LIST);
}

#[test]
fn matrix_json_finiteness_walks_raw_nested_cells() {
    use crate::values::{__faber_clif_v1_matrix_new, TAG_MATRIX};

    let arena = crate::test_arena_ptr();
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 2, TAG_FLOAT);
    let nested = list_new_from(arena, &[(TAG_MATRIX, matrix as i64)]);
    let key = text_new(arena, b"matrix") as i64;
    let map = map_new_from_entries(
        arena,
        false,
        false,
        &[(TAG_TEXT, key, TAG_LIST, nested as i64)],
    );
    let boxed = crate::__faber_clif_v1_opt_some(arena, TAG_MAP, map as i64);
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 1);
    unsafe { (*matrix).cells.as_mut_slice()[1] = f64::NAN.to_bits().cast_signed() };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 0);
    unsafe { (*matrix).cells.as_mut_slice()[1] = f64::INFINITY.to_bits().cast_signed() };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 0);
}

#[test]
fn matrix_boxing_snapshots_optional_collection_payloads() {
    use crate::values::{__faber_clif_v1_matrix_new, TAG_MATRIX};

    let arena = crate::test_arena_ptr();
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe { (*matrix).cells.as_mut_slice()[0] = 42 };
    let inner = list_new_from(arena, &[(TAG_MATRIX, matrix as i64), (TAG_OPT, 0)]);
    let key = text_new(arena, b"key") as i64;
    let map = map_new_from_entries(
        arena,
        false,
        false,
        &[(TAG_TEXT, key, TAG_LIST, inner as i64)],
    );
    let opt_list = crate::__faber_clif_v1_opt_some(arena, TAG_LIST, inner as i64);
    let opt_map = crate::__faber_clif_v1_opt_some(arena, TAG_MAP, map as i64);
    let nested_opt = crate::__faber_clif_v1_opt_some(arena, TAG_OPT, opt_list as i64);
    let nested_none = crate::__faber_clif_v1_opt_some(arena, TAG_OPT, 0);
    let root = list_new_from(
        arena,
        &[
            (TAG_OPT, opt_list as i64),
            (TAG_OPT, opt_map as i64),
            (TAG_OPT, 0),
            (TAG_OPT, nested_opt as i64),
            (TAG_OPT, nested_none as i64),
        ],
    );
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, root as i64) };
    unsafe { (*matrix).cells.as_mut_slice()[0] = 99 };
    let root = unsafe { list_ref((*boxed).bits as *const List) };
    assert_eq!(root.items[2], (TAG_OPT, 0));
    let list_box = unsafe { &*(root.items[0].1 as *const Present) };
    assert_eq!(list_box.tag, TAG_LIST);
    let map_box = unsafe { &*(root.items[1].1 as *const Present) };
    assert_eq!(map_box.tag, TAG_MAP);
    let snapshot_map = unsafe { &*(map_box.bits as *const Map) };
    let (_, _, tag, bits) = snapshot_map.entries[0];
    assert_eq!(tag, TAG_LIST);
    let nested_box = unsafe { &*(root.items[3].1 as *const Present) };
    assert_eq!(nested_box.tag, TAG_OPT);
    let nested_list = unsafe { &*(nested_box.bits as *const Present) };
    assert_eq!(nested_list.tag, TAG_LIST);
    let none_box = unsafe { &*(root.items[4].1 as *const Present) };
    assert_eq!((none_box.tag, none_box.bits), (TAG_OPT, 0));
    for list in [list_box.bits, bits, nested_list.bits] {
        let list = unsafe { list_ref(list as *const List) };
        assert_eq!(list.items[1], (TAG_OPT, 0));
        let flat_box = unsafe { &*(list.items[0].1 as *const Present) };
        assert_eq!(flat_box.tag, TAG_LIST);
        let flat = unsafe { list_ref(flat_box.bits as *const List) };
        let value = unsafe { &*(flat.items[0].1 as *const Present) };
        assert_eq!((value.tag, value.bits), (TAG_INT, 42));
    }
}

/// The `valor ↦ json` document check admits any RFC 8259 root (issues prior work/prior work):
/// an absent box is the `null` document, and scalar and array roots pass with only
/// the finiteness walk deciding.
#[test]
fn dyn_json_admits_any_rfc8259_root() {
    let arena = crate::test_arena_ptr();

    // An absent box is the null document.
    assert_eq!(
        unsafe { __faber_clif_v1_dyn_json(arena, std::ptr::null()) },
        1
    );

    for (tag, bits) in [
        (TAG_INT, 42_i64),
        (TAG_BOOL, 1_i64),
        (TAG_TEXT, text_new(arena, b"hello") as i64),
        (TAG_FLOAT, 1.5_f64.to_bits().cast_signed()),
    ] {
        let boxed = unsafe { __faber_clif_v1_dyn_box(arena, tag, bits) };
        assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 1);
    }

    let finite = list_new_from(
        arena,
        &[(TAG_INT, 1), (TAG_TEXT, text_new(arena, b"two") as i64)],
    );
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, finite as i64) };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 1);
}

/// A non-finite number fails the document check at any root, scalars included.
#[test]
fn dyn_json_still_rejects_non_finite_roots_and_descendants() {
    let arena = crate::test_arena_ptr();

    let nan =
        unsafe { __faber_clif_v1_dyn_box(arena, TAG_FLOAT, f64::NAN.to_bits().cast_signed()) };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, nan) }, 0);

    let inf =
        unsafe { __faber_clif_v1_dyn_box(arena, TAG_FLOAT, f64::INFINITY.to_bits().cast_signed()) };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, inf) }, 0);

    let nested = list_new_from(
        arena,
        &[(TAG_INT, 1), (TAG_FLOAT, f64::NAN.to_bits().cast_signed())],
    );
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, nested as i64) };
    assert_eq!(unsafe { __faber_clif_v1_dyn_json(arena, boxed) }, 0);
}
