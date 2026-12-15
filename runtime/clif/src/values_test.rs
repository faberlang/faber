use super::*;

#[test]
fn function_objects_display_opaquely_without_hiding_integer_record_pairs() {
    let arena = crate::test_arena_ptr();
    let name = text_new(arena, b"closure");
    let field = text_new(arena, b"offset");
    let env = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    unsafe { __faber_clif_v1_record_set(arena, env, 0, field, TAG_INT, 4) };
    for environment in [0, env as i64] {
        let object = list_new_from(
            arena,
            &[(TAG_FUNCTION_CODE, 0xDEAD), (TAG_STRUCT, environment)],
        );
        assert_eq!(list_text(unsafe { list_ref(object) }), "<closure>");
        let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, object as i64) };
        assert_eq!(
            list_text(unsafe { list_ref(copied as *const List) }),
            "<closure>"
        );
    }
    let pair = list_new_from(arena, &[(TAG_INT, 42), (TAG_STRUCT, env as i64)]);
    assert_eq!(
        list_text(unsafe { list_ref(pair) }),
        "[42, closure { offset = 4 }]"
    );
    let null_pair = list_new_from(arena, &[(TAG_INT, 42), (TAG_STRUCT, 0)]);
    assert_eq!(list_text(unsafe { list_ref(null_pair) }), "[42, {}]");
}

#[test]
fn float32_display_and_equality_follow_runtime_contract() {
    let f32_one_tenth = f64::from(0.1_f32).to_bits().cast_signed();
    assert_eq!(element_text(TAG_FLOAT32, f32_one_tenth), "0.1");

    let pos_zero = 0.0_f64.to_bits().cast_signed();
    let neg_zero = (-0.0_f64).to_bits().cast_signed();
    let nan = f64::NAN.to_bits().cast_signed();
    assert!(element_equal(TAG_FLOAT, pos_zero, neg_zero));
    assert!(!element_equal(TAG_FLOAT, nan, nan));
}

#[test]
fn duplicate_byte_list_keeps_appends_independent() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = crate::test_arena_ptr();
    let source = list_new_from(arena, &[(TAG_BITS, 1)]);
    let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, source as i64) } as *mut List;
    unsafe {
        __faber_clif_v1_list_push(arena, copied, TAG_BITS, 2);
        __faber_clif_v1_list_push(arena, source, TAG_BITS, 3);
        __faber_clif_v1_list_push(arena, source, TAG_BITS, 4);
        assert_eq!(
            list_ref(copied).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 2)]
        );
        assert_eq!(
            list_ref(source).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 3), (TAG_BITS, 4)]
        );
    }
}

#[test]
fn duplicate_nested_list_copies_inner_storage() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = crate::test_arena_ptr();
    let inner = list_new_from(arena, &[(TAG_BITS, 1)]);
    let outer = list_new_from(arena, &[(TAG_LIST, inner as i64)]);
    let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, outer as i64) } as *mut List;
    unsafe {
        let copied_inner = list_ref(copied).items.as_slice()[0].1 as *mut List;
        __faber_clif_v1_list_push(arena, copied_inner, TAG_BITS, 2);
        assert_eq!(list_ref(inner).items.as_slice(), &[(TAG_BITS, 1)]);
        assert_eq!(
            list_ref(copied_inner).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 2)]
        );
    }
}

#[test]
fn duplicate_preserves_shared_children_across_optional_and_map() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = Arena::new();
    let arena = &raw const arena;
    let child = list_new_from(arena, &[(TAG_INT, 7)]);
    let other = list_new_from(arena, &[(TAG_INT, 7)]);
    let present = __faber_clif_v1_opt_some(arena, TAG_LIST, child as i64);
    let map = map_new_from_entries(arena, false, false, &[(TAG_INT, 1, TAG_LIST, child as i64)]);
    let root = list_new_from(
        arena,
        &[
            (TAG_OPT, present as i64),
            (TAG_MAP, map as i64),
            (TAG_LIST, other as i64),
            (TAG_OPT, 0),
        ],
    );
    let copy = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, root as i64) } as *mut List;
    let second_copy =
        unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, root as i64) } as *mut List;
    unsafe {
        let items = list_ref(copy).items.as_slice();
        let copied_child = (*(items[0].1 as *const Present)).bits as *mut List;
        let second_items = list_ref(second_copy).items.as_slice();
        let second_child = (*(second_items[0].1 as *const Present)).bits as *mut List;
        assert_ne!(second_child, copied_child);
        assert_ne!(second_child, child);
        let copied_map = &*(items[1].1 as *const Map);
        assert_eq!(copied_map.entries.as_slice()[0].3, copied_child as i64);
        assert_ne!(copied_child, child);
        assert_ne!(items[2].1, copied_child as i64);
        assert_eq!(items[3].1, 0);
        __faber_clif_v1_list_push(arena, copied_child, TAG_INT, 9);
        assert_eq!(list_ref(second_child).items.as_slice(), &[(TAG_INT, 7)]);
        assert_eq!(list_ref(child).items.as_slice(), &[(TAG_INT, 7)]);
        assert_eq!(
            list_ref(copied_child).items.as_slice(),
            &[(TAG_INT, 7), (TAG_INT, 9)]
        );
        assert_eq!(
            list_ref(items[2].1 as *const List).items.as_slice(),
            &[(TAG_INT, 7)]
        );
    }
}

#[test]
fn duplicate_scalar_list_and_map_copy_independently_in_two_arena_allocs() {
    use crate::list::{__faber_clif_v1_list_set, list_ref};
    use crate::map::__faber_clif_v1_map_set;

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let list = list_new_from(arena_ptr, &[(TAG_INT, 10), (TAG_INT, 20), (TAG_INT, 30)]);
    let allocs_before = arena.allocations();
    let copied_list =
        unsafe { __faber_clif_v1_duplicate(arena_ptr, TAG_LIST, list as i64) } as *mut List;
    assert_eq!(
        arena.allocations() - allocs_before,
        2,
        "duplicating a scalar list allocates only the item buffer and List header"
    );
    unsafe {
        __faber_clif_v1_list_set(arena_ptr, copied_list, 1, TAG_INT, 99);
        assert_eq!(
            list_ref(list).items.as_slice(),
            &[(TAG_INT, 10), (TAG_INT, 20), (TAG_INT, 30)]
        );
        assert_eq!(
            list_ref(copied_list).items.as_slice(),
            &[(TAG_INT, 10), (TAG_INT, 99), (TAG_INT, 30)]
        );
    }

    let map = map_new_from_entries(
        arena_ptr,
        false,
        false,
        &[(TAG_INT, 1, TAG_INT, 100), (TAG_INT, 2, TAG_INT, 200)],
    );
    let map_allocs_before = arena.allocations();
    let copied_map =
        unsafe { __faber_clif_v1_duplicate(arena_ptr, TAG_MAP, map as i64) } as *mut Map;
    assert_eq!(
        arena.allocations() - map_allocs_before,
        2,
        "duplicating a scalar map allocates only the entry buffer and Map header"
    );
    unsafe {
        __faber_clif_v1_map_set(arena_ptr, copied_map, TAG_INT, 1, TAG_INT, 999);
        assert_eq!(
            (*map).entries.as_slice(),
            &[(TAG_INT, 1, TAG_INT, 100), (TAG_INT, 2, TAG_INT, 200)]
        );
        assert_eq!(
            (*copied_map).entries.as_slice(),
            &[(TAG_INT, 1, TAG_INT, 999), (TAG_INT, 2, TAG_INT, 200)]
        );
    }
}

#[test]
fn duplicate_nested_map_keeps_inner_list_independent() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = crate::test_arena_ptr();
    let inner = list_new_from(arena, &[(TAG_INT, 7)]);
    let map = map_new_from_entries(arena, false, false, &[(TAG_INT, 1, TAG_LIST, inner as i64)]);
    let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_MAP, map as i64) } as *mut Map;
    unsafe {
        let copied_inner = (*copied).entries.as_slice()[0].3 as *mut List;
        __faber_clif_v1_list_push(arena, copied_inner, TAG_INT, 8);
        assert_eq!(list_ref(inner).items.as_slice(), &[(TAG_INT, 7)]);
        assert_eq!(
            list_ref(copied_inner).items.as_slice(),
            &[(TAG_INT, 7), (TAG_INT, 8)]
        );
    }
}

#[repr(C, align(8))]
struct TestWideSlot<const LIMBS: usize> {
    header: u64,
    limbs: [u64; LIMBS],
}

impl<const LIMBS: usize> TestWideSlot<LIMBS> {
    const fn zeroed() -> Self {
        Self {
            header: 0,
            limbs: [0; LIMBS],
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        std::ptr::from_mut(self).cast::<u8>()
    }

    fn as_ptr(&self) -> *const u8 {
        std::ptr::from_ref(self).cast::<u8>()
    }
}

#[inline(never)]
unsafe fn build_wide_aggregates_on_stack(arena: *const Arena) -> (*mut Record, *mut List) {
    use crate::list::{__faber_clif_v1_list_new_wide, __faber_clif_v1_list_push_wide};
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_u64,
    };

    let mut u256_slot = TestWideSlot::<4>::zeroed();
    let mut i256_slot = TestWideSlot::<4>::zeroed();
    let dec_pos = b"340282366920938463463374607431768211556"; // 2^128 + 100
    let dec_neg = b"-340282366920938463463374607431768211500"; // -(2^128 + 44)
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            u256_slot.as_mut_ptr(),
            dec_pos.as_ptr(),
            i64::try_from(dec_pos.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            i256_slot.as_mut_ptr(),
            dec_neg.as_ptr(),
            i64::try_from(dec_neg.len()).unwrap_or(0),
            256,
            1,
            0,
        );
    }

    let rec_name = text_new(arena, b"Pair");
    let field_a = text_new(arena, b"a");
    let field_b = text_new(arena, b"b");
    let record = unsafe { __faber_clif_v1_record_new_wide(arena, rec_name, 0, 2, 10) };
    unsafe {
        __faber_clif_v1_record_set_wide(
            arena,
            record,
            0,
            field_a,
            TAG_WIDE_INT,
            u256_slot.as_ptr(),
            256,
        );
        __faber_clif_v1_record_set_wide(
            arena,
            record,
            1,
            field_b,
            TAG_WIDE_INT,
            i256_slot.as_ptr(),
            256,
        );
    }

    let list = __faber_clif_v1_list_new_wide(arena, 2, 10);
    unsafe {
        __faber_clif_v1_list_push_wide(arena, list, TAG_WIDE_INT, u256_slot.as_ptr(), 256);
        __faber_clif_v1_list_push_wide(arena, list, TAG_WIDE_INT, i256_slot.as_ptr(), 256);

        // Clobber stack locals before returning to ensure aggregates hold owned copies,
        // never escaping stack pointers.
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            u256_slot.as_mut_ptr(),
            999,
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            i256_slot.as_mut_ptr(),
            888,
            256,
            1,
            0,
        );
    }
    (record, list)
}

#[test]
fn wide_aggregate_lifetime_and_value_copy_preserve_independent_storage() {
    use crate::list::{__faber_clif_v1_list_get, __faber_clif_v1_list_set_wide};
    use crate::wide_limbs::__faber_clif_v1_wide_limbs_from_u64;

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let (record, list) = unsafe { build_wide_aggregates_on_stack(arena_ptr) };

    unsafe {
        let rec_a = __faber_clif_v1_record_get(arena_ptr, record, 0) as *const u8;
        let rec_b = __faber_clif_v1_record_get(arena_ptr, record, 1) as *const u8;
        let list_0 = __faber_clif_v1_list_get(arena_ptr, list, 0) as *const u8;
        let list_1 = __faber_clif_v1_list_get(arena_ptr, list, 1) as *const u8;
        assert_eq!(
            crate::wide_limbs::text(rec_a),
            "340282366920938463463374607431768211556"
        );
        assert_eq!(
            crate::wide_limbs::text(rec_b),
            "-340282366920938463463374607431768211500"
        );
        assert_eq!(
            crate::wide_limbs::text(list_0),
            "340282366920938463463374607431768211556"
        );
        assert_eq!(
            crate::wide_limbs::text(list_1),
            "-340282366920938463463374607431768211500"
        );

        // Deep-duplicate both aggregates and overwrite the duplicates in place; originals
        // must remain unaffected (independent owned storage, zero aliasing).
        let rec_dup =
            __faber_clif_v1_duplicate(arena_ptr, TAG_STRUCT, record as i64) as *mut Record;
        let list_dup = __faber_clif_v1_duplicate(arena_ptr, TAG_LIST, list as i64) as *mut List;
        let mut replacement = TestWideSlot::<4>::zeroed();
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            replacement.as_mut_ptr(),
            42,
            256,
            0,
            0,
        );
        let field_a = text_new(arena_ptr, b"a");
        __faber_clif_v1_record_set_wide(
            arena_ptr,
            rec_dup,
            0,
            field_a,
            TAG_WIDE_INT,
            replacement.as_ptr(),
            256,
        );
        __faber_clif_v1_list_set_wide(
            arena_ptr,
            list_dup,
            0,
            TAG_WIDE_INT,
            replacement.as_ptr(),
            256,
        );

        let dup_a = __faber_clif_v1_record_get(arena_ptr, rec_dup, 0) as *const u8;
        let dup_0 = __faber_clif_v1_list_get(arena_ptr, list_dup, 0) as *const u8;
        assert_eq!(crate::wide_limbs::text(dup_a), "42");
        assert_eq!(crate::wide_limbs::text(dup_0), "42");
        assert_eq!(
            crate::wide_limbs::text(rec_a),
            "340282366920938463463374607431768211556"
        );
        assert_eq!(
            crate::wide_limbs::text(list_0),
            "340282366920938463463374607431768211556"
        );
    }
}

#[test]
fn wide_aggregate_repeated_overwrites_allocate_zero_arena_bytes() {
    use crate::list::{
        __faber_clif_v1_list_get, __faber_clif_v1_list_new_wide, __faber_clif_v1_list_push_wide,
        __faber_clif_v1_list_set_wide,
    };
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_binop, __faber_clif_v1_wide_limbs_from_dec,
        __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let rec_name = text_new(arena_ptr, b"Box256");
    let field_x = text_new(arena_ptr, b"x");

    let mut base = TestWideSlot::<4>::zeroed();
    let mut step = TestWideSlot::<4>::zeroed();
    let mut current = TestWideSlot::<4>::zeroed();
    let dec_base = b"340282366920938463463374607431768211456"; // 2^128
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            base.as_mut_ptr(),
            dec_base.as_ptr(),
            i64::try_from(dec_base.len()).unwrap_or(0),
            256,
            0,
            0,
        );
    }

    let record = unsafe { __faber_clif_v1_record_new_wide(arena_ptr, rec_name, 0, 1, 5) };
    let list = __faber_clif_v1_list_new_wide(arena_ptr, 1, 5);
    unsafe {
        __faber_clif_v1_record_set_wide(
            arena_ptr,
            record,
            0,
            field_x,
            TAG_WIDE_INT,
            base.as_ptr(),
            256,
        );
        __faber_clif_v1_list_push_wide(arena_ptr, list, TAG_WIDE_INT, base.as_ptr(), 256);
    }

    let allocs_before = arena.allocations();
    let bytes_before = arena.used_bytes();

    for iter in 0..1000_i64 {
        unsafe {
            __faber_clif_v1_wide_limbs_from_u64(
                std::ptr::null(),
                step.as_mut_ptr(),
                iter,
                256,
                0,
                0,
            );
            __faber_clif_v1_wide_limbs_binop(
                std::ptr::null(),
                current.as_mut_ptr(),
                0, // Add
                base.as_ptr(),
                step.as_ptr(),
                256,
                0,
            );
            __faber_clif_v1_record_set_wide(
                arena_ptr,
                record,
                0,
                field_x,
                TAG_WIDE_INT,
                current.as_ptr(),
                256,
            );
            __faber_clif_v1_list_set_wide(arena_ptr, list, 0, TAG_WIDE_INT, current.as_ptr(), 256);
        }
    }

    assert_eq!(
        arena.allocations(),
        allocs_before,
        "1,000 repeated record/list wide overwrites must make zero arena allocations"
    );
    assert_eq!(
        arena.used_bytes(),
        bytes_before,
        "1,000 repeated record/list wide overwrites must allocate zero arena bytes"
    );

    unsafe {
        let rec_x = __faber_clif_v1_record_get(arena_ptr, record, 0) as *const u8;
        let list_0 = __faber_clif_v1_list_get(arena_ptr, list, 0) as *const u8;
        assert_eq!(
            crate::wide_limbs::text(rec_x),
            "340282366920938463463374607431768212455"
        );
        assert_eq!(
            crate::wide_limbs::text(list_0),
            "340282366920938463463374607431768212455"
        );
    }
}

#[test]
fn list_get_opt_snapshot_survives_in_place_wide_overwrite() {
    use crate::list::{
        __faber_clif_v1_list_get, __faber_clif_v1_list_get_opt, __faber_clif_v1_list_new_wide,
        __faber_clif_v1_list_push_wide, __faber_clif_v1_list_set_wide,
    };
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let list = __faber_clif_v1_list_new_wide(arena_ptr, 1, 5);

    let mut initial = TestWideSlot::<4>::zeroed();
    let mut replacement = TestWideSlot::<4>::zeroed();
    let dec_initial = b"340282366920938463463374607431768211556"; // 2^128 + 100
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            initial.as_mut_ptr(),
            dec_initial.as_ptr(),
            i64::try_from(dec_initial.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            replacement.as_mut_ptr(),
            99,
            256,
            0,
            0,
        );
        __faber_clif_v1_list_push_wide(arena_ptr, list, TAG_WIDE_INT, initial.as_ptr(), 256);
    }

    unsafe {
        // Snapshot the element as an optional before any mutation: the present cell
        // must own a copy of the wide limbs, not alias the list's wide storage.
        let snapshot = __faber_clif_v1_list_get_opt(arena_ptr, list, 0);
        assert!(!snapshot.is_null());
        let snap_cell = optional_cell(snapshot).expect("present snapshot");
        assert_eq!(snap_cell.0, TAG_WIDE_INT);
        assert_eq!(
            crate::wide_limbs::text(snap_cell.1 as *const u8),
            "340282366920938463463374607431768211556"
        );

        // Overwrite the slot in place and verify the snapshot is unchanged.
        __faber_clif_v1_list_set_wide(arena_ptr, list, 0, TAG_WIDE_INT, replacement.as_ptr(), 256);
        assert_eq!(
            crate::wide_limbs::text(snap_cell.1 as *const u8),
            "340282366920938463463374607431768211556",
            "get_opt snapshot must not alias List.wide_storage"
        );
        let overwritten = __faber_clif_v1_list_get(arena_ptr, list, 0) as *const u8;
        assert_eq!(crate::wide_limbs::text(overwritten), "99");

        // Out-of-range reads are none.
        assert!(__faber_clif_v1_list_get_opt(arena_ptr, list, 1).is_null());
        assert!(__faber_clif_v1_list_get_opt(arena_ptr, list, -1).is_null());
    }
}

#[inline(never)]
unsafe fn build_wide_map_and_set_on_stack(arena_ptr: *const Arena) -> (*mut Map, *mut Map) {
    use crate::map::{__faber_clif_v1_map_new_wide, __faber_clif_v1_map_set_wide};
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_u64,
    };

    let mut key_slot = TestWideSlot::<4>::zeroed();
    let mut val_slot = TestWideSlot::<4>::zeroed();
    let mut extra_slot = TestWideSlot::<4>::zeroed();
    let dec_key = b"340282366920938463463374607431768211463"; // 2^128 + 7
    let dec_val = b"-340282366920938463463374607431768211500"; // -(2^128 + 44)
    let dec_extra = b"340282366920938463463374607431768211555"; // 2^128 + 99

    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            key_slot.as_mut_ptr(),
            dec_key.as_ptr(),
            i64::try_from(dec_key.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            val_slot.as_mut_ptr(),
            dec_val.as_ptr(),
            i64::try_from(dec_val.len()).unwrap_or(0),
            256,
            1,
            0,
        );
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            extra_slot.as_mut_ptr(),
            dec_extra.as_ptr(),
            i64::try_from(dec_extra.len()).unwrap_or(0),
            256,
            0,
            0,
        );
    }

    let map = __faber_clif_v1_map_new_wide(arena_ptr, 0, 1, 10);
    let set = __faber_clif_v1_map_new_wide(arena_ptr, 1, 2, 10);
    unsafe {
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            map,
            TAG_WIDE_INT,
            key_slot.as_ptr() as i64,
            256,
            TAG_WIDE_INT,
            val_slot.as_ptr() as i64,
            256,
        );
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            set,
            TAG_WIDE_INT,
            key_slot.as_ptr() as i64,
            256,
            0,
            0,
            0,
        );
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            set,
            TAG_WIDE_INT,
            extra_slot.as_ptr() as i64,
            256,
            0,
            0,
            0,
        );

        // Clobber stack locals before returning to prove Map and Set own their wide storage.
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            key_slot.as_mut_ptr(),
            999,
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            val_slot.as_mut_ptr(),
            888,
            256,
            1,
            0,
        );
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            extra_slot.as_mut_ptr(),
            777,
            256,
            0,
            0,
        );
    }
    (map, set)
}

#[test]
fn wide_map_and_set_lifetime_and_value_copy_preserve_independent_storage() {
    use crate::map::{
        __faber_clif_v1_map_get, __faber_clif_v1_map_get_opt, __faber_clif_v1_map_has,
        __faber_clif_v1_map_new_wide, __faber_clif_v1_map_set_wide, __faber_clif_v1_set_algebra,
    };
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let (map, set) = unsafe { build_wide_map_and_set_on_stack(arena_ptr) };

    let mut probe_key = TestWideSlot::<4>::zeroed();
    let mut probe_extra = TestWideSlot::<4>::zeroed();
    let dec_key = b"340282366920938463463374607431768211463"; // 2^128 + 7
    let dec_extra = b"340282366920938463463374607431768211555"; // 2^128 + 99
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            probe_key.as_mut_ptr(),
            dec_key.as_ptr(),
            i64::try_from(dec_key.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            probe_extra.as_mut_ptr(),
            dec_extra.as_ptr(),
            i64::try_from(dec_extra.len()).unwrap_or(0),
            256,
            0,
            0,
        );

        let val_ptr =
            __faber_clif_v1_map_get(arena_ptr, map, TAG_WIDE_INT, probe_key.as_ptr() as i64)
                as *const u8;
        assert_eq!(
            crate::wide_limbs::text(val_ptr),
            "-340282366920938463463374607431768211500"
        );
        assert_eq!(
            __faber_clif_v1_map_has(arena_ptr, set, TAG_WIDE_INT, probe_key.as_ptr() as i64),
            1
        );
        assert_eq!(
            __faber_clif_v1_map_has(arena_ptr, set, TAG_WIDE_INT, probe_extra.as_ptr() as i64),
            1
        );

        // Snapshot optional value before overwriting map in place: Present must stay isolated.
        let opt_snapshot =
            __faber_clif_v1_map_get_opt(arena_ptr, map, TAG_WIDE_INT, probe_key.as_ptr() as i64);
        assert!(!opt_snapshot.is_null());

        // Deep-duplicate map and overwrite duplicate in place; original must remain unaffected.
        let map_dup = __faber_clif_v1_duplicate(arena_ptr, TAG_MAP, map as i64) as *mut Map;
        let mut replacement = TestWideSlot::<4>::zeroed();
        __faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            replacement.as_mut_ptr(),
            42,
            256,
            1,
            0,
        );
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            map_dup,
            TAG_WIDE_INT,
            probe_key.as_ptr() as i64,
            256,
            TAG_WIDE_INT,
            replacement.as_ptr() as i64,
            256,
        );
        let dup_val =
            __faber_clif_v1_map_get(arena_ptr, map_dup, TAG_WIDE_INT, probe_key.as_ptr() as i64)
                as *const u8;
        assert_eq!(crate::wide_limbs::text(dup_val), "42");
        assert_eq!(
            crate::wide_limbs::text(val_ptr),
            "-340282366920938463463374607431768211500"
        );

        // Overwrite original map in place and verify previously extracted optional snapshot is unchanged.
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            map,
            TAG_WIDE_INT,
            probe_key.as_ptr() as i64,
            256,
            TAG_WIDE_INT,
            replacement.as_ptr() as i64,
            256,
        );
        let snap_cell = optional_cell(opt_snapshot).expect("present snapshot");
        assert_eq!(
            crate::wide_limbs::text(snap_cell.1 as *const u8),
            "-340282366920938463463374607431768211500"
        );

        // Set algebra copies wide elements into independent owned storage.
        let other_set = __faber_clif_v1_map_new_wide(arena_ptr, 1, 1, 5);
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            other_set,
            TAG_WIDE_INT,
            replacement.as_ptr() as i64,
            256,
            0,
            0,
            0,
        );
        let union_set = __faber_clif_v1_set_algebra(arena_ptr, set, other_set, 0);
        assert_eq!(
            __faber_clif_v1_map_has(
                arena_ptr,
                union_set,
                TAG_WIDE_INT,
                probe_key.as_ptr() as i64
            ),
            1
        );
        assert_eq!(
            __faber_clif_v1_map_has(
                arena_ptr,
                union_set,
                TAG_WIDE_INT,
                replacement.as_ptr() as i64
            ),
            1
        );
    }
}

#[test]
fn wide_map_and_set_repeated_overwrites_allocate_zero_arena_bytes() {
    use crate::map::{
        __faber_clif_v1_map_get, __faber_clif_v1_map_has, __faber_clif_v1_map_len,
        __faber_clif_v1_map_new_wide, __faber_clif_v1_map_set_wide,
    };
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_binop, __faber_clif_v1_wide_limbs_from_dec,
        __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;

    let mut key = TestWideSlot::<4>::zeroed();
    let mut base = TestWideSlot::<4>::zeroed();
    let mut step = TestWideSlot::<4>::zeroed();
    let mut current = TestWideSlot::<4>::zeroed();
    let dec_key = b"340282366920938463463374607431768211463"; // 2^128 + 7
    let dec_base = b"340282366920938463463374607431768211456"; // 2^128
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            key.as_mut_ptr(),
            dec_key.as_ptr(),
            i64::try_from(dec_key.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            base.as_mut_ptr(),
            dec_base.as_ptr(),
            i64::try_from(dec_base.len()).unwrap_or(0),
            256,
            0,
            0,
        );
    }

    let map = __faber_clif_v1_map_new_wide(arena_ptr, 0, 1, 10);
    let set = __faber_clif_v1_map_new_wide(arena_ptr, 1, 1, 5);
    unsafe {
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            map,
            TAG_WIDE_INT,
            key.as_ptr() as i64,
            256,
            TAG_WIDE_INT,
            base.as_ptr() as i64,
            256,
        );
        __faber_clif_v1_map_set_wide(
            arena_ptr,
            set,
            TAG_WIDE_INT,
            key.as_ptr() as i64,
            256,
            0,
            0,
            0,
        );
    }

    let allocs_before = arena.allocations();
    let bytes_before = arena.used_bytes();

    for iter in 0..1000_i64 {
        unsafe {
            __faber_clif_v1_wide_limbs_from_u64(
                std::ptr::null(),
                step.as_mut_ptr(),
                iter,
                256,
                0,
                0,
            );
            __faber_clif_v1_wide_limbs_binop(
                std::ptr::null(),
                current.as_mut_ptr(),
                0, // Add
                base.as_ptr(),
                step.as_ptr(),
                256,
                0,
            );
            __faber_clif_v1_map_set_wide(
                arena_ptr,
                map,
                TAG_WIDE_INT,
                key.as_ptr() as i64,
                256,
                TAG_WIDE_INT,
                current.as_ptr() as i64,
                256,
            );
            __faber_clif_v1_map_set_wide(
                arena_ptr,
                set,
                TAG_WIDE_INT,
                key.as_ptr() as i64,
                256,
                0,
                0,
                0,
            );
        }
    }

    assert_eq!(
        arena.allocations(),
        allocs_before,
        "1,000 repeated map/set wide overwrites must make zero arena allocations"
    );
    assert_eq!(
        arena.used_bytes(),
        bytes_before,
        "1,000 repeated map/set wide overwrites must allocate zero arena bytes"
    );

    unsafe {
        assert_eq!(__faber_clif_v1_map_len(arena_ptr, map), 1);
        assert_eq!(__faber_clif_v1_map_len(arena_ptr, set), 1);
        assert_eq!(
            __faber_clif_v1_map_has(arena_ptr, set, TAG_WIDE_INT, key.as_ptr() as i64),
            1
        );
        let final_val =
            __faber_clif_v1_map_get(arena_ptr, map, TAG_WIDE_INT, key.as_ptr() as i64) as *const u8;
        assert_eq!(
            crate::wide_limbs::text(final_val),
            "340282366920938463463374607431768212455"
        );
    }
}

#[inline(never)]
unsafe fn build_wide_optional_on_stack(arena_ptr: *const Arena) -> *const Present {
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_u64,
    };

    let mut slot = TestWideSlot::<4>::zeroed();
    let dec = b"340282366920938463463374607431768211475"; // 2^128 + 19
    unsafe {
        __faber_clif_v1_wide_limbs_from_dec(
            std::ptr::null(),
            slot.as_mut_ptr(),
            dec.as_ptr(),
            i64::try_from(dec.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        let opt = __faber_clif_v1_opt_some_wide(arena_ptr, TAG_WIDE_INT, slot.as_ptr(), 256);
        // Clobber stack local before returning to prove optional owns its inline limbs.
        __faber_clif_v1_wide_limbs_from_u64(std::ptr::null(), slot.as_mut_ptr(), 999, 256, 0, 0);
        opt
    }
}

#[test]
fn wide_optional_lifetime_value_copy_and_repeated_replacement_use_optional_owned_storage() {
    use crate::wide_limbs::{
        __faber_clif_v1_wide_limbs_binop, __faber_clif_v1_wide_limbs_from_u64,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;

    let allocs_before_build = arena.allocations();
    let initial = unsafe { build_wide_optional_on_stack(arena_ptr) };
    assert_eq!(
        arena.allocations() - allocs_before_build,
        1,
        "optional wide construction must perform exactly one optional-owned allocation"
    );

    unsafe {
        let cell = optional_cell(initial).expect("present wide optional");
        assert_eq!(cell.0, TAG_WIDE_INT);
        assert_eq!(
            cell.1 as usize,
            (initial as usize) + std::mem::size_of::<Present>(),
            "wide limbs must live inline inside the Present allocation"
        );
        assert_eq!(
            crate::wide_limbs::text(cell.1 as *const u8),
            "340282366920938463463374607431768211475"
        );

        let allocs_before_dup = arena.allocations();
        let dup = __faber_clif_v1_duplicate(arena_ptr, TAG_OPT, initial as i64) as *const Present;
        assert_eq!(
            arena.allocations() - allocs_before_dup,
            1,
            "duplicating a wide optional must perform one optional-owned allocation"
        );
        assert_ne!(dup, initial);
        let dup_cell = optional_cell(dup).expect("duplicated present wide optional");
        assert_eq!(
            dup_cell.1 as usize,
            (dup as usize) + std::mem::size_of::<Present>()
        );
        assert_eq!(
            crate::wide_limbs::text(dup_cell.1 as *const u8),
            "340282366920938463463374607431768211475"
        );

        // Repeated optional replacement preserves earlier copies and performs exactly one
        // optional-owned allocation per replacement (zero separate WIDE_LIMBS_BOX calls).
        let mut one = TestWideSlot::<4>::zeroed();
        let mut next = TestWideSlot::<4>::zeroed();
        __faber_clif_v1_wide_limbs_from_u64(std::ptr::null(), one.as_mut_ptr(), 1, 256, 0, 0);

        let saved = initial;
        let mut current = initial;
        let allocs_before_loop = arena.allocations();
        for _ in 0..1000 {
            let cur_ptr = __faber_clif_v1_opt_bits(arena_ptr, current) as *const u8;
            __faber_clif_v1_wide_limbs_binop(
                std::ptr::null(),
                next.as_mut_ptr(),
                0, // Add
                cur_ptr,
                one.as_ptr(),
                256,
                0,
            );
            current = __faber_clif_v1_opt_some_wide(arena_ptr, TAG_WIDE_INT, next.as_ptr(), 256);
        }
        assert_eq!(
            arena.allocations() - allocs_before_loop,
            1000,
            "1,000 repeated optional wide replacements must make zero separate wide-box allocations"
        );

        let saved_ptr = __faber_clif_v1_opt_bits(arena_ptr, saved) as *const u8;
        let final_ptr = __faber_clif_v1_opt_bits(arena_ptr, current) as *const u8;
        assert_eq!(
            crate::wide_limbs::text(saved_ptr),
            "340282366920938463463374607431768211475"
        );
        assert_eq!(
            crate::wide_limbs::text(final_ptr),
            "340282366920938463463374607431768212475"
        );
    }
}

#[test]
fn matrix_new_duplicate_display_and_equality_follow_row_major_cells() {
    let arena = crate::test_arena_ptr();
    let cols = 2_i64;
    let rows = 2_i64;
    let matrix = __faber_clif_v1_matrix_new(arena, rows, cols, TAG_INT);
    unsafe {
        assert_eq!((*matrix).rows, 2);
        assert_eq!((*matrix).columns, 2);
        assert_eq!((*matrix).cells.as_slice(), &[0, 0, 0, 0]);
        for (slot, value) in (*matrix).cells.as_mut_slice().iter_mut().zip(1..=4) {
            *slot = value;
        }
    }
    assert_eq!(element_text(TAG_MATRIX, matrix as i64), "[1, 2, 3, 4]");
    let nested = list_new_from(arena, &[(TAG_MATRIX, matrix as i64)]);
    assert_eq!(element_text(TAG_LIST, nested as i64), "[[1, 2, 3, 4]]");
    assert_eq!(
        element_text_in(TAG_LIST, nested as i64, true),
        "[[1, 2, 3, 4]]"
    );

    let copied =
        unsafe { __faber_clif_v1_duplicate(arena, TAG_MATRIX, matrix as i64) } as *mut Matrix;
    assert!(element_equal(TAG_MATRIX, matrix as i64, copied as i64));
    unsafe {
        (*matrix).cells.as_mut_slice()[0] = 9;
    }
    assert!(!element_equal(TAG_MATRIX, matrix as i64, copied as i64));
    assert_eq!(element_text(TAG_MATRIX, copied as i64), "[1, 2, 3, 4]");

    let other = __faber_clif_v1_matrix_new(arena, 1, 2, TAG_INT);
    unsafe {
        (*other).cells.as_mut_slice()[0] = 1;
        (*other).cells.as_mut_slice()[1] = 2;
    }
    assert_eq!(
        element_order(TAG_MATRIX, other as i64, copied as i64),
        std::cmp::Ordering::Less
    );
}

#[test]
fn matrix_eq_entry_compares_row_major_cells_and_shape() {
    let arena = crate::test_arena_ptr();
    let fill = |rows: i64, columns: i64, cells: &[i64]| {
        let matrix = __faber_clif_v1_matrix_new(arena, rows, columns, TAG_INT);
        for (slot, value) in unsafe { (*matrix).cells.as_mut_slice() }
            .iter_mut()
            .zip(cells.iter().copied())
        {
            *slot = value;
        }
        matrix
    };
    let left = fill(2, 3, &[1, 2, 3, 4, 5, 6]);
    let same = fill(2, 3, &[1, 2, 3, 4, 5, 6]);
    let other_cell = fill(2, 3, &[1, 2, 3, 4, 5, 7]);
    let transposed = fill(3, 2, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, left, same),
        1,
        "equal cells and shape compare equal"
    );
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, left, left),
        1,
        "a matrix equals itself"
    );
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, left, other_cell),
        0,
        "one differing cell compares unequal"
    );
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, left, transposed),
        0,
        "the same cells in another shape compare unequal"
    );
    let empty = fill(2, 0, &[]);
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, empty, fill(2, 0, &[])),
        1,
        "two 2x0 matrices compare equal"
    );
    assert_eq!(
        __faber_clif_v1_matrix_eq(arena, empty, fill(0, 2, &[])),
        0,
        "2x0 and 0x2 have different shapes"
    );
}

#[test]
fn matrix_compare_entry_orders_shape_then_row_major_cells() {
    let arena = crate::test_arena_ptr();
    let fill = |rows: i64, columns: i64, cells: &[i64]| {
        let matrix = __faber_clif_v1_matrix_new(arena, rows, columns, TAG_INT);
        for (slot, value) in unsafe { (*matrix).cells.as_mut_slice() }
            .iter_mut()
            .zip(cells.iter().copied())
        {
            *slot = value;
        }
        matrix
    };
    let left = fill(2, 3, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(
        __faber_clif_v1_matrix_compare(arena, left, fill(2, 3, &[1, 2, 3, 4, 5, 6])),
        0,
        "equal cells and shape order equal"
    );
    assert_eq!(
        __faber_clif_v1_matrix_compare(arena, left, fill(2, 3, &[1, 2, 3, 4, 5, 7])),
        -1,
        "the first differing cell decides"
    );
    assert_eq!(
        __faber_clif_v1_matrix_compare(arena, left, fill(3, 2, &[1, 2, 3, 4, 5, 6])),
        -1,
        "the row count is compared before any cell"
    );
    assert_eq!(
        __faber_clif_v1_matrix_compare(arena, fill(2, 0, &[]), fill(0, 2, &[])),
        1,
        "2x0 orders after 0x2"
    );
}

#[test]
fn matrix_duplicate_owns_wide_cells_and_nested_handles() {
    use crate::list::__faber_clif_v1_list_push;
    use crate::wide_limbs::__faber_clif_v1_wide_limbs_from_u64;

    let arena = crate::test_arena_ptr();
    let mut wide = TestWideSlot::<2>::zeroed();
    unsafe { __faber_clif_v1_wide_limbs_from_u64(arena, wide.as_mut_ptr(), 42, 128, 0, 0) };
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_WIDE_INT);
    unsafe { (*matrix).cells.as_mut_slice()[0] = wide.as_ptr() as i64 };
    let copied =
        unsafe { __faber_clif_v1_duplicate(arena, TAG_MATRIX, matrix as i64) } as *mut Matrix;
    unsafe {
        __faber_clif_v1_wide_limbs_from_u64(arena, wide.as_mut_ptr(), 7, 128, 0, 0);
        let cell = (*copied).cells.as_slice()[0];
        assert_ne!(cell, wide.as_ptr() as i64);
        assert_eq!(crate::wide_limbs::text(cell as *const u8), "42");
    }

    let child = list_new_from(arena, &[(TAG_INT, 1)]);
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 2, TAG_LIST);
    unsafe { (*matrix).cells.as_mut_slice().fill(child as i64) };
    let copied =
        unsafe { __faber_clif_v1_duplicate(arena, TAG_MATRIX, matrix as i64) } as *mut Matrix;
    unsafe {
        let cells = (*copied).cells.as_slice();
        assert_eq!(cells[0], cells[1]);
        assert_ne!(cells[0], child as i64);
        __faber_clif_v1_list_push(arena, child, TAG_INT, 2);
        assert_eq!(
            crate::list::list_ref(cells[0] as *const List)
                .items
                .as_slice(),
            &[(TAG_INT, 1)]
        );
    }
    for (rows, columns) in [(0, 2), (2, 0)] {
        let empty = __faber_clif_v1_matrix_new(arena, rows, columns, TAG_LIST);
        let copied =
            unsafe { __faber_clif_v1_duplicate(arena, TAG_MATRIX, empty as i64) } as *mut Matrix;
        unsafe {
            assert!((*copied).cells.is_empty());
        }
    }
}

#[test]
fn matrix_list_order_compares_tags_before_payloads() {
    let arena = crate::test_arena_ptr();
    let matrix = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    // Use the same bits in both cells: only the tag can distinguish them.
    let matrix_list = list_new_from(arena, &[(TAG_MATRIX, matrix as i64)]);
    let integer_list = list_new_from(arena, &[(TAG_INT, matrix as i64)]);
    let forward =
        unsafe { crate::list::__faber_clif_v1_list_compare(arena, matrix_list, integer_list) };
    let reverse =
        unsafe { crate::list::__faber_clif_v1_list_compare(arena, integer_list, matrix_list) };
    assert_ne!(forward, 0);
    assert_eq!(forward, -reverse);

    let larger = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe { (*larger).cells.as_mut_slice()[0] = 1 };
    let matrices = list_new_from(
        arena,
        &[(TAG_MATRIX, larger as i64), (TAG_MATRIX, matrix as i64)],
    );
    let ordered = unsafe { crate::list::__faber_clif_v1_list_sorted(arena, matrices) };
    unsafe {
        assert_eq!(
            (*ordered).items.as_slice(),
            &[(TAG_MATRIX, matrix as i64), (TAG_MATRIX, larger as i64)]
        );
    }

    let mixed = list_new_from(
        arena,
        &[(TAG_MATRIX, matrix as i64), (TAG_INT, matrix as i64)],
    );
    let sorted = unsafe { crate::list::__faber_clif_v1_list_sorted(arena, mixed) };
    let items = list_new_from(arena, &[(TAG_INT, 1), (TAG_INT, 2)]);
    let sorted_by =
        unsafe { crate::list::__faber_clif_v1_list_sorted_by_keys(arena, items, mixed) };
    unsafe {
        assert_eq!(
            (*sorted).items.as_slice(),
            &[(TAG_INT, matrix as i64), (TAG_MATRIX, matrix as i64)]
        );
        assert_eq!((*sorted_by).items.as_slice(), &[(TAG_INT, 2), (TAG_INT, 1)]);
    }
}

#[test]
fn matrix_optional_order_walks_payloads_not_handles() {
    let arena = crate::test_arena_ptr();
    let first = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    let second = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe {
        (*first).cells.as_mut_slice()[0] = 7;
        (*second).cells.as_mut_slice()[0] = 7;
    }
    let a = __faber_clif_v1_opt_some(arena, TAG_MATRIX, first as i64);
    let b = __faber_clif_v1_opt_some(arena, TAG_MATRIX, second as i64);
    let left = list_new_from(arena, &[(TAG_OPT, a as i64)]);
    let right = list_new_from(arena, &[(TAG_OPT, b as i64)]);
    assert_eq!(
        unsafe { crate::list::__faber_clif_v1_list_compare(arena, left, right) },
        0
    );
    unsafe {
        (*second).cells.as_mut_slice()[0] = 8;
    }
    assert!(unsafe { crate::list::__faber_clif_v1_list_compare(arena, left, right) } < 0);
    assert!(element_order(TAG_OPT, 0, a as i64).is_lt());
    assert!(element_order(TAG_OPT, a as i64, 0).is_gt());
}

#[test]
fn matrix_recursive_display_empty_axes_and_heterogeneous_order() {
    let arena = crate::test_arena_ptr();
    for (rows, columns) in [(2, 0), (0, 2)] {
        let matrix = __faber_clif_v1_matrix_new(arena, rows, columns, TAG_INT);
        assert_eq!(element_text(TAG_MATRIX, matrix as i64), "[]");
        assert_eq!(element_text_in(TAG_MATRIX, matrix as i64, true), "[]");
    }
    let text = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_TEXT);
    let integer = __faber_clif_v1_matrix_new(arena, 1, 1, TAG_INT);
    unsafe {
        (*integer).cells.as_mut_slice()[0] = 1;
    }
    let forward = element_order(TAG_MATRIX, text as i64, integer as i64);
    assert_ne!(forward, std::cmp::Ordering::Equal);
    assert_eq!(
        forward,
        element_order(TAG_MATRIX, integer as i64, text as i64).reverse()
    );
}

#[test]
fn boxed_variant_membership_checks_tag_name_and_variant() {
    let arena = crate::test_arena_ptr();
    let name = text_new(arena, b"Message.Number");
    let other = text_new(arena, b"Message.Empty");
    let variant = unsafe { __faber_clif_v1_record_new(arena, name, 1) };
    let nominal = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    let boxed_variant = __faber_clif_v1_opt_some(arena, TAG_STRUCT, variant as i64);
    let boxed_nominal = __faber_clif_v1_opt_some(arena, TAG_STRUCT, nominal as i64);
    let boxed_int = __faber_clif_v1_opt_some(arena, TAG_INT, 7);
    unsafe {
        assert_eq!(
            __faber_clif_v1_union_is_variant(arena, boxed_variant, name),
            1
        );
        assert_eq!(
            __faber_clif_v1_union_is_variant(arena, boxed_variant, other),
            0
        );
        assert_eq!(
            __faber_clif_v1_union_is_variant(arena, boxed_nominal, name),
            0
        );
        assert_eq!(__faber_clif_v1_union_is_variant(arena, boxed_int, name), 0);
        assert_eq!(
            __faber_clif_v1_union_is_variant(arena, std::ptr::null(), name),
            0
        );
        assert_eq!(
            __faber_clif_v1_union_is_struct(arena, boxed_variant, name),
            0
        );
        assert_eq!(
            __faber_clif_v1_union_is_struct(arena, boxed_nominal, name),
            1
        );
    }
}

#[test]
fn list_get_opt_flat_preserves_optional_and_boxes_raw_elements() {
    use crate::list::{
        __faber_clif_v1_list_get_opt_flat, __faber_clif_v1_list_new, __faber_clif_v1_list_push,
    };

    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let list = __faber_clif_v1_list_new(arena_ptr);
    let boxed = present_box(arena_ptr, Some((TAG_INT, 42)));
    unsafe {
        assert!(__faber_clif_v1_list_get_opt_flat(arena_ptr, list, 0).is_null());
        __faber_clif_v1_list_push(arena_ptr, list, TAG_OPT, boxed as i64);
        __faber_clif_v1_list_push(arena_ptr, list, TAG_INT, 42);
        __faber_clif_v1_list_push(arena_ptr, list, TAG_OPT, 0);
        assert_eq!(__faber_clif_v1_list_get_opt_flat(arena_ptr, list, 0), boxed);
        let raw = __faber_clif_v1_list_get_opt_flat(arena_ptr, list, 1);
        assert_eq!(optional_cell(raw), Some((TAG_INT, 42)));
        assert!(__faber_clif_v1_list_get_opt_flat(arena_ptr, list, 2).is_null());
        assert!(__faber_clif_v1_list_get_opt_flat(arena_ptr, list, 3).is_null());
        assert!(__faber_clif_v1_list_get_opt_flat(arena_ptr, list, -1).is_null());
    }
}
