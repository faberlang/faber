//! Regression coverage for issue #236 (Epic #225):
//! distinguishes stable list-header aliases from backing-buffer pointers,
//! covers overlapping self-extend and raw cell-pointer displacement, and pins
//! the allocator-provenance boundaries required before #237 adds recycling.

use super::*;
use crate::arena::Arena;

#[test]
fn header_aliases_remain_coherent_across_repeated_backing_replacements() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let alias_a = __faber_clif_v1_list_new(arena_ptr);
    let alias_b = alias_a;
    assert_eq!(alias_a, alias_b, "aliases share the stable list header");

    let mut seen_backings = Vec::new();
    // SAFETY: `arena` outlives both header aliases and all accesses go through the header.
    unsafe {
        assert_eq!((*alias_a).items.capacity(), 0);
        for value in 0..33_i64 {
            let target = if value % 2 == 0 { alias_a } else { alias_b };
            let (tag, bits) = match value {
                0 => (TAG_INT, i64::MIN),
                1 => (TAG_U64, u64::MAX.cast_signed()),
                _ => (TAG_INT, value * 10),
            };
            __faber_clif_v1_list_push(arena_ptr, target, tag, bits);
            let current = (*alias_a).items.items;
            if seen_backings.last().copied() != Some(current) {
                seen_backings.push(current);
            }
            // Mutate an existing element through the other header alias after growth.
            if value == 4 {
                __faber_clif_v1_list_set(arena_ptr, alias_b, 2, TAG_INT, -222);
            }
            assert_eq!((*alias_a).items.items, (*alias_b).items.items);
            assert_eq!((*alias_a).items.len(), (*alias_b).items.len());
        }

        // Doubling sequence 0 -> 4 -> 8 -> 16 -> 32 -> 64 yields 5 distinct backing buffers.
        assert_eq!(seen_backings.len(), 5);
        assert_eq!((*alias_a).items.capacity(), 64);
        assert_eq!(__faber_clif_v1_list_len(arena_ptr, alias_b), 33);
        assert_eq!(__faber_clif_v1_list_tag(arena_ptr, alias_b, 0), TAG_INT);
        assert_eq!(__faber_clif_v1_list_get(arena_ptr, alias_b, 0), i64::MIN);
        assert_eq!(__faber_clif_v1_list_tag(arena_ptr, alias_a, 1), TAG_U64);
        assert_eq!(
            __faber_clif_v1_list_get(arena_ptr, alias_a, 1),
            u64::MAX.cast_signed()
        );
        assert_eq!(__faber_clif_v1_list_get(arena_ptr, alias_a, 2), -222);
        assert_eq!(__faber_clif_v1_list_get(arena_ptr, alias_b, 32), 320);
        assert_eq!((*alias_a).wide_storage.capacity(), 0);
        assert_eq!((*alias_a).wide_storage.len(), 0);
    }
}

#[test]
fn self_extend_snapshots_before_reserve_across_multiple_growths() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let list = __faber_clif_v1_list_new(arena_ptr);
    // SAFETY: `arena` and `list` remain live throughout; self-extend aliases header only.
    unsafe {
        for value in 0..5_i64 {
            __faber_clif_v1_list_push(arena_ptr, list, TAG_INT, value);
        }
        let initial_backing = (*list).items.items;
        // 5 -> 10 -> 20 -> 40 crosses capacity doublings 8 -> 16 -> 32 -> 64.
        for _ in 0..3 {
            __faber_clif_v1_list_extend(arena_ptr, list, list);
        }
        let final_backing = (*list).items.items;
        assert_ne!(initial_backing, final_backing);
        assert_eq!(__faber_clif_v1_list_len(arena_ptr, list), 40);
        for index in 0..40_i64 {
            assert_eq!(__faber_clif_v1_list_tag(arena_ptr, list, index), TAG_INT);
            assert_eq!(__faber_clif_v1_list_get(arena_ptr, list, index), index % 5);
        }
    }
}

#[test]
fn raw_cell_pointer_points_into_displaced_buffer_after_growth() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let list = __faber_clif_v1_list_new(arena_ptr);
    // SAFETY: raw cell pointer is inspected as an address only after growth; never dereferenced
    // after reserve.
    unsafe {
        __faber_clif_v1_list_push(arena_ptr, list, TAG_INT, 100);
        let old_backing = (*list).items.items;
        let old_cap = (*list).items.capacity();
        let raw_cell = __faber_clif_v1_list_i64_cell(arena_ptr, list, 0);
        assert_eq!(raw_cell, &raw mut (*old_backing).1);

        for value in 1..=old_cap as i64 {
            __faber_clif_v1_list_push(arena_ptr, list, TAG_INT, 100 + value);
        }
        let new_backing = (*list).items.items;
        assert_ne!(old_backing, new_backing);

        let old_start = old_backing as usize;
        let old_end = old_start + old_cap * std::mem::size_of::<(i32, i64)>();
        assert!(
            (old_start..old_end).contains(&(raw_cell as usize)),
            "raw backing pointer stays inside the displaced pre-growth buffer"
        );
        let reacquired = __faber_clif_v1_list_i64_cell(arena_ptr, list, 0);
        assert_ne!(raw_cell, reacquired);
        assert_eq!(*reacquired, 100);
    }
}

#[test]
fn byte_view_tracks_header_not_backing_pointer() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let source = list_new_from(arena_ptr, &[(TAG_BITS, 10), (TAG_BITS, 20), (TAG_BITS, 30)]);
    // SAFETY: `ByteView` stores the list header pointer. Growth violates its immutability
    // contract in production (so viewed lists are excluded from recycling), and this test
    // verifies only that the descriptor itself holds the header rather than `items`.
    unsafe {
        let view = __faber_clif_v1_byte_view(arena_ptr, source, 1, 2);
        assert!(!view.is_null());
        assert_eq!((*view).source, source.cast_const().cast::<u8>());
        assert_ne!(
            (*view).source,
            (*source).items.items.cast_const().cast::<u8>()
        );
    }
}

#[test]
fn non_power_of_two_and_wide_lists_mark_excluded_provenance_shapes() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    // Exact-sized non-power-of-two allocation from `list_new_from` (3 * 16 = 48 B, align 8):
    // must never be bucketed into a 64 B power-of-two free list without exact provenance.
    let exact = list_new_from(arena_ptr, &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)]);
    // SAFETY: `arena` and `exact` remain live for this test.
    unsafe {
        assert_eq!((*exact).items.capacity(), 3);
        assert!(!(*exact).items.capacity().is_power_of_two());
        assert_eq!((*exact).wide_storage.capacity(), 0);
    }

    // Wide list carries non-empty `wide_storage` and must be excluded from integer recycling.
    let wide_list = __faber_clif_v1_list_new_wide(arena_ptr, 4, 5);
    let mut wide_slot = [0_u64; 5];
    // SAFETY: `wide_slot` holds a 256-bit wide value; both allocations stay live.
    unsafe {
        crate::wide_limbs::__faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            wide_slot.as_mut_ptr().cast(),
            77,
            256,
            0,
            0,
        );
        __faber_clif_v1_list_push_wide(
            arena_ptr,
            wide_list,
            TAG_WIDE_INT,
            wide_slot.as_ptr().cast(),
            256,
        );
        assert!((*wide_list).wide_storage.capacity() > 0);
        assert!((*wide_list).wide_storage.len() > 0);
        assert_eq!(
            __faber_clif_v1_list_tag(arena_ptr, wide_list, 0),
            TAG_WIDE_INT
        );
    }
}

#[test]
fn cross_arena_growth_copies_cleanly_while_requiring_provenance_check() {
    let arena_a = Arena::new();
    let arena_b = Arena::new();
    let ptr_a = std::ptr::from_ref(&arena_a);
    let ptr_b = std::ptr::from_ref(&arena_b);

    let list = __faber_clif_v1_list_new(ptr_a);
    // SAFETY: both arenas outlive `list`; values are copied out before `arena_a` drops.
    unsafe {
        for value in 0..4_i64 {
            __faber_clif_v1_list_push(ptr_a, list, TAG_INT, value * 3);
        }
        let backing_a = (*list).items.items;
        // Fifth push grows `list` using `arena_b`. In #237, `arena_b` must NOT reclaim
        // `backing_a` because it belongs to `arena_a`.
        __faber_clif_v1_list_push(ptr_b, list, TAG_INT, 12);
        let backing_b = (*list).items.items;
        assert_ne!(backing_a, backing_b);
        assert_eq!(__faber_clif_v1_list_len(ptr_b, list), 5);
        for index in 0..5_i64 {
            assert_eq!(__faber_clif_v1_list_get(ptr_b, list, index), index * 3);
        }
    }
}
