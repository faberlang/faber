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
        // Fifth push grows `list` using `arena_b`. `arena_b` must NOT reclaim
        // `backing_a` because it belongs to `arena_a`.
        let before_b = arena_b.alloc_stats();
        __faber_clif_v1_list_push(ptr_b, list, TAG_INT, 12);
        let delta_b = arena_b.alloc_stats().delta_since(before_b);
        let backing_b = (*list).items.items;
        assert_ne!(backing_a, backing_b);
        assert_eq!(delta_b.list_buf_recycled_count, 0);
        assert_eq!(delta_b.list_buf_reused_count, 0);
        assert_eq!(delta_b.list_buf_live_count, 0);
        assert_eq!(delta_b.buf_superseded_bytes, 4 * 16);
        assert_eq!(arena_a.alloc_stats().list_buf_recycled_count, 0);
        assert_eq!(__faber_clif_v1_list_len(ptr_b, list), 5);
        for index in 0..5_i64 {
            assert_eq!(__faber_clif_v1_list_get(ptr_b, list, index), index * 3);
        }
    }
}

#[test]
fn repeated_eligible_lists_reuse_exact_displaced_buffers_and_retain_final() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);

    let first = __faber_clif_v1_list_new(ptr);
    let mut first_backings = Vec::new();
    // SAFETY: `arena` outlives all lists created below.
    unsafe {
        for value in 0..1024_i64 {
            let (tag, bits) = if value % 2 == 0 {
                (TAG_INT, value - 512)
            } else {
                (
                    TAG_U64,
                    u64::MAX.cast_signed() - value.cast_unsigned().cast_signed(),
                )
            };
            __faber_clif_v1_list_push(ptr, first, tag, bits);
            let cur = (*first).items.items;
            if first_backings.last().copied() != Some(cur) {
                first_backings.push(cur);
            }
        }
        assert_eq!(first_backings.len(), 9);
        let first_stats = arena.alloc_stats();
        assert_eq!(first_stats.list_buf_recycled_count, 8);
        assert_eq!(first_stats.list_buf_recycled_bytes, 1020 * 16);
        assert_eq!(first_stats.list_buf_reused_count, 0);
        assert_eq!(first_stats.list_buf_live_count, 1);
        assert_eq!(first_stats.list_buf_live_bytes, 1024 * 16);

        // Second list must receive the exact same 8 displaced pointers (4..512),
        // but a distinct final 1024-cell buffer.
        let second = __faber_clif_v1_list_new(ptr);
        let mut second_backings = Vec::new();
        for value in 0..1024_i64 {
            __faber_clif_v1_list_push(ptr, second, TAG_INT, value * 7);
            let cur = (*second).items.items;
            if second_backings.last().copied() != Some(cur) {
                second_backings.push(cur);
            }
        }
        assert_eq!(second_backings.len(), 9);
        assert_eq!(&second_backings[..8], &first_backings[..8]);
        assert_ne!(second_backings[8], first_backings[8]);

        let after_second = arena.alloc_stats().delta_since(first_stats);
        assert_eq!(after_second.allocations, 2); // header + new final 1024-cell buffer only
        assert_eq!(after_second.list_buf_recycled_count, 8);
        assert_eq!(after_second.list_buf_reused_count, 8);
        assert_eq!(after_second.list_buf_reused_bytes, 1020 * 16);
        assert_eq!(after_second.list_buf_live_count, 1);
        assert_eq!(after_second.list_buf_live_bytes, 1024 * 16);
        assert_eq!(after_second.buf_superseded_bytes, 0);

        // First list's final retained values remain completely intact.
        for index in 0..1024_i64 {
            let expected = if index % 2 == 0 {
                (TAG_INT, index - 512)
            } else {
                (
                    TAG_U64,
                    u64::MAX.cast_signed() - index.cast_unsigned().cast_signed(),
                )
            };
            assert_eq!(__faber_clif_v1_list_tag(ptr, first, index), expected.0);
            assert_eq!(__faber_clif_v1_list_get(ptr, first, index), expected.1);
            assert_eq!(__faber_clif_v1_list_get(ptr, second, index), index * 7);
        }
    }
}

#[test]
fn eligible_self_extend_recycles_displaced_buffers_without_aliasing() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    let list = __faber_clif_v1_list_new(ptr);
    // SAFETY: `arena` and `list` remain live throughout.
    unsafe {
        for value in 0..5_i64 {
            __faber_clif_v1_list_push(ptr, list, TAG_INT, value);
        }
        // Pool-backed cap 8 now; 3 self-extends grow 8 -> 16 -> 32 -> 64.
        let before = arena.alloc_stats();
        for _ in 0..3 {
            __faber_clif_v1_list_extend(ptr, list, list);
        }
        let delta = arena.alloc_stats().delta_since(before);
        assert_eq!(delta.list_buf_recycled_count, 3);
        assert_eq!(delta.list_buf_recycled_bytes, (8 + 16 + 32) * 16);
        assert_eq!(delta.buf_superseded_bytes, 0);
        assert_eq!(__faber_clif_v1_list_len(ptr, list), 40);
        for index in 0..40_i64 {
            assert_eq!(__faber_clif_v1_list_get(ptr, list, index), index % 5);
        }
    }
}

#[test]
fn disqualified_and_excluded_paths_never_recycle_or_poison_pool() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    // SAFETY: `arena` outlives all lists and views created in this test.
    unsafe {
        // 1. Raw cell pointer exposure (`list_i64_cell`) disqualifies buffer.
        let tainted_cell = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, tainted_cell, TAG_INT, i);
        }
        let before = arena.alloc_stats();
        let raw = __faber_clif_v1_list_i64_cell(ptr, tainted_cell, 0);
        *raw = 42;
        __faber_clif_v1_list_push(ptr, tainted_cell, TAG_INT, 4);
        let delta = arena.alloc_stats().delta_since(before);
        assert_eq!(delta.list_buf_recycled_count, 0);
        assert_eq!(delta.buf_superseded_bytes, 4 * 16);
        assert_eq!(__faber_clif_v1_list_get(ptr, tainted_cell, 0), 42);

        // 2. `byte_view` disqualifies buffer defensively.
        let tainted_view = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, tainted_view, TAG_INT, i);
        }
        let before_view = arena.alloc_stats();
        let view = __faber_clif_v1_byte_view(ptr, tainted_view, 0, 2);
        assert!(!view.is_null());
        __faber_clif_v1_list_push(ptr, tainted_view, TAG_INT, 4);
        let delta_view = arena.alloc_stats().delta_since(before_view);
        assert_eq!(delta_view.list_buf_recycled_count, 0);
        assert_eq!(delta_view.buf_superseded_bytes, 4 * 16);

        // 3. `byte_list_view` disqualifies LIST carriers defensively.
        let tainted_carrier = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, tainted_carrier, TAG_INT, i);
        }
        let before_carrier = arena.alloc_stats();
        let _carrier = __faber_clif_v1_byte_list_view(
            ptr,
            ByteListCarrier::LIST,
            tainted_carrier.cast_const().cast(),
            0,
            2,
        );
        __faber_clif_v1_list_push(ptr, tainted_carrier, TAG_INT, 4);
        let delta_carrier = arena.alloc_stats().delta_since(before_carrier);
        assert_eq!(delta_carrier.list_buf_recycled_count, 0);
        assert_eq!(delta_carrier.buf_superseded_bytes, 4 * 16);

        // 4. Non-integer mutation (`list_set` with `TAG_BOOL`) caught by growth scan.
        let mixed = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, mixed, TAG_INT, i);
        }
        let before_mixed = arena.alloc_stats();
        __faber_clif_v1_list_set(ptr, mixed, 1, TAG_BOOL, 1);
        __faber_clif_v1_list_push(ptr, mixed, TAG_INT, 4);
        let delta_mixed = arena.alloc_stats().delta_since(before_mixed);
        assert_eq!(delta_mixed.list_buf_recycled_count, 0);
        assert_eq!(delta_mixed.buf_superseded_bytes, 4 * 16);
        assert_eq!(__faber_clif_v1_list_tag(ptr, mixed, 1), TAG_BOOL);

        // 5. Pushing a non-integer (`TAG_FLOAT`) on growth disqualifies immediately.
        let float_push = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, float_push, TAG_INT, i);
        }
        let before_float = arena.alloc_stats();
        __faber_clif_v1_list_push(ptr, float_push, TAG_FLOAT, 1.5_f64.to_bits().cast_signed());
        let delta_float = arena.alloc_stats().delta_since(before_float);
        assert_eq!(delta_float.list_buf_recycled_count, 0);
        assert_eq!(delta_float.buf_superseded_bytes, 4 * 16);

        // 6. Non-power-of-two exact-sized `list_new_from` and `list_with_capacity` never recycle.
        let exact = list_new_from(ptr, &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)]);
        let before_exact = arena.alloc_stats();
        __faber_clif_v1_list_push(ptr, exact, TAG_INT, 4);
        let delta_exact = arena.alloc_stats().delta_since(before_exact);
        assert_eq!(delta_exact.list_buf_recycled_count, 0);
        assert_eq!(delta_exact.buf_superseded_bytes, 3 * 16);

        let hinted = __faber_clif_v1_list_with_capacity(ptr, 4);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, hinted, TAG_INT, i);
        }
        let before_hinted = arena.alloc_stats();
        __faber_clif_v1_list_push(ptr, hinted, TAG_INT, 4);
        let delta_hinted = arena.alloc_stats().delta_since(before_hinted);
        assert_eq!(delta_hinted.list_buf_recycled_count, 0);
        assert_eq!(delta_hinted.buf_superseded_bytes, 4 * 16);

        // 7. Wide list with `wide_storage` is never recycled.
        let wide_list = __faber_clif_v1_list_new_wide(ptr, 4, 5);
        let mut wide_slot = [0_u64; 5];
        crate::wide_limbs::__faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            wide_slot.as_mut_ptr().cast(),
            99,
            256,
            0,
            0,
        );
        for _ in 0..4 {
            __faber_clif_v1_list_push_wide(
                ptr,
                wide_list,
                TAG_WIDE_INT,
                wide_slot.as_ptr().cast(),
                256,
            );
        }
        let before_wide = arena.alloc_stats();
        __faber_clif_v1_list_push(ptr, wide_list, TAG_INT, 1);
        let delta_wide = arena.alloc_stats().delta_since(before_wide);
        assert_eq!(delta_wide.list_buf_recycled_count, 0);
        assert_eq!(delta_wide.buf_superseded_bytes, 4 * 16);

        // 8. Pool remained completely empty through all 7 excluded paths, so an
        // eligible list sees 0 bogus reuses.
        let clean = __faber_clif_v1_list_new(ptr);
        let before_clean = arena.alloc_stats();
        for i in 0..5_i64 {
            __faber_clif_v1_list_push(ptr, clean, TAG_INT, i);
        }
        let delta_clean = arena.alloc_stats().delta_since(before_clean);
        assert_eq!(delta_clean.list_buf_reused_count, 0);
        assert_eq!(delta_clean.list_buf_recycled_count, 1);
        assert_eq!(delta_clean.list_buf_recycled_bytes, 4 * 16);
    }
}

#[test]
fn tensor_region_and_unrelated_arena_buf_owners_stay_isolated() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    // SAFETY: `arena` stays live and stationary for the allocator lifetime.
    let region_alloc = unsafe { crate::arena_region::RegionAllocator::new(ptr) };
    let mut tensor_vec: crate::arena_region::RegionVec<u64> =
        crate::arena_region::from_fn(region_alloc, 8, |i| i as u64);
    let tensor_ptr = tensor_vec.as_ptr() as usize;
    tensor_vec.clear();
    drop(tensor_vec);

    // Grow an eligible integer list across 0 -> 4 -> 8 -> 16: must NOT touch `tensor_region`.
    let before = arena.alloc_stats();
    let list = __faber_clif_v1_list_new(ptr);
    // SAFETY: `arena` and `list` remain live.
    unsafe {
        for i in 0..9_i64 {
            __faber_clif_v1_list_push(ptr, list, TAG_INT, i);
        }
        assert_ne!((*list).items.items as usize, tensor_ptr);
    }
    let after = arena.alloc_stats().delta_since(before);
    assert_eq!(after.list_buf_reused_count, 0);
    assert_eq!(after.list_buf_recycled_count, 2);
    assert_eq!(after.list_buf_recycled_bytes, (4 + 8) * 16);

    // Unrelated `ArenaBuf<u64>` growth must never enter the integer-list pool.
    let before_buf = arena.alloc_stats();
    let mut unrelated: ArenaBuf<u64> = ArenaBuf::new();
    for i in 0..9_u64 {
        unrelated.push(ptr, i);
    }
    let delta_buf = arena.alloc_stats().delta_since(before_buf);
    assert_eq!(delta_buf.list_buf_recycled_count, 0);
    assert_eq!(delta_buf.list_buf_reused_count, 0);
    assert_eq!(delta_buf.buf_superseded_bytes, (4 + 8) * size_of::<u64>());
}

#[test]
fn list_f64_and_bool_cell_exposure_disqualifies_without_recycling() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    // SAFETY: `arena` outlives both lists.
    unsafe {
        let f_list = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, f_list, TAG_FLOAT, (i as f64).to_bits().cast_signed());
        }
        let before_f = arena.alloc_stats();
        let _f_cell = __faber_clif_v1_list_f64_cell(ptr, f_list, 0);
        __faber_clif_v1_list_push(ptr, f_list, TAG_FLOAT, 4.0_f64.to_bits().cast_signed());
        let delta_f = arena.alloc_stats().delta_since(before_f);
        assert_eq!(delta_f.list_buf_recycled_count, 0);

        let b_list = __faber_clif_v1_list_new(ptr);
        for i in 0..4_i64 {
            __faber_clif_v1_list_push(ptr, b_list, TAG_BOOL, i % 2);
        }
        let before_b = arena.alloc_stats();
        let _b_cell = __faber_clif_v1_list_bool_cell(ptr, b_list, 0);
        __faber_clif_v1_list_push(ptr, b_list, TAG_BOOL, 1);
        let delta_b = arena.alloc_stats().delta_since(before_b);
        assert_eq!(delta_b.list_buf_recycled_count, 0);
    }
}
