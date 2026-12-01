use super::*;

#[test]
fn interval_bounds_intersect_union_and_clamp_cover_edge_cases() {
    let a = IntervalBounds::new(0, 10, false);
    let b = IntervalBounds::new(5, 15, true);
    assert_eq!(a.intersect(b), Some(IntervalBounds::new(5, 10, false)));
    assert_eq!(a.union(b), Some(IntervalBounds::new(0, 15, true)));

    let disjoint = IntervalBounds::new(20, 30, true);
    assert_eq!(a.intersect(disjoint), None);
    assert_eq!(a.union(disjoint), None);

    // Adjacent exclusive/inclusive touch at endpoint 10
    let touch = IntervalBounds::new(10, 10, true);
    assert_eq!(a.intersect(touch), None);
    assert_eq!(
        IntervalBounds::new(0, 10, true).intersect(touch),
        Some(touch)
    );
    assert_eq!(a.union(touch), Some(IntervalBounds::new(0, 10, true)));

    // Empty half-open interval has no closed bounds and leaves scalar clamps unchanged
    let empty = IntervalBounds::new(4, 4, false);
    assert_eq!(empty.closed_bounds(), None);
    assert_eq!(empty.clamp_value(99), 99);
    assert_eq!(empty.clamp_to(b), None);
    assert_eq!(b.clamp_to(empty), None);

    // Descending clamp preserves descending direction and handles i64::MIN boundary
    let desc = IntervalBounds::new(10, 0, false);
    let clamped = desc.clamp_to(IntervalBounds::new(2, 8, false));
    assert_eq!(clamped, Some(IntervalBounds::new(7, 1, false)));

    let min_desc = IntervalBounds::new(5, i64::MIN, true);
    assert_eq!(
        min_desc.clamp_to(IntervalBounds::new(i64::MIN, 3, false)),
        Some(IntervalBounds::new(2, i64::MIN, true))
    );
}

#[test]
fn interval_combine_preserves_target_stride_on_clamp() {
    let arena = crate::test_arena_ptr();
    let left = list_new_from(arena, &[(TAG_INT, 0), (TAG_INT, 10), (TAG_BOOL, 0)]);
    let right = list_new_from(
        arena,
        &[(TAG_INT, 2), (TAG_INT, 8), (TAG_BOOL, 1), (TAG_INT, 2)],
    );
    let boxed = unsafe { __faber_clif_v1_interval_combine(arena, 2, left, right) };
    let present = unsafe { boxed.as_ref() }.expect("overlap is non-empty");
    assert_eq!(present.tag, TAG_LIST);
    let items = &unsafe { list_ref(present.bits as *const List) }.items;
    assert_eq!(
        items.as_slice(),
        &[(TAG_INT, 2), (TAG_INT, 8), (TAG_BOOL, 1), (TAG_INT, 2)]
    );
}

#[test]
fn interval_relation_covers_empty_mixed_descending_and_overflow_bounds() {
    // Mixed inclusive/half-open equal point sets: 1‥5 == 1…4 == {1, 2, 3, 4}
    let half_open = IntervalBounds::new(1, 5, false);
    let closed = IntervalBounds::new(1, 4, true);
    assert!(half_open.relation_signed(closed, 0)); // ⊆
    assert!(half_open.relation_signed(closed, 1)); // ⊇
    assert!(!half_open.relation_signed(closed, 2)); // ⊂
    assert!(!half_open.relation_signed(closed, 3)); // ⊃

    // Proper subset/superset
    let outer = IntervalBounds::new(0, 10, false);
    assert!(half_open.relation_signed(outer, 0));
    assert!(half_open.relation_signed(outer, 2));
    assert!(outer.relation_signed(half_open, 1));
    assert!(outer.relation_signed(half_open, 3));

    // Descending equivalence: 5‥1 == {2, 3, 4, 5} == 2…5
    let desc_excl = IntervalBounds::new(5, 1, false);
    let asc_incl = IntervalBounds::new(2, 5, true);
    assert!(desc_excl.relation_signed(asc_incl, 0));
    assert!(desc_excl.relation_signed(asc_incl, 1));
    assert!(!desc_excl.relation_signed(asc_incl, 2));
    assert!(!desc_excl.relation_signed(asc_incl, 3));

    // Empty intervals: empty ⊆ empty, !(empty ⊂ empty), empty ⊂ non-empty, !(non-empty ⊆ empty)
    let empty_a = IntervalBounds::new(0, 0, false);
    let empty_b = IntervalBounds::new(5, 5, false);
    assert!(empty_a.relation_signed(empty_b, 0));
    assert!(empty_a.relation_signed(empty_b, 1));
    assert!(!empty_a.relation_signed(empty_b, 2));
    assert!(!empty_a.relation_signed(empty_b, 3));
    assert!(empty_a.relation_signed(closed, 0));
    assert!(empty_a.relation_signed(closed, 2));
    assert!(!closed.relation_signed(empty_a, 0));
    assert!(!closed.relation_signed(empty_a, 2));

    // Signed extreme boundaries without overflow
    let full_i64 = IntervalBounds::new(i64::MIN, i64::MAX, true);
    let excl_max = IntervalBounds::new(i64::MIN, i64::MAX, false);
    let incl_max_m1 = IntervalBounds::new(i64::MIN, i64::MAX - 1, true);
    assert!(excl_max.relation_signed(incl_max_m1, 0));
    assert!(excl_max.relation_signed(incl_max_m1, 1));
    assert!(!excl_max.relation_signed(incl_max_m1, 2));
    assert!(excl_max.relation_signed(full_i64, 2));
    assert!(full_i64.relation_signed(excl_max, 3));
    let empty_min = IntervalBounds::new(i64::MIN, i64::MIN, false);
    let empty_max = IntervalBounds::new(i64::MAX, i64::MAX, false);
    assert!(empty_min.relation_signed(empty_max, 0));
    assert!(!empty_min.relation_signed(empty_max, 2));

    // Unsigned 64-bit extremes packed into i64 cells
    let u_full = IntervalBounds::new(0, u64::MAX.cast_signed(), true);
    let u_excl = IntervalBounds::new(0, u64::MAX.cast_signed(), false);
    let u_incl_m1 = IntervalBounds::new(0, (u64::MAX - 1).cast_signed(), true);
    assert!(u_excl.relation_unsigned(u_incl_m1, 0));
    assert!(u_excl.relation_unsigned(u_incl_m1, 1));
    assert!(!u_excl.relation_unsigned(u_incl_m1, 2));
    assert!(u_excl.relation_unsigned(u_full, 2));
    assert!(u_full.relation_unsigned(u_excl, 3));

    // C ABI entry point
    let arena = crate::test_arena_ptr();
    let l = list_new_from(arena, &[(TAG_INT, 1), (TAG_INT, 5), (TAG_BOOL, 0)]);
    let r = list_new_from(arena, &[(TAG_INT, 1), (TAG_INT, 4), (TAG_BOOL, 1)]);
    assert_eq!(
        unsafe { __faber_clif_v1_interval_relation(arena, 0, l, r) },
        1
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_relation(arena, 2, l, r) },
        0
    );
}
