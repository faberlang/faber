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
