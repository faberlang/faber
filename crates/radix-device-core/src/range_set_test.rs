use super::RangeSet;

#[test]
fn insert_merges_overlapping_and_adjacent_ranges() {
    let mut set = RangeSet::of(10, 20);
    set.insert(30, 40);
    assert_eq!(set.ranges(), [(10, 20), (30, 40)]);
    set.insert(20, 30);
    assert_eq!(set.ranges(), [(10, 40)]);
    set.insert(0, 5);
    set.insert(2, 12);
    assert_eq!(set.ranges(), [(0, 40)]);
    set.insert(7, 7);
    assert_eq!(set.ranges(), [(0, 40)]);
}

#[test]
fn remove_splits_trims_and_drops_ranges() {
    let mut set = RangeSet::of(0, 100);
    set.remove(40, 60);
    assert_eq!(set.ranges(), [(0, 40), (60, 100)]);
    set.remove(30, 70);
    assert_eq!(set.ranges(), [(0, 30), (70, 100)]);
    set.remove(0, 30);
    assert_eq!(set.ranges(), [(70, 100)]);
    set.remove(0, 1000);
    assert!(set.ranges().is_empty());
    set.remove(5, 5);
    assert!(set.ranges().is_empty());
}

#[test]
fn covers_needs_one_range_to_hold_the_whole_span() {
    let mut set = RangeSet::of(0, 40);
    set.insert(60, 100);
    assert!(set.covers(10, 40));
    assert!(set.covers(60, 100));
    assert!(!set.covers(30, 70), "the gap 40..60 is not held");
    assert!(!set.covers(0, 101));
    assert!(set.covers(55, 55), "an empty span is always covered");
}

#[test]
fn equal_sets_compare_equal_whatever_the_build_order() {
    let mut a = RangeSet::of(0, 10);
    a.insert(10, 20);
    assert_eq!(a, RangeSet::of(0, 20));
    let mut b = RangeSet::of(0, 20);
    b.remove(5, 10);
    b.insert(5, 10);
    assert_eq!(a, b);
}
