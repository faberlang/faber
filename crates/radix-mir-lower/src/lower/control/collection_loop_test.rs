use super::lockstep_range_length;

#[test]
fn implied_and_explicit_lockstep_range_lengths_at_boundaries() {
    assert_eq!(lockstep_range_length(0, -3, 1, false, true), Some(0));
    assert_eq!(lockstep_range_length(0, -3, 1, true, true), Some(0));
    assert_eq!(lockstep_range_length(0, 0, 1, false, true), Some(0));
    assert_eq!(lockstep_range_length(0, 0, 1, true, true), Some(1));
    assert_eq!(lockstep_range_length(0, 5, 2, false, true), Some(3));
    assert_eq!(lockstep_range_length(0, 5, 2, true, true), Some(3));
    assert_eq!(lockstep_range_length(0, 4, 2, false, true), Some(2));
    assert_eq!(lockstep_range_length(0, 4, 2, true, true), Some(3));
    assert_eq!(lockstep_range_length(0, -3, 1, false, false), Some(3));
    assert_eq!(lockstep_range_length(10, 0, 5, true, false), Some(3));
    assert_eq!(lockstep_range_length(0, 0, 0, true, true), None);
    assert_eq!(lockstep_range_length(0, -3, -1, false, true), None);
    assert_eq!(lockstep_range_length(0, i128::from(u64::MAX), 1, false, true), Some(u64::MAX));
    assert_eq!(lockstep_range_length(0, i128::from(u64::MAX), 1, true, true), None);
    assert_eq!(lockstep_range_length(i128::MIN, i128::MAX, 1, true, false), None);
}
