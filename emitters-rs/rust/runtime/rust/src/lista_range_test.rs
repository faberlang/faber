use super::{
    LENGTH_OUT_OF_RANGE, PUSH_PAST_MAXIMUM, REMOVE_BELOW_MINIMUM, checked, push, remove_first,
    remove_last,
};

#[test]
fn push_stops_at_the_maximum_and_leaves_the_list_unchanged() {
    let mut items = vec![10, 20];
    assert_eq!(push(&mut items, 30, 4), Ok(()));
    assert_eq!(push(&mut items, 40, 4), Ok(()));
    assert_eq!(push(&mut items, 50, 4), Err(PUSH_PAST_MAXIMUM));
    assert_eq!(items, vec![10, 20, 30, 40]);
}

#[test]
fn removal_stops_at_the_minimum_and_leaves_the_list_unchanged() {
    let mut items = vec![10, 20, 30, 40];
    assert_eq!(remove_last(&mut items, 2), Ok(40));
    assert_eq!(remove_first(&mut items, 2), Ok(10));
    assert_eq!(items, vec![20, 30]);
    assert_eq!(remove_first(&mut items, 2), Err(REMOVE_BELOW_MINIMUM));
    assert_eq!(remove_last(&mut items, 2), Err(REMOVE_BELOW_MINIMUM));
    assert_eq!(items, vec![20, 30]);
}

#[test]
fn a_minimum_of_zero_still_refuses_an_empty_list() {
    let mut items: Vec<i64> = Vec::new();
    assert_eq!(remove_first(&mut items, 0), Err(REMOVE_BELOW_MINIMUM));
    assert_eq!(remove_last(&mut items, 0), Err(REMOVE_BELOW_MINIMUM));
}

#[test]
fn checked_accepts_the_inclusive_range_and_rejects_outside_it() {
    assert_eq!(checked(&[1, 2], 2, Some(5)), Ok(vec![1, 2]));
    assert_eq!(
        checked(&[1, 2, 3, 4, 5], 2, Some(5)),
        Ok(vec![1, 2, 3, 4, 5])
    );
    assert_eq!(checked(&[1], 2, Some(5)), Err(LENGTH_OUT_OF_RANGE));
    assert_eq!(
        checked(&[1, 2, 3, 4, 5, 6], 2, Some(5)),
        Err(LENGTH_OUT_OF_RANGE)
    );
}

#[test]
fn checked_with_no_maximum_only_enforces_the_minimum() {
    assert_eq!(checked::<i64>(&[], 1, None), Err(LENGTH_OUT_OF_RANGE));
    assert_eq!(
        checked(&[7; 100], 1, None).map(|items| items.len()),
        Ok(100)
    );
}
