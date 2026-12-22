use faber::ListaN;

#[test]
fn iter_mut_updates_only_the_live_prefix() {
    let mut values = ListaN::<i64, 4>::try_from_vec(vec![1, 2]).unwrap();
    for value in values.iter_mut() {
        *value *= 10;
    }

    assert_eq!(values.as_slice(), &[10, 20]);
    assert_eq!(values.get(2), None);
}
