use super::{FaberZero, IntegerMap};

#[test]
fn integer_map_preserves_duplicate_update_and_missing_key_behavior() {
    let mut map = IntegerMap::default();
    assert_eq!(map.insert(7_i64, 10), None);
    assert_eq!(map.insert(7, 20), Some(10));
    assert_eq!(map.len(), 1);
    assert_eq!(map.get(&7), Some(&20));
    assert_eq!(map.get(&8), None);
    assert_eq!(map.remove(&8), None);
    assert_eq!(map.remove(&7), Some(20));
    assert!(map.is_empty());
}

#[test]
fn clone_and_existing_key_update_preserve_iteration_and_debug_order() {
    let mut map = IntegerMap::from_iter((0_i64..64).map(|key| (key, key * 2)));
    let clone = map.clone();
    let entries = map.iter().collect::<Vec<_>>();
    assert_eq!(entries, clone.iter().collect::<Vec<_>>());
    assert_eq!(format!("{map:?}"), format!("{clone:?}"));

    let before_update = map
        .iter()
        .map(|(key, value)| (*key, *value))
        .collect::<Vec<_>>();
    assert_eq!(map.insert(31, 999), Some(62));
    let after_update = map
        .iter()
        .map(|(key, value)| (*key, *value))
        .collect::<Vec<_>>();
    assert_eq!(after_update.len(), before_update.len());
    for (before, after) in before_update.iter().zip(after_update.iter()) {
        assert_eq!(before.0, after.0);
        if before.0 == 31 {
            assert_eq!(after.1, 999);
        } else {
            assert_eq!(before, after);
        }
    }
}

#[test]
fn independent_maps_have_order_independent_content_controls() {
    let left = IntegerMap::from_iter((0_i64..32).map(|key| (key, key + 1)));
    let right = IntegerMap::from_iter((0_i64..32).rev().map(|key| (key, key + 1)));
    assert_eq!(left, right);

    let mut left_entries = left.into_iter().collect::<Vec<_>>();
    let mut right_entries = right.into_iter().collect::<Vec<_>>();
    left_entries.sort_unstable();
    right_entries.sort_unstable();
    assert_eq!(left_entries, right_entries);
}

#[test]
fn integer_map_typed_zero_is_an_empty_independent_carrier() {
    let mut zero = <IntegerMap<i64, i64> as FaberZero>::faber_zero();
    assert!(zero.is_empty());
    zero.insert(1, 2);
    assert_eq!(zero.get(&1), Some(&2));
}

#[test]
fn every_native_integer_width_supports_lookup_and_replacement() {
    macro_rules! check {
        ($ty:ty, $key:expr) => {{
            let mut map = IntegerMap::<$ty, i64>::default();
            assert_eq!(map.insert($key, 1), None);
            assert_eq!(map.insert($key, 2), Some(1));
            assert_eq!(map.get(&$key), Some(&2));
        }};
    }

    check!(i8, -8);
    check!(i16, -16);
    check!(i32, -32);
    check!(i64, i64::MIN);
    check!(i128, i128::MIN);
    check!(u8, 8);
    check!(u16, 16);
    check!(u32, 32);
    check!(u64, u64::MAX);
    check!(u128, u128::MAX);
    check!(isize, -64);
    check!(usize, 64);
}
