use super::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn power_of_two(bits: u64) -> SpaceCount {
    SpaceCount::from_magnus(Magnus::one().shl(bits).unwrap()).unwrap()
}

fn hash(value: &SpaceCount) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn space_count_boundaries_and_arithmetic() {
    let zero = SpaceCount::ZERO;
    let one = SpaceCount::ONE;
    let max = SpaceCount::from(u128::MAX);
    let wide = power_of_two(128);
    let huge = power_of_two(1024);
    let values = [&zero, &one, &max, &wide, &huge];
    let widths = [0, 1, 128, 129, 1025];
    for (value, width) in values.iter().zip(widths) {
        assert_eq!(value.bit_len(), width);
        assert_eq!(*value + &zero, **value);
        assert_eq!(*value * &one, **value);
        assert_eq!(*value * &zero, zero);
    }
    assert!(values.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(&max + &one, wide);
    assert_eq!(&power_of_two(512) * &power_of_two(512), huge);
    assert_eq!(wide.checked_sub(&one), Some(max.clone()));
    assert_eq!(zero.checked_sub(&one), None);
    assert_eq!(max.to_u128(), Some(u128::MAX));
    assert_eq!(wide.to_u128(), None);
    assert_eq!(huge.to_u128(), None);
    assert!(matches!(max.0, Repr::Small(_)));
    assert!(matches!(wide.0, Repr::Wide(_)));
}

#[test]
fn space_count_division_and_canonicalization() {
    let wide = power_of_two(128);
    let three = SpaceCount::from(3);
    let (q, r) = wide.div_rem(&three).unwrap();
    assert_eq!(&(&q * &three) + &r, wide);
    assert_eq!(r, SpaceCount::ONE);
    assert_eq!(
        wide.div_rem(&wide),
        Some((SpaceCount::ONE, SpaceCount::ZERO))
    );
    assert_eq!(
        SpaceCount::ONE.div_rem(&wide),
        Some((SpaceCount::ZERO, SpaceCount::ONE))
    );
    assert_eq!(wide.div_rem(&SpaceCount::ZERO), None);
    assert_eq!(
        SpaceCount::from(7).div_rem(&three),
        Some((SpaceCount::from(2), SpaceCount::ONE))
    );
    assert!(SpaceCount::from_magnus(Magnus::from_i64(-1)).is_none());
    let normalized = SpaceCount::from_magnus(Magnus::from_u128(u128::MAX)).unwrap();
    assert_eq!(normalized, SpaceCount::from(u128::MAX));
    assert_eq!(hash(&normalized), hash(&SpaceCount::from(u128::MAX)));
}

#[test]
fn space_count_serialization_is_exact_and_canonical() {
    for value in [
        SpaceCount::ZERO,
        SpaceCount::ONE,
        SpaceCount::from(u128::MAX),
        power_of_two(128),
        power_of_two(1024),
    ] {
        let encoded = serde_json::to_string(&value).unwrap();
        let decoded: SpaceCount = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, value);
        assert_eq!(hash(&decoded), hash(&value));
        assert_eq!(serde_json::to_string(&decoded).unwrap(), encoded);
    }
    assert!(serde_json::from_str::<SpaceCount>("\"-1\"").is_err());
    assert!(serde_json::from_str::<SpaceCount>("\"not a count\"").is_err());
}
