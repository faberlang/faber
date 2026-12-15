use super::{Instans, InstansPraecisio};
use std::cmp::Ordering;

#[test]
fn offsets_require_two_ascii_digits_per_component() {
    for text in [
        "2024-01-02T03:04:05+1:00",
        "2024-01-02T03:04:05+01:2",
        "2024-01-02T03:04:05+٠1:00",
    ] {
        assert!(Instans::from_rfc3339(text, InstansPraecisio::Secunda).is_none());
    }

    assert!(
        Instans::from_rfc3339("2024-01-02T03:04:05+01:02", InstansPraecisio::Secunda).is_some()
    );
}

#[test]
fn ord_agrees_with_eq_across_precisions() {
    let fine = Instans::from_nanos(1_703_000_000_123_456_000, InstansPraecisio::Nanosecunda);
    let coarse = Instans::from_nanos(1_703_000_000_123_999_000, InstansPraecisio::Millisecunda);

    assert_ne!(fine, coarse);
    assert_ne!(fine.cmp(&coarse), Ordering::Equal);
    assert_eq!(fine.partial_cmp(&coarse), Some(fine.cmp(&coarse)));
    assert_eq!(fine.partial_cmp_at_coarser(coarse), Some(Ordering::Equal));
    assert_eq!(fine.cmp_at_coarser(coarse), Ordering::Equal);
}

#[test]
fn ord_same_precision_orders_by_nanos() {
    let earlier = Instans::from_epoch_seconds(1, InstansPraecisio::Secunda);
    let later = Instans::from_epoch_seconds(2, InstansPraecisio::Secunda);

    assert_eq!(earlier.cmp(&later), Ordering::Less);
}

#[test]
fn equal_values_cmp_equal() {
    let instant = Instans::from_epoch_seconds(1, InstansPraecisio::Secunda);
    let copy = instant;

    assert_eq!(instant, copy);
    assert_eq!(instant.cmp(&copy), Ordering::Equal);
    assert_eq!(instant.partial_cmp(&copy), Some(Ordering::Equal));
}
