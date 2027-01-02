use super::*;
fn plan() -> ProducerPlan {
    ProducerPlan {
        source: String::new(),
        rows: 4,
        start_step: 2,
        max_start: 8,
        max_terms: 21,
        prefix_max: 7,
    }
}
#[test]
fn admission_checks_overflow_bounds_and_alignment() {
    let p = plan();
    assert!(admits(&p, 8, 4 * 254, -79_000_000, 79_000_000, 7));
    assert!(!admits(&p, 9, 4 * 254, 0, 1, 7));
    assert!(!admits(&p, 3, 4 * 254, 0, 1, 7));
    assert!(!admits(&p, 0, 4 * 257, 0, 1, 7));
    assert!(!admits(&p, 0, 4 * 254, i32::MIN, 0, 7));
    assert!(!admits(&p, 0, 4 * 254, 0, 1, 8));
}
#[test]
fn resources_reject_forwarded_alias_and_partial_output() {
    assert!(valid_resources([1, 2, 3], [1, 2, 3], 4, 1016, 254));
    assert!(!valid_resources([1, 2, 3], [5, 2, 3], 4, 1016, 254));
    assert!(!valid_resources([1, 2, 3], [1, 2, 3], 2, 1016, 254));
    assert!(!valid_resources([1, 2, 3], [1, 2, 3], 4, 1020, 254));
    assert!(!valid_resources([1, 2, 3], [1, 2, 3], 4, 0, u64::MAX));
}
