use super::*;
use radix_types::SpaceAxisValue as Value;

#[test]
fn space_coordinate_range_bounds_are_conservative() {
    let types = TypeTable::new();
    let range = |start, end, inclusive, step| SpaceAxisDomain::IntRange {
        start: Value::Int(start),
        end: Value::Int(end),
        inclusive,
        step,
    };
    assert_eq!(
        integer_bounds(&range(-3, 8, true, 4), &types),
        Some((-3, 5))
    );
    assert_eq!(integer_bounds(&range(1, 1, false, 1), &types), None);
    assert_eq!(integer_bounds(&range(0, 4, true, 0), &types), None);
    assert_eq!(
        integer_bounds(&range(i128::MIN, i128::MAX, true, 1), &types),
        None
    );
    assert_eq!(
        integer_bounds(&SpaceAxisDomain::Values(vec![]), &types),
        None
    );
    assert_eq!(
        integer_bounds(
            &SpaceAxisDomain::Values(vec![Value::Int(1), Value::Bool(true)]),
            &types
        ),
        None
    );
}
