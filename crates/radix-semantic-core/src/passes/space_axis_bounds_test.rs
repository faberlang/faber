use super::*;
use radix_types::{DefId, SpaceAxisValue as Value, SpaceBoundBinder, SpaceBoundExpr};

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

#[test]
fn dependent_axis_bounds_keep_fixed_envelope_and_defer_runtime_extents() {
    let types = TypeTable::new();
    let n = SpaceBoundExpr::Binder(SpaceBoundBinder::ValueParam {
        def_id: DefId(10),
        index: 0,
    });
    let fixed_envelope = DependentAxisDomain::IntRange {
        start: SpaceBoundExpr::Value(Value::Int(0)),
        end: SpaceBoundExpr::Value(Value::Int(8)),
        inclusive: false,
        step: 1,
    };
    assert_eq!(
        dependent_integer_bounds(&fixed_envelope, &types),
        Some((0, 7))
    );

    let direct_dependent = DependentAxisDomain::IntRange {
        start: SpaceBoundExpr::Value(Value::Int(0)),
        end: n.clone(),
        inclusive: false,
        step: 1,
    };
    assert_eq!(dependent_integer_bounds(&direct_dependent, &types), None);

    let zero_range = DependentAxisDomain::IntRange {
        start: SpaceBoundExpr::Value(Value::Int(0)),
        end: SpaceBoundExpr::Value(Value::Int(0)),
        inclusive: false,
        step: 1,
    };
    assert_eq!(dependent_integer_bounds(&zero_range, &types), None);

    let mixed_values = DependentAxisDomain::Values(vec![SpaceBoundExpr::Value(Value::Int(0)), n]);
    assert_eq!(dependent_integer_bounds(&mixed_values, &types), None);

    let const_values = DependentAxisDomain::Values(vec![
        SpaceBoundExpr::Value(Value::Int(2)),
        SpaceBoundExpr::Value(Value::Int(6)),
    ]);
    assert_eq!(
        dependent_integer_bounds(&const_values, &types),
        Some((2, 6))
    );
}
