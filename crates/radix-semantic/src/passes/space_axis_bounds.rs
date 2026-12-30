//! Conservative integer coordinate bounds for resolved space axes.

use radix_types::{SpaceAxisDomain, TypeTable};

pub(super) fn integer_bounds(domain: &SpaceAxisDomain, types: &TypeTable) -> Option<(i128, i128)> {
    let (lo, hi) = match domain {
        SpaceAxisDomain::Values(values) => {
            let mut values = values.iter().map(|value| value.as_i128(types));
            let first = values.next()??;
            values.try_fold((first, first), |(lo, hi), value| {
                let value = value?;
                Some((lo.min(value), hi.max(value)))
            })?
        }
        SpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => {
            let lo = start.as_i128(types)?;
            let end = end.as_i128(types)?;
            let hi = if *inclusive { end } else { end.checked_sub(1)? };
            let distance = hi.checked_sub(lo)?;
            let step = i128::from(*step);
            if distance < 0 || step == 0 {
                return None;
            }
            (
                lo,
                lo.checked_add(distance.checked_div(step)?.checked_mul(step)?)?,
            )
        }
        SpaceAxisDomain::Space(_) => return None,
    };
    (lo <= hi).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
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
}
