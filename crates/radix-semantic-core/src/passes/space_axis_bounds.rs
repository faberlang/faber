//! Conservative integer coordinate bounds for resolved space axes.

use radix_types::{SpaceAxisDomain, TypeTable};

pub fn integer_bounds(domain: &SpaceAxisDomain, types: &TypeTable) -> Option<(i128, i128)> {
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
#[path = "space_axis_bounds_test.rs"]
mod tests;
