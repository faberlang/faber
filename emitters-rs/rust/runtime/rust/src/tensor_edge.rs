//! Lazy coordinate resolution for shifted tensor views and named edge policies.
//!
//! The tensor carrier owns storage and strides. This module only describes
//! how a requested logical coordinate is displaced and resolved at an edge.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuiltinEdgePolicy {
    Clamp,
    Reflect,
    Wrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomEdgePolicyError {
    CoordinateRankMismatch,
    CoordinateArithmeticOverflow,
    CoordinateOutsidePolicyRange,
    MappedCoordinateRankMismatch,
    MappedCoordinateOutOfBounds,
}

/// The logical-coordinate state carried by a shifted tensor view. A resolved
/// policy remains a view; only its coordinate lookup changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TensorEdgeResolution<P> {
    /// A `shift` view whose out-of-range reads are optional.
    Optional,
    /// A built-in `limes` mapping.
    Builtin(BuiltinEdgePolicy),
    /// A typechecked custom policy's dispatch identity.
    Custom(P),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorEdgeDescriptor<P> {
    pub(crate) shift: Vec<i128>,
    pub(crate) resolution: TensorEdgeResolution<P>,
}

impl<P> TensorEdgeDescriptor<P> {
    /// Construct the unresolved lazy view returned by `shift`.
    #[must_use]
    pub(crate) fn shifted(shift: Vec<i128>) -> Self {
        Self {
            shift,
            resolution: TensorEdgeResolution::Optional,
        }
    }

    /// Resolve an optional edge view without copying its source data. A view
    /// cannot be resolved twice or changed back to the optional state.
    #[must_use]
    pub(crate) fn limes(self, resolution: TensorEdgeResolution<P>) -> Option<Self> {
        if matches!(self.resolution, TensorEdgeResolution::Optional)
            && !matches!(resolution, TensorEdgeResolution::Optional)
        {
            Some(Self { resolution, ..self })
        } else {
            None
        }
    }
}

/// Add a shift in logical coordinate space without narrowing at integer
/// boundaries. `None` means the coordinate and shift ranks disagree or their
/// widened sum cannot be represented.
#[must_use]
pub(crate) fn shifted_coordinate(coordinate: &[i128], shift: &[i128]) -> Option<Vec<i128>> {
    if coordinate.len() != shift.len() {
        return None;
    }
    coordinate
        .iter()
        .zip(shift)
        .map(|(coordinate, shift)| coordinate.checked_add(*shift))
        .collect()
}

/// Resolve an optional shifted read. Any coordinate outside either side of
/// any axis produces no element.
#[must_use]
pub(crate) fn resolve_optional(
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
) -> Option<Vec<usize>> {
    let shifted = shifted_coordinate(coordinate, shift)?;
    in_bounds_coordinate(&shifted, extents)
}

/// Resolve a shifted coordinate through one of the explicit built-in edge
/// policies. Empty axes have no element; singleton axes always map to zero.
#[must_use]
pub(crate) fn resolve_builtin(
    policy: BuiltinEdgePolicy,
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
) -> Option<Vec<usize>> {
    let shifted = shifted_coordinate(coordinate, shift)?;
    if shifted.len() != extents.len() {
        return None;
    }
    shifted
        .iter()
        .zip(extents)
        .map(|(coordinate, extent)| map_axis(policy, *coordinate, *extent))
        .collect()
}

/// Apply a user coordinate remap, read the selected element, then apply its
/// optional value transform to the displaced coordinate and value.
pub(crate) fn resolve_custom_value<T, E, M, R, V>(
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
    remap: M,
    read: R,
    transform: V,
) -> Result<T, CustomEdgeValueError<E>>
where
    M: FnOnce(&[i64]) -> Vec<i64>,
    R: FnOnce(&[usize]) -> Result<T, E>,
    V: FnOnce(&[i64], T) -> T,
{
    let shifted = checked_shifted_coordinate(coordinate, shift, extents)
        .map_err(CustomEdgeValueError::Policy)?;
    if let Some(in_bounds) = in_bounds_coordinate(&shifted, extents) {
        return read(&in_bounds).map_err(CustomEdgeValueError::Read);
    }
    let policy_coordinate =
        checked_policy_coordinate(&shifted).map_err(CustomEdgeValueError::Policy)?;
    let mapped: Vec<i128> = remap(&policy_coordinate)
        .into_iter()
        .map(i128::from)
        .collect();
    let mapped =
        checked_mapped_coordinate(&mapped, extents).map_err(CustomEdgeValueError::Policy)?;
    read(&mapped)
        .map(|value| transform(&policy_coordinate, value))
        .map_err(CustomEdgeValueError::Read)
}

/// Failures while resolving a custom edge or reading its validated target.
/// Once `limes` resolves a custom policy, neither kind is an optional hole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomEdgeValueError<E> {
    Policy(CustomEdgePolicyError),
    Read(E),
}

fn checked_mapped_coordinate(
    coordinate: &[i128],
    extents: &[usize],
) -> Result<Vec<usize>, CustomEdgePolicyError> {
    if coordinate.len() != extents.len() {
        return Err(CustomEdgePolicyError::MappedCoordinateRankMismatch);
    }
    in_bounds_coordinate(coordinate, extents)
        .ok_or(CustomEdgePolicyError::MappedCoordinateOutOfBounds)
}

fn checked_policy_coordinate(coordinate: &[i128]) -> Result<Vec<i64>, CustomEdgePolicyError> {
    coordinate
        .iter()
        .map(|coordinate| {
            i64::try_from(*coordinate)
                .map_err(|_| CustomEdgePolicyError::CoordinateOutsidePolicyRange)
        })
        .collect()
}

fn checked_shifted_coordinate(
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
) -> Result<Vec<i128>, CustomEdgePolicyError> {
    if coordinate.len() != shift.len() || coordinate.len() != extents.len() {
        return Err(CustomEdgePolicyError::CoordinateRankMismatch);
    }
    coordinate
        .iter()
        .zip(shift)
        .map(|(coordinate, shift)| {
            coordinate
                .checked_add(*shift)
                .ok_or(CustomEdgePolicyError::CoordinateArithmeticOverflow)
        })
        .collect()
}

fn in_bounds_coordinate(coordinate: &[i128], extents: &[usize]) -> Option<Vec<usize>> {
    if coordinate.len() != extents.len() {
        return None;
    }
    coordinate
        .iter()
        .zip(extents)
        .map(|(coordinate, extent)| {
            let extent = i128::try_from(*extent).ok()?;
            if *coordinate < 0 || *coordinate >= extent {
                return None;
            }
            usize::try_from(*coordinate).ok()
        })
        .collect()
}

fn map_axis(policy: BuiltinEdgePolicy, coordinate: i128, extent: usize) -> Option<usize> {
    if extent == 0 {
        return None;
    }
    if extent == 1 {
        return Some(0);
    }
    let extent = i128::try_from(extent).ok()?;
    let mapped = match policy {
        BuiltinEdgePolicy::Clamp => coordinate.clamp(0, extent - 1),
        BuiltinEdgePolicy::Reflect => {
            // Reflect around the endpoint without duplicating it. For n > 1,
            // the period is 2*(n-1): -1 maps to 1 and n maps to n-2.
            let period = (extent - 1).checked_mul(2)?;
            let folded = coordinate.rem_euclid(period);
            if folded < extent {
                folded
            } else {
                period - folded
            }
        }
        BuiltinEdgePolicy::Wrap => coordinate.rem_euclid(extent),
    };
    usize::try_from(mapped).ok()
}

/// Magnitude bound under which a shifted coordinate is mapped in `i64`. Both
/// the displaced coordinate (`< extent`) and the displacement are held below
/// it, so their sum cannot overflow `i64` and no `i128` division is needed.
const SMALL_AXIS_LIMIT: i128 = 1 << 61;

/// A built-in `shift` displacement as an `i64`, or `None` when it is too
/// large for the allocation-free mapping (the caller then keeps the exact
/// `i128` path).
#[must_use]
pub(crate) fn small_shift(shift: i128) -> Option<i64> {
    if (-SMALL_AXIS_LIMIT..SMALL_AXIS_LIMIT).contains(&shift) {
        i64::try_from(shift).ok()
    } else {
        None
    }
}

/// An axis extent as an `i64` for the allocation-free mapping, or `None`
/// when it is too large for it.
#[must_use]
pub(crate) fn small_extent(extent: usize) -> Option<i64> {
    let extent = i128::try_from(extent).ok()?;
    if extent < SMALL_AXIS_LIMIT {
        i64::try_from(extent).ok()
    } else {
        None
    }
}

/// [`map_axis`] in `i64`, for the hot per-element and per-row paths. Same
/// mapping, no `i128` division, no allocation. The caller guarantees `extent`
/// came from [`small_extent`] and that `coordinate` is the sum of a
/// coordinate below `extent` and a [`small_shift`] displacement. An empty
/// axis has no element (`None`); a singleton axis always maps to zero.
#[must_use]
pub(crate) fn map_axis_small(
    policy: BuiltinEdgePolicy,
    coordinate: i64,
    extent: i64,
) -> Option<i64> {
    if extent <= 0 {
        return None;
    }
    if extent == 1 {
        return Some(0);
    }
    Some(match policy {
        BuiltinEdgePolicy::Clamp => coordinate.clamp(0, extent - 1),
        BuiltinEdgePolicy::Reflect => {
            // Reflect around the endpoint without duplicating it: the period
            // is 2*(n-1), so -1 maps to 1 and n maps to n-2.
            let period = (extent - 1) * 2;
            let folded = coordinate.rem_euclid(period);
            if folded < extent {
                folded
            } else {
                period - folded
            }
        }
        // A stencil step displaces by a few cells, so the coordinate is
        // almost always within one extent of the axis; take the division
        // only for larger displacements.
        BuiltinEdgePolicy::Wrap => {
            if (0..extent).contains(&coordinate) {
                coordinate
            } else if (-extent..0).contains(&coordinate) {
                coordinate + extent
            } else if (extent..extent * 2).contains(&coordinate) {
                coordinate - extent
            } else {
                coordinate.rem_euclid(extent)
            }
        }
    })
}

#[cfg(test)]
#[path = "tensor_edge_test.rs"]
mod tests;
