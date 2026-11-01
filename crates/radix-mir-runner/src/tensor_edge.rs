//! Lazy coordinate resolution for shifted tensor views and named edge policies.
//!
//! Tensor values carry descriptors from this module; `runtime.rs` applies them immediately before
//! reading a source element. Storage, strides, view-chain traversal and MIR callback invocation
//! belong to the tensor value and runtime, not to the descriptor. Custom function IDs and
//! definition IDs must refer to the same validated program and semantic context as the view.
//!
//! Coordinates and shifts use widened signed arithmetic; resolved indices are nonnegative and
//! within every supplied axis. Optional/built-in resolution returns `None` for an unavailable
//! coordinate, including rank or arithmetic failures. Custom resolution distinguishes invalid
//! policy coordinates from remap, read and transform failures, never silently turning them into
//! optional holes. These helpers do no direct I/O or source mutation; custom closures may have
//! effects, and their errors are preserved for the runtime to turn into runner diagnostics.

use radix_hir::DefId;
use radix_mir::MirFunctionId;

/// Per-axis mapping for a resolved shifted read. All policies reject an empty axis. Singleton axes
/// map to zero regardless of the requested coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuiltinEdgePolicy {
    /// Choose the nearest endpoint outside the axis.
    Clamp,
    /// Reflect with period `2 * (extent - 1)`, without duplicating endpoints.
    Reflect,
    /// Reduce modulo the extent using Euclidean remainder, including negative coordinates.
    Wrap,
}

/// Coordinate-contract violations detected before a custom policy's target can be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomEdgePolicyError {
    /// Original coordinate, shift and extents do not all have the same rank.
    CoordinateRankMismatch,
    /// Adding one shift component exceeds the widened signed coordinate range.
    CoordinateArithmeticOverflow,
    /// A displaced component cannot be passed to a policy as an `i64`.
    CoordinateOutsidePolicyRange,
    /// The remap returned a coordinate with the wrong number of axes.
    MappedCoordinateRankMismatch,
    /// At least one remapped component is outside its axis, including an empty axis.
    MappedCoordinateOutOfBounds,
}

/// Monomorphized source-policy dispatch identities carried by runner MIR. The runtime constructs an
/// empty receiver of `policy_def` and invokes the supplied functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CustomEdgePolicyId {
    /// Semantic definition of the policy receiver in the runner context.
    pub(crate) policy_def: DefId,
    /// Program-local coordinate remap function, invoked only for out-of-bounds shifted reads.
    pub(crate) remap: MirFunctionId,
    /// Optional post-read value transform; `None` preserves the selected source value.
    pub(crate) transform: Option<MirFunctionId>,
}

/// Concrete descriptor type used by runner tensor values.
pub(crate) type RunnerTensorEdgeDescriptor = TensorEdgeDescriptor<CustomEdgePolicyId>;

/// The logical-coordinate state carried by a shifted tensor view. A resolved policy remains a view;
/// only its coordinate lookup changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TensorEdgeResolution<P> {
    /// A `shift` view whose out-of-range reads are optional.
    Optional,
    /// A built-in `limes` mapping.
    Builtin(BuiltinEdgePolicy),
    /// A typechecked custom policy's dispatch identity.
    Custom(P),
}

/// Shift and resolution policy attached to one lazy edge operation, without owning its source. Rank
/// is checked at read time rather than by the descriptor constructor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorEdgeDescriptor<P> {
    /// Signed displacement per logical axis, added before edge resolution.
    pub(crate) shift: Vec<i128>,
    /// Optional holes or a resolved mapping; `limes` permits only the one-way resolution step.
    pub(crate) resolution: TensorEdgeResolution<P>,
}

impl<P> TensorEdgeDescriptor<P> {
    /// Construct the unresolved lazy view returned by `shift`, retaining all displacement values.
    /// An empty vector represents rank zero; this constructor does not check the source rank.
    #[must_use]
    pub(crate) fn shifted(shift: Vec<i128>) -> Self {
        Self {
            shift,
            resolution: TensorEdgeResolution::Optional,
        }
    }

    /// Resolve an optional edge view without copying its source data. A view cannot be resolved
    /// twice or changed back to the optional state. Returns `None` for either invalid transition,
    /// consuming the descriptor even on failure. Shift and storage are unchanged.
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

/// Add a shift in logical coordinate space without narrowing at integer boundaries. `None` means
/// ranks disagree or an `i128` addition overflows. Two empty slices produce `Some` of an empty
/// coordinate.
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

/// Resolve an optional shifted read. Any coordinate outside either side of any axis produces no
/// element. `None` also covers rank disagreement, shift overflow or an unrepresentable extent. Rank
/// zero resolves to an empty coordinate.
#[must_use]
pub(crate) fn resolve_optional(
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
) -> Option<Vec<usize>> {
    let shifted = shifted_coordinate(coordinate, shift)?;
    in_bounds_coordinate(&shifted, extents)
}

/// Resolve a shifted coordinate through one of the explicit built-in edge policies. Empty axes have
/// no element; singleton axes always map to zero. `None` also covers rank disagreement, shift
/// overflow or unrepresentable mapping arithmetic. Axes are independent; rank zero resolves to an
/// empty coordinate.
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

/// Resolve a custom edge, invoking callbacks only where their results are needed.
///
/// An in-bounds shifted coordinate calls only `read`. Otherwise `remap` receives the original
/// displaced coordinate as `i64` components, its result is checked against every extent, and
/// `transform` receives that same displaced coordinate plus the selected value. To represent no
/// value transform, supply an identity closure; the callback itself is not optional here.
///
/// # Errors
///
/// Returns a `Policy` error for rank, arithmetic, policy-argument range or remapped-bounds
/// failures. Callback errors retain their stage as `Remap`, `Read` or `Transform`. No later
/// callback runs after a failure; earlier callback effects are not rolled back. Callback panics
/// propagate.
pub(crate) fn resolve_custom_value<T, E, M, R, V>(
    coordinate: &[i128],
    shift: &[i128],
    extents: &[usize],
    remap: M,
    read: R,
    transform: V,
) -> Result<T, CustomEdgeValueError<E>>
where
    M: FnOnce(&[i64]) -> Result<Vec<i64>, E>,
    R: FnOnce(&[usize]) -> Result<T, E>,
    V: FnOnce(&[i64], T) -> Result<T, E>,
{
    let shifted = checked_shifted_coordinate(coordinate, shift, extents)
        .map_err(CustomEdgeValueError::Policy)?;
    if let Some(in_bounds) = in_bounds_coordinate(&shifted, extents) {
        return read(&in_bounds).map_err(CustomEdgeValueError::Read);
    }
    let policy_coordinate =
        checked_policy_coordinate(&shifted).map_err(CustomEdgeValueError::Policy)?;
    let remapped = remap(&policy_coordinate).map_err(CustomEdgeValueError::Remap)?;
    let mapped = checked_mapped_coordinate(
        &remapped.into_iter().map(i128::from).collect::<Vec<_>>(),
        extents,
    )
    .map_err(CustomEdgeValueError::Policy)?;
    let value = read(&mapped).map_err(CustomEdgeValueError::Read)?;
    transform(&policy_coordinate, value).map_err(CustomEdgeValueError::Transform)
}

/// Failures while resolving a custom edge or reading its validated target. Once `limes` resolves a
/// custom policy, neither kind is an optional hole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CustomEdgeValueError<E> {
    /// Input or mapped-coordinate validation failed; no optional-hole fallback applies.
    Policy(CustomEdgePolicyError),
    /// The out-of-bounds coordinate remap callback failed.
    Remap(E),
    /// Reading an in-bounds or successfully remapped coordinate failed.
    Read(E),
    /// The post-read transform callback failed; a source read has already occurred.
    Transform(E),
}

/// Require the remap's full rank and bounds before allowing any source read.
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

/// Narrow only at the policy-call boundary; widened intermediate coordinates remain valid until a
/// custom callback actually needs `i64` arguments.
fn checked_policy_coordinate(coordinate: &[i128]) -> Result<Vec<i64>, CustomEdgePolicyError> {
    coordinate
        .iter()
        .map(|coordinate| {
            i64::try_from(*coordinate)
                .map_err(|_| CustomEdgePolicyError::CoordinateOutsidePolicyRange)
        })
        .collect()
}

/// Custom-policy counterpart of `shifted_coordinate`, preserving the reason resolution failed.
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

/// Validate all axes together; `None` covers rank, extent conversion and either boundary miss.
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

/// Resolve one axis after handling empty/singleton axes, avoiding modulo by zero and the degenerate
/// reflection period. Checked arithmetic refuses unrepresentable periods.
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
            // Reflect around the endpoint without duplicating it. For n > 1, the period is 2*(n-1):
            // -1 maps to 1 and n maps to n-2.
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

#[cfg(test)]
#[path = "tensor_edge_test.rs"]
mod tensor_edge_test;
