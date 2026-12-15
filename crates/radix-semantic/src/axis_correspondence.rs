//! Pre-specialization axis correspondence, independent of tensor lowering.
//!
//! Callers supply resolved size identities rather than names: index parameters in the
//! type arena alone do not carry a `DefId`. The returned map owns only axis indices, so
//! later substitution of size values cannot change it.

use crate::index::IndexId;
use crate::{IndexExpr, Type, TypeId, TypeTable};
use radix_hir::DefId;

/// Facts known about one axis before size substitution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Axis {
    /// Resolved size declaration, when the axis is exactly a size reference.
    pub size: Option<DefId>,
    /// Evaluated static extent, when known.
    pub extent: Option<u64>,
}

/// A checked bijection, indexed by target axis and containing source axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisPermutation(Vec<usize>);

/// Failure to construct an axis correspondence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxisPermutationError {
    /// Ranks differ, or an explicit map is not a bijection.
    InvalidPermutation,
    /// An axis index lies outside the rank.
    InvalidAxis,
    /// A carrier, element type, or shape is invalid for correspondence.
    InvalidType,
    /// The known axes cannot be matched.
    Unmatched,
    /// Several moving axes have the same remaining identity or extent.
    ///
    /// `extent` is the shared static extent when the ambiguity is by extent;
    /// `None` means the axes collide by size-parameter identity instead, so
    /// the diagnostic omits its optional `{extent}` fragment.
    Ambiguous { extent: Option<String> },
}

impl AxisPermutation {
    /// Validate an explicit target-to-source map.
    pub fn new(map: Vec<usize>) -> Result<Self, AxisPermutationError> {
        let mut seen = vec![false; map.len()];
        for &axis in &map {
            if axis >= seen.len() || seen[axis] {
                return Err(AxisPermutationError::InvalidPermutation);
            }
            seen[axis] = true;
        }
        Ok(Self(map))
    }

    /// Construct a static axis swap.
    pub fn transpose(
        rank: usize,
        first: usize,
        second: usize,
    ) -> Result<Self, AxisPermutationError> {
        if first >= rank || second >= rank {
            return Err(AxisPermutationError::InvalidAxis);
        }
        let mut map: Vec<_> = (0..rank).collect();
        map.swap(first, second);
        Ok(Self(map))
    }

    /// The source axis for each target axis.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }
}

/// Resolve two tensor types using caller-resolved size declarations for each shape.
/// The callbacks are separate because identical parameter symbols can belong to
/// different scopes. Inference and runtime dimensions remain unmatched.
/// Type and index IDs must belong to `types` and aliases must be acyclic.
pub fn resolve_tensor_axis_correspondence(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
    source_size: impl Fn(IndexId) -> Option<DefId>,
    target_size: impl Fn(IndexId) -> Option<DefId>,
) -> Result<AxisPermutation, AxisPermutationError> {
    fn tensor(ty: TypeId, types: &TypeTable) -> Option<(TypeId, IndexId)> {
        let (_, ty) = types.peel_access_marker(ty);
        match types.get(ty) {
            Type::Alias(_, inner) => tensor(*inner, types),
            Type::Tensor(element, shape) => Some((*element, *shape)),
            _ => None,
        }
    }
    fn axes(
        shape: IndexId,
        types: &TypeTable,
        size: &impl Fn(IndexId) -> Option<DefId>,
    ) -> Result<Vec<Axis>, AxisPermutationError> {
        let dimensions = match types.get_index(shape) {
            IndexExpr::Tuple(dims) => dims.clone(),
            IndexExpr::Unspecified => return Err(AxisPermutationError::InvalidType),
            _ => vec![shape],
        };
        dimensions
            .into_iter()
            .map(|dim| {
                if matches!(
                    types.get_index(dim),
                    IndexExpr::Tuple(_) | IndexExpr::Unspecified
                ) {
                    return Err(AxisPermutationError::InvalidType);
                }
                let extent = radix_types::evaluate_index_dimension(dim, types)
                    .map_err(|_| AxisPermutationError::InvalidType)?;
                let identity = if matches!(types.get_index(dim), IndexExpr::Param(_)) {
                    size(dim)
                } else {
                    None
                };
                Ok(Axis {
                    size: identity,
                    extent,
                })
            })
            .collect()
    }
    let (source_element, source_shape) =
        tensor(source, types).ok_or(AxisPermutationError::InvalidType)?;
    let (target_element, target_shape) =
        tensor(target, types).ok_or(AxisPermutationError::InvalidType)?;
    if !types.equals(source_element, target_element) {
        return Err(AxisPermutationError::InvalidType);
    }
    resolve_axis_correspondence(
        &axes(source_shape, types, &source_size)?,
        &axes(target_shape, types, &target_size)?,
    )
}

/// Resolve identity first, then static extents, keeping matching axes in place.
/// Unknown axes cannot be matched by position alone. Repeated moving matches are
/// rejected rather than assigned arbitrarily.
pub fn resolve_axis_correspondence(
    source: &[Axis],
    target: &[Axis],
) -> Result<AxisPermutation, AxisPermutationError> {
    if source.len() != target.len() {
        return Err(AxisPermutationError::InvalidPermutation);
    }
    let mut result = vec![None; target.len()];
    let mut used = vec![false; source.len()];
    // Each pass first preserves same-position matches, then admits only unique pairs.
    for identity in [true, false] {
        let matches = |a: Axis, b: Axis| {
            if identity {
                a.size.is_some() && a.size == b.size
            } else {
                a.extent.is_some() && a.extent == b.extent
            }
        };
        for i in 0..target.len() {
            if result[i].is_none() && !used[i] && matches(source[i], target[i]) {
                result[i] = Some(i);
                used[i] = true;
            }
        }
        for t in 0..target.len() {
            if result[t].is_some() {
                continue;
            }
            let candidates: Vec<_> = (0..source.len())
                .filter(|&s| !used[s] && matches(source[s], target[t]))
                .collect();
            if candidates.len() == 1 {
                let s = candidates[0];
                let targets = (0..target.len())
                    .filter(|&j| result[j].is_none() && matches(source[s], target[j]))
                    .count();
                if targets == 1 {
                    result[t] = Some(s);
                    used[s] = true;
                }
            }
        }
    }
    if result.iter().any(Option::is_none) {
        for (t, axis) in target.iter().enumerate() {
            if result[t].is_some() {
                continue;
            }
            let count = source
                .iter()
                .enumerate()
                .filter(|(s, candidate)| {
                    !used[*s]
                        && ((axis.size.is_some() && axis.size == candidate.size)
                            || (axis.extent.is_some() && axis.extent == candidate.extent))
                })
                .count();
            let competing = source.iter().enumerate().any(|(s, candidate)| {
                !used[s]
                    && ((axis.size.is_some() && axis.size == candidate.size)
                        || (axis.extent.is_some() && axis.extent == candidate.extent))
                    && target
                        .iter()
                        .enumerate()
                        .filter(|(j, other)| {
                            result[*j].is_none()
                                && ((candidate.size.is_some() && candidate.size == other.size)
                                    || (candidate.extent.is_some()
                                        && candidate.extent == other.extent))
                        })
                        .count()
                        > 1
            });
            if count > 1 || competing {
                return Err(AxisPermutationError::Ambiguous {
                    extent: axis.extent.map(|value| value.to_string()),
                });
            }
        }
        return Err(AxisPermutationError::Unmatched);
    }
    AxisPermutation::new(result.into_iter().map(Option::unwrap).collect())
}
