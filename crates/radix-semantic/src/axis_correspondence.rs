//! Pre-specialization axis correspondence, independent of tensor lowering.
//!
//! Callers supply resolved size identities rather than names: index parameters in the
//! type arena alone do not carry a `DefId`. The returned map owns only axis indices, so
//! later substitution of size values cannot change it.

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisPermutationError {
    /// Ranks differ, or an explicit map is not a bijection.
    InvalidPermutation,
    /// An axis index lies outside the rank.
    InvalidAxis,
    /// The known axes cannot be matched.
    Unmatched,
    /// Several moving axes have the same remaining identity or extent.
    Ambiguous,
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
                return Err(AxisPermutationError::Ambiguous);
            }
        }
        return Err(AxisPermutationError::Unmatched);
    }
    AxisPermutation::new(result.into_iter().map(Option::unwrap).collect())
}
