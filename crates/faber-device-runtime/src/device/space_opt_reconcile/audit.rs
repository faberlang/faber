//! Exact small-domain and large-domain coverage auditors (`#3108`).

use super::{DisjointRangeAuditSummary, SmallDomainAuditSummary};
use std::collections::BTreeSet;
use std::fmt;

/// Structured fail-closed error emitted by coverage reconciliation auditors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptAuditError {
    InvalidCapacity,
    InvalidRange {
        start: u64,
        end: u64,
        capacity: u64,
    },
    HoleOverlapWithScored {
        ordinal: u64,
    },
    HoleOverlapWithExcluded {
        ordinal: u64,
    },
    DuplicateScoredPosition {
        ordinal: u64,
    },
    DuplicateExcludedPosition {
        ordinal: u64,
    },
    ScoredAndExcludedOverlap {
        ordinal: u64,
    },
    MissingLegalPositions {
        missing: Vec<u64>,
    },
    UnexpectedOutOfRangePosition {
        ordinal: u64,
        capacity: u64,
    },
    OverlappingRanges {
        first: (u64, u64),
        second: (u64, u64),
    },
    CountMismatch {
        expected: u64,
        actual: u64,
    },
    DuplicateAndMissingDetected {
        duplicates: Vec<u64>,
        missing: Vec<u64>,
    },
}

impl fmt::Display for SpaceOptAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity => f.write_str("domain capacity must be positive"),
            Self::InvalidRange {
                start,
                end,
                capacity,
            } => write!(
                f,
                "invalid half-open range [{start}, {end}) for domain capacity {capacity}"
            ),
            Self::HoleOverlapWithScored { ordinal } => {
                write!(f, "static hole ordinal {ordinal} counted as scored")
            }
            Self::HoleOverlapWithExcluded { ordinal } => {
                write!(f, "static hole ordinal {ordinal} counted as excluded")
            }
            Self::DuplicateScoredPosition { ordinal } => {
                write!(f, "duplicate scored ordinal {ordinal}")
            }
            Self::DuplicateExcludedPosition { ordinal } => {
                write!(f, "duplicate excluded ordinal {ordinal}")
            }
            Self::ScoredAndExcludedOverlap { ordinal } => {
                write!(f, "ordinal {ordinal} appears in both scored and excluded")
            }
            Self::MissingLegalPositions { missing } => {
                write!(f, "missing legal ordinals: {missing:?}")
            }
            Self::UnexpectedOutOfRangePosition { ordinal, capacity } => {
                write!(
                    f,
                    "out-of-range ordinal {ordinal} for domain capacity {capacity}"
                )
            }
            Self::OverlappingRanges { first, second } => {
                write!(f, "overlapping ranges {first:?} and {second:?}")
            }
            Self::CountMismatch { expected, actual } => {
                write!(
                    f,
                    "coverage count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::DuplicateAndMissingDetected {
                duplicates,
                missing,
            } => write!(
                f,
                "duplicate ordinals {duplicates:?} and missing legal ordinals {missing:?}"
            ),
        }
    }
}

impl std::error::Error for SpaceOptAuditError {}

/// Reconcile exact original-position coverage on a small domain `[0, domain_capacity)`.
///
/// Independently enumerates `0..domain_capacity` via `legal_membership_fn` to derive
/// exact `legal_set` and `static_holes_set`, then verifies:
/// - No out-of-range ordinals (`>= domain_capacity`),
/// - No static holes counted as scored or excluded,
/// - No duplicate ordinals in `scored_positions` or `excluded_positions`,
/// - No overlap between `scored_positions` and `excluded_positions`,
/// - No missing legal positions (`legal_set \ (scored_set U excluded_set)`),
/// - Even if `scored_positions.len() + excluded_positions.len() == legal_set.len()`,
///   an injected duplicate paired with a missing position returns
///   [`SpaceOptAuditError::DuplicateAndMissingDetected`] naming both!
///
/// `seed_or_pilot_probes` and `refinement_replays` are recorded separately and
/// never added to `uniquely_scored_points`.
///
/// # Errors
///
/// Returns [`SpaceOptAuditError`] on any coverage invariant violation.
pub fn reconcile_small_domain_coverage<F>(
    domain_capacity: u64,
    mut legal_membership_fn: F,
    scored_positions: &[u64],
    excluded_positions: &[u64],
    seed_or_pilot_probes: u64,
    refinement_replays: u64,
) -> Result<SmallDomainAuditSummary, SpaceOptAuditError>
where
    F: FnMut(u64) -> bool,
{
    if domain_capacity == 0 {
        return Err(SpaceOptAuditError::InvalidCapacity);
    }

    let mut legal_set = BTreeSet::new();
    let mut static_holes_set = BTreeSet::new();
    for ord in 0..domain_capacity {
        if legal_membership_fn(ord) {
            legal_set.insert(ord);
        } else {
            static_holes_set.insert(ord);
        }
    }

    let mut scored_set = BTreeSet::new();
    let mut duplicate_scored = BTreeSet::new();
    for &ord in scored_positions {
        if ord >= domain_capacity {
            return Err(SpaceOptAuditError::UnexpectedOutOfRangePosition {
                ordinal: ord,
                capacity: domain_capacity,
            });
        }
        if static_holes_set.contains(&ord) {
            return Err(SpaceOptAuditError::HoleOverlapWithScored { ordinal: ord });
        }
        if !scored_set.insert(ord) {
            duplicate_scored.insert(ord);
        }
    }

    let mut excluded_set = BTreeSet::new();
    let mut duplicate_excluded = BTreeSet::new();
    for &ord in excluded_positions {
        if ord >= domain_capacity {
            return Err(SpaceOptAuditError::UnexpectedOutOfRangePosition {
                ordinal: ord,
                capacity: domain_capacity,
            });
        }
        if static_holes_set.contains(&ord) {
            return Err(SpaceOptAuditError::HoleOverlapWithExcluded { ordinal: ord });
        }
        if scored_set.contains(&ord) {
            return Err(SpaceOptAuditError::ScoredAndExcludedOverlap { ordinal: ord });
        }
        if !excluded_set.insert(ord) {
            duplicate_excluded.insert(ord);
        }
    }

    let missing: Vec<u64> = legal_set
        .iter()
        .copied()
        .filter(|ord| !scored_set.contains(ord) && !excluded_set.contains(ord))
        .collect();

    if (!duplicate_scored.is_empty() || !duplicate_excluded.is_empty()) && !missing.is_empty() {
        let mut duplicates: BTreeSet<u64> = duplicate_scored;
        duplicates.extend(duplicate_excluded);
        return Err(SpaceOptAuditError::DuplicateAndMissingDetected {
            duplicates: duplicates.into_iter().collect(),
            missing,
        });
    }
    if let Some(&ordinal) = duplicate_scored.iter().next() {
        return Err(SpaceOptAuditError::DuplicateScoredPosition { ordinal });
    }
    if let Some(&ordinal) = duplicate_excluded.iter().next() {
        return Err(SpaceOptAuditError::DuplicateExcludedPosition { ordinal });
    }
    if !missing.is_empty() {
        return Err(SpaceOptAuditError::MissingLegalPositions { missing });
    }

    let known_valid_count = legal_set.len() as u64;
    let static_holes = static_holes_set.len() as u64;
    let uniquely_scored_points = scored_set.len() as u64;
    let certified_exclusions = excluded_set.len() as u64;

    if uniquely_scored_points + certified_exclusions != known_valid_count {
        return Err(SpaceOptAuditError::CountMismatch {
            expected: known_valid_count,
            actual: uniquely_scored_points + certified_exclusions,
        });
    }

    Ok(SmallDomainAuditSummary {
        domain_capacity,
        known_valid_count,
        static_holes,
        uniquely_scored_points,
        certified_exclusions,
        seed_or_pilot_probes,
        refinement_replays,
    })
}

#[derive(Clone, Copy)]
enum RangeClass {
    Scored,
    Excluded,
    StaticHole,
}

fn push_validated_ranges(
    ranges: &[(u64, u64)],
    class: RangeClass,
    domain_capacity: u64,
    out: &mut Vec<(u64, u64, RangeClass)>,
) -> Result<u64, SpaceOptAuditError> {
    let mut sum = 0u64;
    for &(start, end) in ranges {
        if start >= end || end > domain_capacity {
            return Err(SpaceOptAuditError::InvalidRange {
                start,
                end,
                capacity: domain_capacity,
            });
        }
        let len = end - start;
        sum = sum
            .checked_add(len)
            .ok_or(SpaceOptAuditError::CountMismatch {
                expected: domain_capacity,
                actual: u64::MAX,
            })?;
        out.push((start, end, class));
    }
    Ok(sum)
}

/// Reconcile a large domain using disjoint half-open `[start, end)` ranges
/// without allocating full-grid position logs.
///
/// Verifies every range is non-empty (`start < end`), within `0..domain_capacity`,
/// pairwise disjoint across scored/excluded/hole classes, and partitions
/// `0..domain_capacity` cleanly with no overlaps and no gaps.
///
/// # Errors
///
/// Returns [`SpaceOptAuditError`] if any range is invalid, overlaps, leaves a
/// gap, or fails to sum to `domain_capacity`.
pub fn reconcile_disjoint_ranges(
    domain_capacity: u64,
    scored_ranges: &[(u64, u64)],
    excluded_ranges: &[(u64, u64)],
    static_hole_ranges: &[(u64, u64)],
) -> Result<DisjointRangeAuditSummary, SpaceOptAuditError> {
    if domain_capacity == 0 {
        return Err(SpaceOptAuditError::InvalidCapacity);
    }

    let total_ranges = scored_ranges.len() + excluded_ranges.len() + static_hole_ranges.len();
    let mut all = Vec::with_capacity(total_ranges);
    let uniquely_scored_points =
        push_validated_ranges(scored_ranges, RangeClass::Scored, domain_capacity, &mut all)?;
    let certified_exclusions = push_validated_ranges(
        excluded_ranges,
        RangeClass::Excluded,
        domain_capacity,
        &mut all,
    )?;
    let static_holes = push_validated_ranges(
        static_hole_ranges,
        RangeClass::StaticHole,
        domain_capacity,
        &mut all,
    )?;

    all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for pair in all.windows(2) {
        let first = pair[0];
        let second = pair[1];
        if second.0 < first.1 {
            return Err(SpaceOptAuditError::OverlappingRanges {
                first: (first.0, first.1),
                second: (second.0, second.1),
            });
        }
    }

    let mut cursor = 0u64;
    let mut covered = 0u64;
    for &(start, end, _) in &all {
        if start != cursor {
            let total_covered: u64 = all.iter().map(|r| r.1 - r.0).sum();
            return Err(SpaceOptAuditError::CountMismatch {
                expected: domain_capacity,
                actual: total_covered,
            });
        }
        covered += end - start;
        cursor = end;
    }

    if cursor != domain_capacity {
        return Err(SpaceOptAuditError::CountMismatch {
            expected: domain_capacity,
            actual: covered,
        });
    }

    let known_valid_count = uniquely_scored_points + certified_exclusions;
    Ok(DisjointRangeAuditSummary {
        domain_capacity,
        known_valid_count,
        static_holes,
        uniquely_scored_points,
        certified_exclusions,
        scored_range_count: scored_ranges.len(),
        excluded_range_count: excluded_ranges.len(),
        static_hole_range_count: static_hole_ranges.len(),
    })
}
