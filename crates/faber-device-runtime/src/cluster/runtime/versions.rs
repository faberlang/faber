//! Coordinator-side version metadata for byte ranges within a physical replica.
//!
//! `buffers.rs` initializes full coverage at version zero and updates host-written ranges;
//! `launch.rs` records completed replica writes. Offsets here are allocation-relative bytes,
//! not global logical-buffer offsets. Segments must be ordered, non-overlapping, and cover
//! the allocation; updates preserve untouched bytes and merge equal adjacent versions.
//!
//! Queries return clipped segments or require a single version for a launch binding. Invalid
//! extents and missing or mixed coverage become cluster `HostError` values through `failure`.
//! This module changes metadata only: callers own remote writes, completion ordering, and
//! version allocation. Worker-side resident-version checks live in `worker.rs`.

use super::{HostResult, Physical, failure};
use std::ops::Range;

/// One contiguous half-open byte range with a common replica version.
///
/// Used in `Physical::versions` and as an owned, clipped query result. A stored range is
/// nonempty and allocation-relative; it carries no worker identity or completion dependency.
#[derive(Clone)]
pub(super) struct RangeVersion {
    /// Allocation-relative start (inclusive) and end (exclusive), both measured in bytes.
    pub(super) range: Range<u64>,
    /// Caller-assigned data version; zero denotes the initial materialized contents.
    /// This is not a completion ID and need not match the allocation's other ranges.
    pub(super) version: u64,
}

impl Physical {
    /// Return owned segments clipped to `requested`, in increasing byte-offset order.
    ///
    /// The caller supplies allocation-relative offsets and coherent stored coverage. A valid
    /// empty request returns an empty vector; nonempty success proves continuous coverage of
    /// the requested bytes, but does not require them to share a version.
    ///
    /// # Errors
    /// Returns a cluster error for a reversed or out-of-allocation range, or if intersecting
    /// metadata is not contiguous in stored order. Coverage outside `requested` is not checked.
    pub(super) fn version_segments(&self, requested: Range<u64>) -> HostResult<Vec<RangeVersion>> {
        if requested.start > requested.end || requested.end > self.bytes {
            return Err(failure("replica version range exceeds its allocation"));
        }
        let mut result = Vec::new();
        let mut covered = requested.start;
        for segment in &self.versions {
            let start = segment.range.start.max(requested.start);
            let end = segment.range.end.min(requested.end);
            if start < end {
                // Exact adjacency also refuses overlapping/out-of-order coverage; guessing a
                // version across a hole would let the coordinator request stale resident bytes.
                if start != covered {
                    return Err(failure("replica version metadata has a gap"));
                }
                result.push(RangeVersion {
                    range: start..end,
                    version: segment.version,
                });
                covered = end;
            }
        }
        if covered != requested.end {
            return Err(failure(
                "replica version metadata does not cover the requested bytes",
            ));
        }
        Ok(result)
    }
    /// Resolve the single expected version for a nonempty replica launch binding.
    ///
    /// # Errors
    /// Propagates invalid-range and coverage errors from `version_segments`, and rejects empty
    /// or mixed-version ranges. Callers observing mixed contents must read the segments
    /// separately rather than treating the newest version as applying to the whole capacity.
    pub(super) fn version_for(&self, requested: Range<u64>) -> HostResult<u64> {
        let segments = self.version_segments(requested)?;
        let version = segments
            .first()
            .ok_or_else(|| failure("replica binding has an empty range"))?
            .version;
        if segments.iter().any(|segment| segment.version != version) {
            return Err(failure(
                "replica binding spans different byte-range versions",
            ));
        }
        Ok(version)
    }
    /// Stamp `range` with `version`, preserving all metadata outside the written bytes.
    ///
    /// The range is allocation-relative and nonempty. Given valid stored coverage, success
    /// preserves full, ordered, non-overlapping coverage and coalesces equal adjacent versions.
    /// Callers must establish that the corresponding remote write or launch completed and
    /// choose the version; this method neither checks monotonicity nor changes `Physical::after`.
    ///
    /// # Errors
    /// Rejects an empty, reversed, or out-of-allocation range before changing metadata. Existing
    /// coverage is assumed valid, not revalidated as part of the update.
    pub(super) fn set_version(&mut self, range: Range<u64>, version: u64) -> HostResult<()> {
        if range.start >= range.end || range.end > self.bytes {
            return Err(failure("replica version write is outside its allocation"));
        }
        // Preserve the old prefix/suffix: only an active record may have been written in a
        // much larger replica arena, so advancing the whole arena would mislabel its tail.
        let mut next = Vec::new();
        for old in self.versions.drain(..) {
            if old.range.end <= range.start || old.range.start >= range.end {
                next.push(old);
                continue;
            }
            if old.range.start < range.start {
                next.push(RangeVersion {
                    range: old.range.start..range.start,
                    version: old.version,
                });
            }
            if old.range.end > range.end {
                next.push(RangeVersion {
                    range: range.end..old.range.end,
                    version: old.version,
                });
            }
        }
        next.push(RangeVersion { range, version });
        next.sort_by_key(|segment| segment.range.start);
        for segment in next {
            if let Some(last) = self.versions.last_mut()
                && last.range.end == segment.range.start
                && last.version == segment.version
            {
                last.range.end = segment.range.end;
                continue;
            }
            self.versions.push(segment);
        }
        Ok(())
    }
}
