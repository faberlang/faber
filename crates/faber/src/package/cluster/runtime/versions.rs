//! Replica arenas carry versions on byte ranges, not on their whole capacity.

use super::{HostResult, Physical, failure};
use std::ops::Range;

#[derive(Clone)]
pub(super) struct RangeVersion {
    pub(super) range: Range<u64>,
    pub(super) version: u64,
}

impl Physical {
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
    pub(super) fn set_version(&mut self, range: Range<u64>, version: u64) -> HostResult<()> {
        if range.start >= range.end || range.end > self.bytes {
            return Err(failure("replica version write is outside its allocation"));
        }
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
