//! Pure current-byte ledger. Driver operations precede these transitions;
//! ranges are logical offsets, not allocation-relative offsets.
use crate::range_set::RangeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Residency {
    /// Logical contents revision used by the ownership planner.
    pub(super) version: u64,
    /// Bytes allocated on each partition (including halos).
    pub(super) extent: Vec<(u64, u64)>,
    /// True when `extent` is non-decreasing in both endpoints and distinct across partitions
    /// (the slab layout), allowing `O(log P)` overlap invalidation instead of `O(P)` scans.
    sorted_extents: bool,
    /// Bytes current on each partition, always contained in its extent. Fault
    /// records are tracked separately until their per-partition words combine.
    pub(super) valid: Vec<RangeSet>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FetchRefusal {
    BeyondExtent(usize),
    SourceStale,
}

impl Residency {
    pub(super) fn new(extent: Vec<(u64, u64)>) -> Self {
        let sorted_extents = extent.len() > 1
            && extent.first() != extent.last()
            && extent
                .windows(2)
                .all(|pair| pair[0].0 <= pair[1].0 && pair[0].1 <= pair[1].1);
        let valid = extent
            .iter()
            .map(|&(lo, hi)| RangeSet::of(lo, hi))
            .collect();
        Self {
            version: 0,
            extent,
            sorted_extents,
            valid,
        }
    }

    /// Advance the revision before a host slab scatter. Each successful piece
    /// is recorded separately, so partial driver failure retains its prefix.
    pub(super) fn bump_version(&mut self) -> Option<()> {
        self.version = self.version.checked_add(1)?;
        Some(())
    }

    pub(super) fn written(&mut self, writer: usize, offset: u64, len: u64) -> Option<()> {
        self.bump_version()?;
        let end = offset.saturating_add(len);
        if self.sorted_extents {
            let (w_lo, w_hi) = self.extent[writer];
            self.valid[writer].insert(offset.max(w_lo), end.min(w_hi));
            if offset < end {
                let first = self.extent.partition_point(|&(_, hi)| hi <= offset);
                for partition in first..self.valid.len() {
                    let (lo, hi) = self.extent[partition];
                    if lo >= end {
                        break;
                    }
                    if partition != writer && hi > offset {
                        self.valid[partition].remove(offset, end);
                    }
                }
            }
            return Some(());
        }
        for (partition, ranges) in self.valid.iter_mut().enumerate() {
            let (lo, hi) = self.extent[partition];
            if partition == writer {
                ranges.insert(offset.max(lo), end.min(hi));
            } else if offset < hi && end > lo {
                ranges.remove(offset, end);
            }
        }
        Some(())
    }

    /// Record a batch of disjoint per-partition writes in `O(P)` for replicas and
    /// `O(k log P)` for sorted slabs, avoiding `O(P^2)` invalidation scans.
    pub(super) fn written_batch(&mut self, writes: &[(usize, u64, u64)]) -> Option<()> {
        if writes.len() <= 1 || self.sorted_extents {
            for &(writer, offset, len) in writes {
                self.written(writer, offset, len)?;
            }
            return Some(());
        }
        let mut all_written = RangeSet::default();
        for &(_, offset, len) in writes {
            self.bump_version()?;
            let end = offset.saturating_add(len);
            if offset < end {
                all_written.insert(offset, end);
            }
        }
        for (partition, ranges) in self.valid.iter_mut().enumerate() {
            let (lo, hi) = self.extent[partition];
            for &(start, stop) in all_written.ranges() {
                if start < hi && stop > lo {
                    ranges.remove(start, stop);
                }
            }
        }
        for &(writer, offset, len) in writes {
            let (lo, hi) = self.extent[writer];
            let end = offset.saturating_add(len);
            self.valid[writer].insert(offset.max(lo), end.min(hi));
        }
        Some(())
    }

    pub(super) fn copied(&mut self, to: usize, offset: u64, len: u64) {
        let (lo, hi) = self.extent[to];
        self.valid[to].insert(offset.max(lo), offset.saturating_add(len).min(hi));
    }

    /// Plan the union of bytes missing from the non-coordinator replicas.
    /// No transfer is admissible unless every read fits and the coordinator
    /// holds every byte the union requires.
    pub(super) fn missing_from_replicas(&self, read: &RangeSet) -> Result<RangeSet, FetchRefusal> {
        let mut need = RangeSet::default();
        for (partition, valid) in self.valid.iter().enumerate().skip(1) {
            let (lo, hi) = self.extent[partition];
            if !read
                .ranges()
                .iter()
                .all(|&(from, to)| lo <= from && to <= hi)
            {
                return Err(FetchRefusal::BeyondExtent(partition));
            }
            let mut missing = read.clone();
            for &(from, to) in valid.ranges() {
                missing.remove(from, to);
            }
            for &(from, to) in missing.ranges() {
                need.insert(from, to);
            }
        }
        let source = &self.valid[0];
        if need
            .ranges()
            .iter()
            .any(|&(from, to)| !source.covers(from, to))
        {
            return Err(FetchRefusal::SourceStale);
        }
        Ok(need)
    }

    /// Plan owner reads before waiting on or reading any child. A stale owner
    /// refuses the entire read, leaving residency and all devices untouched.
    pub(super) fn slab_read_plan(
        &self,
        owned: &[(u64, u64)],
        offset: u64,
        end: u64,
        count: usize,
    ) -> Result<Vec<(usize, u64, u64)>, usize> {
        let mut chunks = Vec::new();
        for child in 0..count {
            let (own_lo, own_hi) = owned[child];
            let (from, to) = (offset.max(own_lo), end.min(own_hi));
            if from >= to {
                continue;
            }
            if !self.valid[child].covers(from, to) {
                return Err(child);
            }
            chunks.push((child, from - self.extent[child].0, to - from));
        }
        Ok(chunks)
    }

    pub(super) fn host_written(&mut self, offset: u64, len: u64) -> Option<()> {
        self.bump_version()?;
        let end = offset.saturating_add(len);
        for (ranges, &(lo, hi)) in self.valid.iter_mut().zip(&self.extent) {
            ranges.insert(offset.max(lo), end.min(hi));
        }
        Some(())
    }
}

/// One host slab scatter. Driver writes and residency updates alternate;
/// failure drops the pending piece, preserving the successfully copied prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SlabScatter {
    offset: u64,
    end: u64,
    count: usize,
    next: usize,
    pieces: u64,
}

pub(super) enum ScatterNext {
    Write {
        child: usize,
        from: u64,
        to: u64,
        local: u64,
        pending: PendingScatter,
    },
    Complete {
        pieces: u64,
    },
}

pub(super) struct PendingScatter {
    frame: SlabScatter,
    child: usize,
    from: u64,
    to: u64,
}

impl SlabScatter {
    pub(super) fn new(offset: u64, end: u64, count: usize) -> Self {
        Self {
            offset,
            end,
            count,
            next: 0,
            pieces: 0,
        }
    }

    pub(super) fn next(mut self, extents: &[(u64, u64)]) -> ScatterNext {
        while self.next < self.count {
            let child = self.next;
            self.next += 1;
            let (lo, hi) = extents[child];
            let from = self.offset.max(lo);
            let to = self.end.min(hi);
            if from < to {
                return ScatterNext::Write {
                    child,
                    from,
                    to,
                    local: from - lo,
                    pending: PendingScatter {
                        frame: self,
                        child,
                        from,
                        to,
                    },
                };
            }
        }
        ScatterNext::Complete {
            pieces: self.pieces,
        }
    }
}

impl PendingScatter {
    pub(super) fn written(mut self, residency: Option<&mut Residency>) -> SlabScatter {
        if let Some(residency) = residency {
            residency.copied(self.child, self.from, self.to - self.from);
        }
        self.frame.pieces += self.to - self.from;
        self.frame
    }
}

/// Assemble owner reads in logical order. No output is exposed until all
/// requested reads have succeeded; failure discards the pending prefix.
#[derive(Clone, Debug)]
pub(super) struct SlabGather {
    remaining: std::vec::IntoIter<(usize, u64, u64)>,
    bytes: Vec<u8>,
}

pub(super) enum GatherNext {
    Read {
        child: usize,
        local: u64,
        len: u64,
        pending: PendingGather,
    },
    Complete(Vec<u8>),
}

pub(super) struct PendingGather(SlabGather);

impl SlabGather {
    pub(super) fn new(chunks: Vec<(usize, u64, u64)>, len: u64) -> Self {
        Self {
            remaining: chunks.into_iter(),
            bytes: Vec::with_capacity(usize::try_from(len).unwrap_or(0)),
        }
    }

    pub(super) fn next(mut self) -> GatherNext {
        match self.remaining.next() {
            Some((child, local, len)) => GatherNext::Read {
                child,
                local,
                len,
                pending: PendingGather(self),
            },
            None => GatherNext::Complete(self.bytes),
        }
    }
}

impl PendingGather {
    pub(super) fn read(mut self, bytes: &[u8]) -> SlabGather {
        self.0.bytes.extend_from_slice(bytes);
        self.0
    }
}
