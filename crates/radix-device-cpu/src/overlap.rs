//! The independence check: no two different chunks of a launch may write
//! overlapping bytes of the same buffer (lanes are independent).

use crate::engine::PendingWrite;
use std::collections::BTreeMap;

/// A byte interval `[start, end)` written by `chunk`.
type Interval = (usize, usize, usize);

/// Two different chunks writing overlapping bytes of one buffer.
pub(crate) struct Overlap {
    pub(crate) buffer: u64,
    /// The first overlapping byte.
    pub(crate) start: usize,
    /// One past the last byte of the reported overlap.
    pub(crate) end: usize,
    /// The chunk whose write reached the overlap first.
    pub(crate) first_chunk: usize,
    /// The other chunk.
    pub(crate) second_chunk: usize,
}

/// The first overlap between writes of two different chunks; `None` when
/// the chunks are independent. `chunk_writes[i]` holds chunk `i`'s writes.
/// Writes of one chunk may overlap each other.
pub(crate) fn find_cross_chunk_overlap(chunk_writes: &[Vec<PendingWrite>]) -> Option<Overlap> {
    let mut by_buffer: BTreeMap<u64, Vec<Interval>> = BTreeMap::new();
    for (chunk, writes) in chunk_writes.iter().enumerate() {
        let mut own: BTreeMap<u64, Vec<(usize, usize)>> = BTreeMap::new();
        for write in writes.iter().filter(|write| !write.bytes.is_empty()) {
            own.entry(write.buffer)
                .or_default()
                .push((write.start, write.start + write.bytes.len()));
        }
        // Merge the chunk's own ranges so each chunk contributes disjoint
        // intervals; the scan below then only sees cross-chunk overlaps.
        for (buffer, mut ranges) in own {
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            for (start, end) in ranges {
                match merged.last_mut() {
                    Some(last) if start <= last.1 => last.1 = last.1.max(end),
                    _ => merged.push((start, end)),
                }
            }
            by_buffer
                .entry(buffer)
                .or_default()
                .extend(merged.into_iter().map(|(start, end)| (start, end, chunk)));
        }
    }
    for (buffer, mut intervals) in by_buffer {
        intervals.sort_unstable();
        // The interval with the greatest end so far: if the next one starts
        // before it and belongs to another chunk, they overlap. Within one
        // chunk the intervals are disjoint, so a same-chunk holder cannot
        // overlap the next interval, and then no earlier interval can either.
        let mut reach: Option<Interval> = None;
        for &(start, end, chunk) in &intervals {
            if let Some((_, held_end, held_chunk)) = reach
                && start < held_end
                && held_chunk != chunk
            {
                return Some(Overlap {
                    buffer,
                    start,
                    end: end.min(held_end),
                    first_chunk: held_chunk,
                    second_chunk: chunk,
                });
            }
            if reach.is_none_or(|(_, held_end, _)| end > held_end) {
                reach = Some((start, end, chunk));
            }
        }
    }
    None
}
