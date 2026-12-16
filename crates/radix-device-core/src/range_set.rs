//! Sorted, disjoint half-open byte ranges: which bytes of a logical buffer a
//! partition holds current (the spanning runtime's validity ranges).

/// A set of byte ranges `[lo, hi)` in logical buffer offsets, kept sorted,
/// disjoint and non-adjacent so equal sets compare equal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RangeSet {
    ranges: Vec<(u64, u64)>,
}

impl RangeSet {
    /// The set holding exactly `[lo, hi)` (empty when `lo >= hi`).
    pub(crate) fn of(lo: u64, hi: u64) -> Self {
        let mut set = Self::default();
        set.insert(lo, hi);
        set
    }

    /// The ranges, sorted by start.
    pub(crate) fn ranges(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    /// `self ∪= [lo, hi)`.
    pub(crate) fn insert(&mut self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let (mut lo, mut hi) = (lo, hi);
        let mut merged = Vec::with_capacity(self.ranges.len() + 1);
        let mut placed = false;
        for &(a, b) in &self.ranges {
            if b < lo {
                merged.push((a, b));
            } else if hi < a {
                if !placed {
                    merged.push((lo, hi));
                    placed = true;
                }
                merged.push((a, b));
            } else {
                // Overlapping or adjacent: absorb.
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        if !placed {
            merged.push((lo, hi));
        }
        self.ranges = merged;
    }

    /// `self −= [lo, hi)`.
    pub(crate) fn remove(&mut self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let mut kept = Vec::with_capacity(self.ranges.len() + 1);
        for &(a, b) in &self.ranges {
            if b <= lo || hi <= a {
                kept.push((a, b));
                continue;
            }
            if a < lo {
                kept.push((a, lo));
            }
            if hi < b {
                kept.push((hi, b));
            }
        }
        self.ranges = kept;
    }

    /// Whether `[lo, hi)` lies wholly inside the set (an empty range always
    /// does).
    pub(crate) fn covers(&self, lo: u64, hi: u64) -> bool {
        lo >= hi || self.ranges.iter().any(|&(a, b)| a <= lo && hi <= b)
    }
}

#[cfg(test)]
#[path = "range_set_test.rs"]
mod tests;
