//! Integer interval arithmetic: intersection, union, clamping, queries, and materialization.

use std::cmp::Ordering;

use radix_runtime_contract::trap::text as trap_text;

use crate::arena::Arena;
use crate::exact_trap;
use crate::list::{List, list_new_from, list_ref};
use crate::values::{__faber_clif_v1_opt_some, Present, TAG_BOOL, TAG_INT, TAG_LIST};

/// Endpoints and inclusivity of an integer interval, independent of arena storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IntervalBounds {
    pub(crate) start: i64,
    pub(crate) end: i64,
    pub(crate) inclusive: bool,
}

impl IntervalBounds {
    pub(crate) const fn new(start: i64, end: i64, inclusive: bool) -> Self {
        Self {
            start,
            end,
            inclusive,
        }
    }

    /// Inclusive `[lo, hi]` bounds of a non-empty interval (ascending or descending).
    /// Returns `None` for an empty half-open interval (`start == end && !inclusive`).
    pub(crate) const fn closed_bounds(self) -> Option<(i64, i64)> {
        if !self.inclusive && self.start == self.end {
            return None;
        }
        let ascending = self.start <= self.end;
        let (raw_lo, raw_hi) = if ascending {
            (self.start, self.end)
        } else {
            (self.end, self.start)
        };
        let lo = if !self.inclusive && !ascending {
            raw_lo.saturating_add(1)
        } else {
            raw_lo
        };
        let hi = if !self.inclusive && ascending {
            raw_hi.saturating_sub(1)
        } else {
            raw_hi
        };
        Some((lo, hi))
    }

    /// Number of stepped elements in this interval.
    pub(crate) fn element_count(self, stride: i64) -> u128 {
        let distance = (i128::from(self.end) - i128::from(self.start)).unsigned_abs();
        let step = u128::try_from(stride).unwrap_or(1);
        if self.inclusive {
            distance / step + 1
        } else {
            distance.div_ceil(step)
        }
    }

    /// Whether `value` is a stepped member of this interval.
    pub(crate) fn contains(self, value: i64, stride: i64) -> bool {
        let in_bounds = if self.start <= self.end {
            value >= self.start
                && if self.inclusive {
                    value <= self.end
                } else {
                    value < self.end
                }
        } else {
            value <= self.start
                && if self.inclusive {
                    value >= self.end
                } else {
                    value > self.end
                }
        };
        if !in_bounds {
            return false;
        }
        let offset = i128::from(value) - i128::from(self.start);
        offset.rem_euclid(i128::from(stride)) == 0
    }

    /// Clamp a scalar integer to this interval's valid bounds; an empty interval leaves `value` unchanged.
    pub(crate) fn clamp_value(self, value: i64) -> i64 {
        let Some((lo, hi)) = self.closed_bounds() else {
            return value;
        };
        value.clamp(lo, hi)
    }

    /// Intersection of two intervals; `None` when empty or disjoint.
    pub(crate) fn intersect(self, other: Self) -> Option<Self> {
        let start = self.start.max(other.start);
        let (end, inclusive) = match self.end.cmp(&other.end) {
            Ordering::Less => (self.end, self.inclusive),
            Ordering::Greater => (other.end, other.inclusive),
            Ordering::Equal => (self.end, self.inclusive && other.inclusive),
        };
        (start < end || (inclusive && start == end)).then_some(Self::new(start, end, inclusive))
    }

    /// Union of two overlapping or adjacent intervals; `None` when disjoint.
    pub(crate) fn union(self, other: Self) -> Option<Self> {
        let (first, second) = if self.start <= other.start {
            (self, other)
        } else {
            (other, self)
        };
        if second.start > first.end {
            return None;
        }
        let (end, inclusive) = match second.end.cmp(&first.end) {
            Ordering::Greater => (second.end, second.inclusive),
            Ordering::Less => (first.end, first.inclusive),
            Ordering::Equal => (first.end, first.inclusive || second.inclusive),
        };
        Some(Self::new(first.start, end, inclusive))
    }

    /// Clamp `self` to `target`, preserving `self`'s direction and adopting `target`'s inclusivity
    /// when representable without integer overflow.
    pub(crate) fn clamp_to(self, target: Self) -> Option<Self> {
        let (a_lo, a_hi) = self.closed_bounds()?;
        let (b_lo, b_hi) = target.closed_bounds()?;
        let lo = a_lo.max(b_lo);
        let hi = a_hi.min(b_hi);
        if lo > hi {
            return None;
        }
        let ascending = self.start <= self.end;
        let (start, end, inclusive) = if ascending {
            if !target.inclusive && hi < i64::MAX {
                (lo, hi + 1, false)
            } else {
                (lo, hi, true)
            }
        } else if !target.inclusive && lo > i64::MIN {
            (hi, lo - 1, false)
        } else {
            (hi, lo, true)
        };
        Some(Self::new(start, end, inclusive))
    }

    /// Point-set inclusion on two signed unit-step integer intervals.
    ///
    /// Modes: `0` = `⊆`, `1` = `⊇`, `2` = `⊂`, `3` = `⊃`.
    pub(crate) const fn relation_signed(self, other: Self, mode: i32) -> bool {
        let (inner, outer) = if mode == 0 || mode == 2 {
            (self.closed_bounds(), other.closed_bounds())
        } else {
            (other.closed_bounds(), self.closed_bounds())
        };
        let strict = mode == 2 || mode == 3;
        closed_bounds_included_i64(inner, outer, strict)
    }

    /// Point-set inclusion on two unsigned 64-bit unit-step integer intervals
    /// whose endpoints were packed as raw 64-bit bits in `i64` cells.
    ///
    /// Modes: `0` = `⊆`, `1` = `⊇`, `2` = `⊂`, `3` = `⊃`.
    pub(crate) const fn relation_unsigned(self, other: Self, mode: i32) -> bool {
        let a = closed_bounds_u64(
            self.start.cast_unsigned(),
            self.end.cast_unsigned(),
            self.inclusive,
        );
        let b = closed_bounds_u64(
            other.start.cast_unsigned(),
            other.end.cast_unsigned(),
            other.inclusive,
        );
        let (inner, outer) = if mode == 0 || mode == 2 {
            (a, b)
        } else {
            (b, a)
        };
        let strict = mode == 2 || mode == 3;
        closed_bounds_included_u64(inner, outer, strict)
    }
}

/// Overflow-safe closed `[lo, hi]` bounds of an unsigned 64-bit unit-step interval.
/// Returns `None` for an empty half-open interval (`start == end && !inclusive`).
const fn closed_bounds_u64(start: u64, end: u64, inclusive: bool) -> Option<(u64, u64)> {
    if !inclusive && start == end {
        return None;
    }
    let ascending = start <= end;
    let (raw_lo, raw_hi) = if ascending {
        (start, end)
    } else {
        (end, start)
    };
    let lo = if !inclusive && !ascending {
        raw_lo.saturating_add(1)
    } else {
        raw_lo
    };
    let hi = if !inclusive && ascending {
        raw_hi.saturating_sub(1)
    } else {
        raw_hi
    };
    Some((lo, hi))
}

const fn closed_bounds_included_i64(
    inner: Option<(i64, i64)>,
    outer: Option<(i64, i64)>,
    strict: bool,
) -> bool {
    match (inner, outer) {
        (None, None) => !strict,
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some((i_lo, i_hi)), Some((o_lo, o_hi))) => {
            o_lo <= i_lo && i_hi <= o_hi && (!strict || o_lo < i_lo || i_hi < o_hi)
        }
    }
}

const fn closed_bounds_included_u64(
    inner: Option<(u64, u64)>,
    outer: Option<(u64, u64)>,
    strict: bool,
) -> bool {
    match (inner, outer) {
        (None, None) => !strict,
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some((i_lo, i_hi)), Some((o_lo, o_hi))) => {
            o_lo <= i_lo && i_hi <= o_hi && (!strict || o_lo < i_lo || i_hi < o_hi)
        }
    }
}

/// The `(start, end, inclusive)` of an integer interval; an optional fourth cell is its stride.
///
/// # Safety
///
/// `handle` is a live interval: a list of two integers, a flag, and optionally a positive stride.
pub(crate) unsafe fn interval_parts(handle: *const List) -> (i64, i64, bool) {
    let items = &unsafe { list_ref(handle) }.items;
    (items[0].1, items[1].1, items[2].1 != 0)
}

/// The positive stride of an integer interval, defaulting to one for an ordinary range.
///
/// # Safety
///
/// `handle` is a live interval.
pub(crate) unsafe fn interval_stride(handle: *const List) -> i64 {
    let items = &unsafe { list_ref(handle) }.items;
    match items.get(3) {
        None => 1,
        Some((TAG_INT, stride)) if stride > 0 => stride,
        Some(_) => exact_trap(trap_text::INTERVAL_STEP),
    }
}

fn interval_list_with_stride(
    arena: *const Arena,
    bounds: IntervalBounds,
    stride: Option<i64>,
) -> *mut List {
    match stride {
        Some(stride) => list_new_from(
            arena,
            &[
                (TAG_INT, bounds.start),
                (TAG_INT, bounds.end),
                (TAG_BOOL, i64::from(bounds.inclusive)),
                (TAG_INT, stride),
            ],
        ),
        None => list_new_from(
            arena,
            &[
                (TAG_INT, bounds.start),
                (TAG_INT, bounds.end),
                (TAG_BOOL, i64::from(bounds.inclusive)),
            ],
        ),
    }
}

fn interval_box(
    arena: *const Arena,
    bounds: IntervalBounds,
    stride: Option<i64>,
) -> *const Present {
    let list = interval_list_with_stride(arena, bounds, stride);
    __faber_clif_v1_opt_some(arena, TAG_LIST, list as i64)
}

/// Intersection (mode 0), union (mode 1), or range-to-range clamp (mode 2) of
/// two integer intervals, boxed as an optional; null when empty or disjoint.
///
/// # Safety
///
/// Both handles are live intervals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_combine(
    arena: *const Arena,
    mode: i32,
    left: *const List,
    right: *const List,
) -> *const Present {
    let (ls, le, li) = unsafe { interval_parts(left) };
    let (rs, re, ri) = unsafe { interval_parts(right) };
    let left_bounds = IntervalBounds::new(ls, le, li);
    let right_bounds = IntervalBounds::new(rs, re, ri);
    match mode {
        0 => left_bounds
            .intersect(right_bounds)
            .map_or(std::ptr::null(), |bounds| interval_box(arena, bounds, None)),
        2 => {
            let Some(bounds) = left_bounds.clamp_to(right_bounds) else {
                return std::ptr::null();
            };
            let stride = if unsafe { list_ref(right) }.items.len() > 3 {
                Some(unsafe { interval_stride(right) })
            } else {
                None
            };
            interval_box(arena, bounds, stride)
        }
        _ => left_bounds
            .union(right_bounds)
            .map_or(std::ptr::null(), |bounds| interval_box(arena, bounds, None)),
    }
}

/// Point-set inclusion between two unit-step integer intervals:
/// modes `0..=3` are signed (`⊆`, `⊇`, `⊂`, `⊃`); modes `4..=7` are unsigned 64-bit
/// (`⊆`, `⊇`, `⊂`, `⊃`).
///
/// # Safety
///
/// Both handles are live intervals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_relation(
    _arena: *const Arena,
    mode: i32,
    left: *const List,
    right: *const List,
) -> i8 {
    let (ls, le, li) = unsafe { interval_parts(left) };
    let (rs, re, ri) = unsafe { interval_parts(right) };
    let left_bounds = IntervalBounds::new(ls, le, li);
    let right_bounds = IntervalBounds::new(rs, re, ri);
    let result = if mode >= 4 {
        left_bounds.relation_unsigned(right_bounds, mode - 4)
    } else {
        left_bounds.relation_signed(right_bounds, mode)
    };
    i8::from(result)
}

/// Length (mode 0), membership (mode 1) or clamping (mode 2) against an
/// integer interval.
///
/// # Safety
///
/// `interval` is a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_query(
    _arena: *const Arena,
    mode: i32,
    interval: *const List,
    value: i64,
) -> i64 {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = unsafe { interval_stride(interval) };
    let bounds = IntervalBounds::new(start, end, inclusive);
    match mode {
        0 => i64::try_from(bounds.element_count(stride)).unwrap_or(i64::MAX),
        1 => i64::from(bounds.contains(value, stride)),
        _ => bounds.clamp_value(value),
    }
}

/// The integers of an interval, in order.
///
/// # Safety
///
/// `interval` is a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_materialize(
    arena: *const Arena,
    interval: *const List,
) -> *mut List {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = unsafe { interval_stride(interval) };
    let bounds = IntervalBounds::new(start, end, inclusive);
    let count = bounds.element_count(stride);
    let mut items = Vec::new();
    let ascending = start <= end;
    let mut current = start;
    for index in 0..count {
        items.push((TAG_INT, current));
        if index + 1 == count {
            break;
        }
        current = if ascending {
            current.checked_add(stride)
        } else {
            current.checked_sub(stride)
        }
        .unwrap_or_else(|| exact_trap(trap_text::INTERVAL_MATERIALIZATION_OVERFLOW));
    }
    list_new_from(arena, &items)
}

#[cfg(test)]
#[path = "interval_test.rs"]
mod interval_test;
