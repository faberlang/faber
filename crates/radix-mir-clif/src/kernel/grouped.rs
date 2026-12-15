//! Bucket accumulators for a native grouped grid reduction.
//!
//! A grouped reduction folds every term into the bucket its keys name. The fold law is the
//! interpreter's (`radix-mir-interpreter/src/filum_grid.rs`): a float `sum` bucket is the exact sum
//! of its terms rounded once (`radix_mir::ExactF64Sum`); an integer `sum` adds with overflow
//! checks; `count` adds one per true term; `max`/`min` seed a bucket with its first term and keep
//! the earlier value on ties, a number beating NaN. Exact float sums need arbitrary-precision bins,
//! so the compiled body keeps its buckets here and calls `faber_grouped_add_f64` for float sums;
//! `IntSum`, `Count`, `IntExtremum`, and `FloatExtremum` fetch their raw bucket buffers once via
//! [`faber_grouped_slots`] and fold inline in Cranelift IR.
//!
//! The body allocates one state per reduction with [`faber_grouped_new`] and releases it with
//! [`faber_grouped_free`] on every exit, including the fault exits. Status words: `0` ok, `1`
//! failed (an integer overflow; for a read, an empty extremum bucket), `2` an invalid state or
//! bucket (a lowering bug, relayed as a fatal arithmetic fault rather than undefined behavior).
//! The JIT links these by address, so they carry no exported symbol names.

use handroll::FxHashMap;
use radix_mir::ExactF64Sum;

/// The reduction operator a state folds with.
pub(super) const OP_SUM: i32 = 0;
pub(super) const OP_COUNT: i32 = 1;
pub(super) const OP_MAX: i32 = 2;
pub(super) const OP_MIN: i32 = 3;
/// A scan's finite key domain need not be densely populated.
pub(super) const OP_SCAN_SUM: i32 = 4;

/// Status words returned to the compiled body.
const OK: i32 = 0;
const FAILED: i32 = 1;
const INVALID: i32 = 2;

/// One reduction's buckets.
pub(super) enum GroupedState {
    FloatSum(Vec<ExactF64Sum>),
    SparseFloatSum {
        count: usize,
        sums: FxHashMap<usize, ExactF64Sum>,
    },
    IntSum(Vec<i64>),
    SparseIntSum {
        count: usize,
        sums: FxHashMap<usize, i64>,
    },
    SparseUIntSum {
        count: usize,
        sums: FxHashMap<usize, u64>,
    },
    Count(Vec<i64>),
    FloatExtremum {
        max: bool,
        values: Vec<f64>,
        seen: Vec<bool>,
    },
    IntExtremum {
        max: bool,
        values: Vec<i64>,
        seen: Vec<bool>,
    },
}

/// Allocate the buckets of one reduction: `op` is an `OP_*` code, `float` selects float terms,
/// `buckets` is the bucket count. Returns null for an unknown operator, a float count, or a
/// bucket count that does not fit `usize`.
pub(super) extern "C" fn faber_grouped_new(op: i32, float: i32, buckets: i64) -> *mut GroupedState {
    let Ok(count) = usize::try_from(buckets) else {
        return std::ptr::null_mut();
    };
    if op == OP_SCAN_SUM && float == 2 {
        return Box::into_raw(Box::new(GroupedState::SparseUIntSum {
            count,
            sums: FxHashMap::default(),
        }));
    }
    let float = float != 0;
    let state = match (op, float) {
        (OP_SUM, true) => GroupedState::FloatSum(vec![ExactF64Sum::default(); count]),
        (OP_SCAN_SUM, true) => GroupedState::SparseFloatSum {
            count,
            sums: FxHashMap::default(),
        },
        (OP_SUM, false) => GroupedState::IntSum(vec![0; count]),
        (OP_SCAN_SUM, false) => GroupedState::SparseIntSum {
            count,
            sums: FxHashMap::default(),
        },
        (OP_COUNT, false) => GroupedState::Count(vec![0; count]),
        (OP_MAX | OP_MIN, true) => GroupedState::FloatExtremum {
            max: op == OP_MAX,
            values: vec![0.0; count],
            seen: vec![false; count],
        },
        (OP_MAX | OP_MIN, false) => GroupedState::IntExtremum {
            max: op == OP_MAX,
            values: vec![0; count],
            seen: vec![false; count],
        },
        _ => return std::ptr::null_mut(),
    };
    Box::into_raw(Box::new(state))
}

/// Release a state; null is ignored, so every exit may call it.
///
/// # Safety
///
/// `state` is null or a pointer [`faber_grouped_new`] returned and no other call freed.
pub(super) unsafe extern "C" fn faber_grouped_free(state: *mut GroupedState) {
    if !state.is_null() {
        // SAFETY: the caller passes a live pointer from `faber_grouped_new` exactly once.
        drop(unsafe { Box::from_raw(state) });
    }
}

/// Expose the raw bucket buffers for inline folding (`IntSum`, `Count`, `IntExtremum`, and
/// `FloatExtremum`). Writes the values buffer pointer (`*mut i64` or `*mut f64` cast to
/// `*mut u8`) to `out_values`, the `seen` byte-flag pointer to `out_seen` (null for `IntSum` and
/// `Count`), and the bucket count to `out_len`. Returns `INVALID` for `FloatSum`,
/// `SparseFloatSum`, or any null pointer.
///
/// # Safety
///
/// `state` is null or a live, exclusively used pointer from [`faber_grouped_new`]; `out_values`,
/// `out_seen`, and `out_len` are null or aligned, writable pointers. The returned buffer pointers
/// remain valid until [`faber_grouped_free`], and no other `faber_grouped_*` entry may alias
/// `state` while the caller mutates those buffers.
pub(super) unsafe extern "C" fn faber_grouped_slots(
    state: *mut GroupedState,
    out_values: *mut *mut u8,
    out_seen: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if state.is_null() || out_values.is_null() || out_seen.is_null() || out_len.is_null() {
        return INVALID;
    }
    // SAFETY: `state` is non-null, live, and exclusively accessed during this call; the
    // temporary `&mut GroupedState` ends before returning, leaving only raw buffer pointers
    // with `SharedReadWrite` provenance to the backing `Vec` allocations.
    let (values_ptr, seen_ptr, len) = match unsafe { &mut *state } {
        GroupedState::IntSum(values) | GroupedState::Count(values) => (
            values.as_mut_ptr().cast::<u8>(),
            std::ptr::null_mut(),
            values.len(),
        ),
        GroupedState::IntExtremum { values, seen, .. } => {
            if values.len() != seen.len() {
                return INVALID;
            }
            (
                values.as_mut_ptr().cast::<u8>(),
                seen.as_mut_ptr().cast::<u8>(),
                values.len(),
            )
        }
        GroupedState::FloatExtremum { values, seen, .. } => {
            if values.len() != seen.len() {
                return INVALID;
            }
            (
                values.as_mut_ptr().cast::<u8>(),
                seen.as_mut_ptr().cast::<u8>(),
                values.len(),
            )
        }
        GroupedState::FloatSum(_)
        | GroupedState::SparseFloatSum { .. }
        | GroupedState::SparseIntSum { .. }
        | GroupedState::SparseUIntSum { .. } => return INVALID,
    };
    // SAFETY: `out_values`, `out_seen`, and `out_len` are checked non-null and writable.
    unsafe {
        out_values.write(values_ptr);
        out_seen.write(seen_ptr);
        out_len.write(len);
    }
    OK
}

/// Fold a float term into `bucket`.
///
/// # Safety
///
/// `state` is null or a live pointer from [`faber_grouped_new`].
pub(super) unsafe extern "C" fn faber_grouped_add_f64(
    state: *mut GroupedState,
    bucket: i64,
    value: f64,
) -> i32 {
    // SAFETY: the caller passes null or a live, exclusively used state.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return INVALID;
    };
    let Ok(bucket) = usize::try_from(bucket) else {
        return INVALID;
    };
    match state {
        GroupedState::SparseFloatSum { count, sums } if bucket < *count => sums
            .entry(bucket)
            .or_default()
            .add(value)
            .map_or(FAILED, |()| OK),
        GroupedState::FloatSum(sums) => match sums.get_mut(bucket) {
            Some(sum) => sum.add(value).map_or(FAILED, |()| OK),
            None => INVALID,
        },
        GroupedState::FloatExtremum { max, values, seen } => {
            let (Some(slot), Some(seen)) = (values.get_mut(bucket), seen.get_mut(bucket)) else {
                return INVALID;
            };
            if *seen {
                let wins = if *max { value > *slot } else { value < *slot };
                if !value.is_nan() && (slot.is_nan() || wins) {
                    *slot = value;
                }
            } else {
                *slot = value;
                *seen = true;
            }
            OK
        }
        _ => INVALID,
    }
}

/// Fold an integer term into `bucket` (for `count`, a nonzero term counts one).
///
/// # Safety
///
/// `state` is null or a live pointer from [`faber_grouped_new`].
pub(super) unsafe extern "C" fn faber_grouped_add_i64(
    state: *mut GroupedState,
    bucket: i64,
    value: i64,
) -> i32 {
    // SAFETY: the caller passes null or a live, exclusively used state.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return INVALID;
    };
    let Ok(bucket) = usize::try_from(bucket) else {
        return INVALID;
    };
    match state {
        GroupedState::SparseUIntSum { count, sums } if bucket < *count => {
            let slot = sums.entry(bucket).or_default();
            match slot.checked_add(u64::from_ne_bytes(value.to_ne_bytes())) {
                Some(sum) => {
                    *slot = sum;
                    OK
                }
                None => FAILED,
            }
        }
        GroupedState::SparseIntSum { count, sums } if bucket < *count => {
            let slot = sums.entry(bucket).or_default();
            match slot.checked_add(value) {
                Some(sum) => {
                    *slot = sum;
                    OK
                }
                None => FAILED,
            }
        }
        GroupedState::IntSum(sums) => add_checked(sums, bucket, value),
        GroupedState::Count(counts) => add_checked(counts, bucket, i64::from(value != 0)),
        GroupedState::IntExtremum { max, values, seen } => {
            let (Some(slot), Some(seen)) = (values.get_mut(bucket), seen.get_mut(bucket)) else {
                return INVALID;
            };
            if *seen {
                *slot = if *max {
                    (*slot).max(value)
                } else {
                    (*slot).min(value)
                };
            } else {
                *slot = value;
                *seen = true;
            }
            OK
        }
        _ => INVALID,
    }
}

/// Read a float bucket into `out`: `0` when it holds a value, `1` when no term reached it (the
/// body stores the reduction's identity), `2` for an invalid state or bucket. A float sum's empty
/// bucket holds zero.
///
/// # Safety
///
/// `state` is null or a live pointer from [`faber_grouped_new`]; `out` is writable.
pub(super) unsafe extern "C" fn faber_grouped_result_f64(
    state: *mut GroupedState,
    bucket: i64,
    out: *mut f64,
) -> i32 {
    // SAFETY: the caller passes null or a live state, and a writable `out`.
    let (Some(state), Some(out)) = (unsafe { state.as_ref() }, unsafe { out.as_mut() }) else {
        return INVALID;
    };
    let Ok(bucket) = usize::try_from(bucket) else {
        return INVALID;
    };
    match state {
        GroupedState::SparseFloatSum { count, sums } if bucket < *count => {
            let total = sums.get(&bucket).map_or(Some(0.0), ExactF64Sum::total);
            if let Some(total) = total {
                *out = total;
                OK
            } else {
                INVALID
            }
        }
        GroupedState::FloatSum(sums) => match sums.get(bucket).map(ExactF64Sum::total) {
            Some(Some(total)) => {
                *out = total;
                OK
            }
            _ => INVALID,
        },
        GroupedState::FloatExtremum { values, seen, .. } => {
            match (values.get(bucket), seen.get(bucket)) {
                (Some(value), Some(true)) => {
                    *out = *value;
                    OK
                }
                (Some(_), Some(false)) => FAILED,
                _ => INVALID,
            }
        }
        _ => INVALID,
    }
}

/// Read an integer bucket into `out`, with the statuses of [`faber_grouped_result_f64`]. A sum's
/// or count's empty bucket holds zero.
///
/// # Safety
///
/// `state` is null or a live pointer from [`faber_grouped_new`]; `out` is writable.
pub(super) unsafe extern "C" fn faber_grouped_result_i64(
    state: *mut GroupedState,
    bucket: i64,
    out: *mut i64,
) -> i32 {
    // SAFETY: the caller passes null or a live state, and a writable `out`.
    let (Some(state), Some(out)) = (unsafe { state.as_ref() }, unsafe { out.as_mut() }) else {
        return INVALID;
    };
    let Ok(bucket) = usize::try_from(bucket) else {
        return INVALID;
    };
    match state {
        GroupedState::SparseUIntSum { count, sums } if bucket < *count => {
            *out = i64::from_ne_bytes(sums.get(&bucket).copied().unwrap_or(0).to_ne_bytes());
            OK
        }
        GroupedState::SparseIntSum { count, sums } if bucket < *count => {
            *out = *sums.get(&bucket).unwrap_or(&0);
            OK
        }
        GroupedState::IntSum(values) | GroupedState::Count(values) => match values.get(bucket) {
            Some(value) => {
                *out = *value;
                OK
            }
            None => INVALID,
        },
        GroupedState::IntExtremum { values, seen, .. } => {
            match (values.get(bucket), seen.get(bucket)) {
                (Some(value), Some(true)) => {
                    *out = *value;
                    OK
                }
                (Some(_), Some(false)) => FAILED,
                _ => INVALID,
            }
        }
        _ => INVALID,
    }
}

/// Add `term` to one integer bucket with an overflow check.
fn add_checked(buckets: &mut [i64], bucket: usize, term: i64) -> i32 {
    let Some(slot) = buckets.get_mut(bucket) else {
        return INVALID;
    };
    match slot.checked_add(term) {
        Some(total) => {
            *slot = total;
            OK
        }
        None => FAILED,
    }
}

/// The helper entries the JIT links, by symbol name.
pub(super) fn grouped_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("faber_grouped_new", faber_grouped_new as *const u8),
        ("faber_grouped_free", faber_grouped_free as *const u8),
        ("faber_grouped_slots", faber_grouped_slots as *const u8),
        ("faber_grouped_add_f64", faber_grouped_add_f64 as *const u8),
        ("faber_grouped_add_i64", faber_grouped_add_i64 as *const u8),
        (
            "faber_grouped_result_f64",
            faber_grouped_result_f64 as *const u8,
        ),
        (
            "faber_grouped_result_i64",
            faber_grouped_result_i64 as *const u8,
        ),
    ]
}

#[cfg(test)]
#[path = "grouped_test.rs"]
mod tests;
