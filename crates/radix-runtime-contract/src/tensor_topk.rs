//! Pure host tensor top-k selection contract and layout math.
//!
//! Implements the settled comparison and exclusion law shared by the CLIF host
//! runtime (`runtime/clif`), the JIT device bridge (`crates/faber`), and the
//! MIR interpreter:
//! - Numeric values outrank NaNs in both directions.
//! - Two numeric values compare by the requested direction (`descending` vs ascending).
//! - Equal numeric values (including `-0.0` vs `+0.0`) favor the lower axis-local index.
//! - Two NaNs favor the lower axis-local index.
//! - Zero `k` or zero output volume produces an empty shaped result without reading any input elements.

/// Comparison key extracted from a supported ordered real numeric tensor cell.
///
/// Signed and unsigned integers keep exact 64-bit integer ordering (never widened
/// through lossy binary64), while IEEE floats preserve NaN and signed-zero semantics.
#[derive(Clone, Copy, Debug)]
pub enum TopkKey {
    /// IEEE binary32 (also lossless widening target for `f16` / `bf16`).
    F32(f32),
    /// IEEE binary64.
    F64(f64),
    /// Exact signed integer (lossless widening target for `i8`/`i16`/`i32`/`i64`).
    I64(i64),
    /// Exact unsigned integer (lossless widening target for `u8`/`u16`/`u32`/`u64`).
    U64(u64),
}

/// Logical row-major layout of a tensor top-k selection along one axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopkLayout {
    /// Product of dimensions strictly before `axis`.
    pub outer: usize,
    /// Extent of the selected axis (`N`).
    pub axis_len: usize,
    /// Product of dimensions strictly after `axis`.
    pub inner: usize,
    /// Number of selected elements per slice (`K`, `0 <= K <= N`).
    pub k: usize,
    /// Logical shape of both output tensors (`values` and `indices`).
    pub output_shape: Vec<i64>,
    /// Total logical element count of the input tensor.
    pub input_len: usize,
    /// Total logical element count of each output tensor.
    pub output_len: usize,
}

/// Errors produced when validating runtime shape/axis/k parameters for tensor top-k.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopkLayoutError {
    /// Receiver shape has rank zero or a negative dimension.
    InvalidShape,
    /// `axis` is negative or `>= rank`.
    AxisOutOfRange,
    /// `k` is negative or greater than the selected extent `N`.
    KOutOfRange,
    /// Largest coordinate `N - 1` does not fit in `u32`.
    IndexOverflow,
    /// Logical element count overflows host addressing.
    ElementCountOverflow,
}

impl TopkLayoutError {
    /// Canonical trap text for a layout validation failure.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidShape => "tensor topk layout is invalid",
            Self::AxisOutOfRange => "tensor topk axis out of range",
            Self::KOutOfRange => "tensor topk count out of range",
            Self::IndexOverflow => "tensor topk selected extent exceeds u32 index range",
            Self::ElementCountOverflow => "tensor element count overflows",
        }
    }
}

/// Selection count for tensor ordering. Full-axis selection is resolved from the
/// actual input shape, rather than from a compile-time top-k count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopkSelection {
    /// Select a fixed number of entries per slice.
    Fixed(i64),
    /// Select the entire axis, including an empty axis.
    FullAxis,
}

/// Compute the logical `[outer, axis_len, inner]` partition and output shape for
/// tensor top-k along `axis` with selection count `k`.
///
/// # Errors
///
/// Returns [`TopkLayoutError`] if any dimension is negative, `axis` is out of range,
/// `k` is outside `0..=axis_len`, `axis_len - 1 > u32::MAX` for positive `k`, or
/// any extent product overflows `usize`.
pub fn compute_topk_layout(
    shape: &[i64],
    k: i64,
    axis: i64,
) -> Result<TopkLayout, TopkLayoutError> {
    compute_ordering_layout(shape, TopkSelection::Fixed(k), axis)
}

/// Decode the ordering ABI count. The reserved `-1` tag denotes full-axis
/// selection; all other counts retain the fixed top-k validation contract.
#[must_use]
pub const fn ordering_selection_from_abi(k: i64) -> TopkSelection {
    if k == -1 {
        TopkSelection::FullAxis
    } else {
        TopkSelection::Fixed(k)
    }
}

/// Compute the checked layout for a fixed-count or full-axis selection.
///
/// # Errors
///
/// Returns the same shape, axis, coordinate and product errors as
/// [`compute_topk_layout`]. Fixed counts are also checked against the axis.
pub fn compute_ordering_layout(
    shape: &[i64],
    selection: TopkSelection,
    axis: i64,
) -> Result<TopkLayout, TopkLayoutError> {
    if shape.is_empty() || shape.iter().any(|&dim| dim < 0) {
        return Err(TopkLayoutError::InvalidShape);
    }
    let axis_idx = usize::try_from(axis).map_err(|_| TopkLayoutError::AxisOutOfRange)?;
    if axis_idx >= shape.len() {
        return Err(TopkLayoutError::AxisOutOfRange);
    }
    let axis_len = usize::try_from(shape[axis_idx]).map_err(|_| TopkLayoutError::InvalidShape)?;
    let k_usize = match selection {
        TopkSelection::Fixed(k) => usize::try_from(k).map_err(|_| TopkLayoutError::KOutOfRange)?,
        TopkSelection::FullAxis => axis_len,
    };
    if k_usize > axis_len {
        return Err(TopkLayoutError::KOutOfRange);
    }
    if k_usize > 0 && (axis_len as u64).saturating_sub(1) > u64::from(u32::MAX) {
        return Err(TopkLayoutError::IndexOverflow);
    }

    let mut outer = 1usize;
    for &dim in &shape[..axis_idx] {
        let extent = usize::try_from(dim).map_err(|_| TopkLayoutError::ElementCountOverflow)?;
        outer = outer
            .checked_mul(extent)
            .ok_or(TopkLayoutError::ElementCountOverflow)?;
    }
    let mut inner = 1usize;
    for &dim in &shape[axis_idx + 1..] {
        let extent = usize::try_from(dim).map_err(|_| TopkLayoutError::ElementCountOverflow)?;
        inner = inner
            .checked_mul(extent)
            .ok_or(TopkLayoutError::ElementCountOverflow)?;
    }
    let input_len = outer
        .checked_mul(axis_len)
        .and_then(|v| v.checked_mul(inner))
        .ok_or(TopkLayoutError::ElementCountOverflow)?;
    let output_len = outer
        .checked_mul(k_usize)
        .and_then(|v| v.checked_mul(inner))
        .ok_or(TopkLayoutError::ElementCountOverflow)?;

    let mut output_shape = shape.to_vec();
    output_shape[axis_idx] =
        i64::try_from(k_usize).map_err(|_| TopkLayoutError::ElementCountOverflow)?;

    Ok(TopkLayout {
        outer,
        axis_len,
        inner,
        k: k_usize,
        output_shape,
        input_len,
        output_len,
    })
}

/// Strict total ordering law for tensor top-k candidates `(key, axis_local_index)`:
/// returns `true` iff `(a, idx_a)` ranks strictly ahead of `(b, idx_b)`.
///
/// - Numeric values outrank NaNs in both directions.
/// - Two numeric values compare by `descending` (`>` when descending, `<` when ascending).
/// - Equal numeric values (including `-0.0` vs `+0.0`) favor the smaller index.
/// - Two NaNs favor the smaller index.
#[must_use]
pub fn key_beats(a: TopkKey, idx_a: u32, b: TopkKey, idx_b: u32, descending: bool) -> bool {
    match (a, b) {
        (TopkKey::F32(va), TopkKey::F32(vb)) => {
            float_beats(f64::from(va), idx_a, f64::from(vb), idx_b, descending)
        }
        (TopkKey::F64(va), TopkKey::F64(vb)) => float_beats(va, idx_a, vb, idx_b, descending),
        (TopkKey::I64(va), TopkKey::I64(vb)) => {
            if va == vb {
                idx_a < idx_b
            } else if descending {
                va > vb
            } else {
                va < vb
            }
        }
        (TopkKey::U64(va), TopkKey::U64(vb)) => {
            if va == vb {
                idx_a < idx_b
            } else if descending {
                va > vb
            } else {
                va < vb
            }
        }
        // Mixed variants cannot occur within one homogeneous tensor.
        _ => idx_a < idx_b,
    }
}

#[inline]
fn float_beats(a: f64, idx_a: u32, b: f64, idx_b: u32, descending: bool) -> bool {
    match (a.is_nan(), b.is_nan()) {
        (false, true) => true,
        (true, false) => false,
        (true, true) => idx_a < idx_b,
        (false, false) => {
            if a == b {
                idx_a < idx_b
            } else if descending {
                a > b
            } else {
                a < b
            }
        }
    }
}

/// Select the top-`k` `(source_flat_offset, axis_local_u32_index)` entries in logical
/// row-major output order.
///
/// When `layout.k == 0` or `layout.output_len == 0`, returns an empty vector without
/// invoking `read_key` on any element.
pub fn select_topk_indices<F>(
    layout: &TopkLayout,
    descending: bool,
    mut read_key: F,
) -> Vec<(usize, u32)>
where
    F: FnMut(usize) -> TopkKey,
{
    if layout.k == 0 || layout.output_len == 0 {
        return Vec::new();
    }
    let mut out = vec![(0usize, 0u32); layout.output_len];
    let n = layout.axis_len;
    let k = layout.k;
    let inner = layout.inner;
    let src_outer_stride = n * inner;
    let dst_outer_stride = k * inner;

    let mut slice_keys: Vec<(TopkKey, u32)> = Vec::with_capacity(n);
    for outer_idx in 0..layout.outer {
        let src_outer_base = outer_idx * src_outer_stride;
        let dst_outer_base = outer_idx * dst_outer_stride;
        for inner_idx in 0..inner {
            let src_base = src_outer_base + inner_idx;
            let dst_base = dst_outer_base + inner_idx;
            slice_keys.clear();
            for j in 0..n {
                let src_offset = src_base + j * inner;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "compute_topk_layout verified axis_len - 1 <= u32::MAX"
                )]
                let idx_u32 = j as u32;
                slice_keys.push((read_key(src_offset), idx_u32));
            }
            if k < n {
                slice_keys.select_nth_unstable_by(k, |&(ka, ia), &(kb, ib)| {
                    if ia == ib {
                        std::cmp::Ordering::Equal
                    } else if key_beats(ka, ia, kb, ib, descending) {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    }
                });
            }
            let top = &mut slice_keys[..k];
            top.sort_unstable_by(|&(ka, ia), &(kb, ib)| {
                if ia == ib {
                    std::cmp::Ordering::Equal
                } else if key_beats(ka, ia, kb, ib, descending) {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                }
            });
            for (step, &(_, winner_idx)) in top.iter().enumerate() {
                let winner_usize = winner_idx as usize;
                let src_offset = src_base + winner_usize * inner;
                let dst_offset = dst_base + step * inner;
                out[dst_offset] = (src_offset, winner_idx);
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "tensor_topk_test.rs"]
mod tests;
