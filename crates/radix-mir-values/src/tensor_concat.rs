//! Checked host execution for axis concatenation and its per-input axis slice.
//!
//! Both operations allocate fresh row-major storage and copy through logical reads, so a
//! strided, permuted or packed operand is never assumed contiguous. They are the one host
//! implementation shared by the interpreter and the production CLIF bridge.

use crate::dense::{DenseKind, DenseStorage};
use crate::value::TensorValue;

/// Why an axis concatenation or axis slice was refused before any storage was allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisConcatError {
    /// Fewer than two peer tensors were supplied.
    TooFewPeers,
    /// A peer's rank differs from the first peer's rank.
    Rank {
        /// The rank of the first peer.
        expected: usize,
        /// The rank of the offending peer.
        found: usize,
    },
    /// The selected axis is not below the common rank.
    Axis {
        /// The zero-based axis.
        axis: usize,
        /// The common rank.
        rank: usize,
    },
    /// The peers do not share one element representation.
    ElementType,
    /// A non-concat extent differs between peers; no broadcasting or coercion applies.
    Extent {
        /// The non-concat axis that differs.
        axis: usize,
        /// The extent of the first peer on that axis.
        expected: i64,
        /// The extent of the offending peer on that axis.
        found: i64,
    },
    /// A peer extent is negative.
    NegativeExtent {
        /// The axis carrying the negative extent.
        axis: usize,
    },
    /// An axis sum, element count or copy offset exceeded the machine range.
    Overflow,
    /// A peer has no readable logical cell (missing or unsynchronized backing).
    Unreadable {
        /// The offending peer's operand position.
        peer: usize,
    },
    /// Record-row, deferred-vector, or packed storage cannot be copied elementwise here.
    UnsupportedStorage,
    /// The slice index does not name one of the shape witnesses.
    SliceIndex {
        /// The requested input index.
        index: usize,
        /// The number of witnesses.
        witnesses: usize,
    },
}

impl AxisConcatError {
    /// A stable message for the host runner, without element values.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::TooFewPeers => "tensor concat needs at least two peers".to_owned(),
            Self::Rank { expected, found } => {
                format!("tensor concat rank mismatch: expected {expected}, found {found}")
            }
            Self::Axis { axis, rank } => {
                format!("tensor concat axis {axis} is outside rank {rank}")
            }
            Self::ElementType => "tensor concat element type mismatch".to_owned(),
            Self::Extent {
                axis,
                expected,
                found,
            } => format!(
                "tensor concat non-axis extent mismatch on axis {axis}: expected {expected}, found {found}"
            ),
            Self::NegativeExtent { axis } => {
                format!("tensor concat negative extent on axis {axis}")
            }
            Self::Overflow => "tensor concat shape overflow".to_owned(),
            Self::Unreadable { peer } => format!("tensor concat peer {peer} is not readable"),
            Self::UnsupportedStorage => "tensor concat unsupported element storage".to_owned(),
            Self::SliceIndex { index, witnesses } => {
                format!("tensor concat slice index {index} is outside {witnesses} shape witnesses")
            }
        }
    }
}

/// One peer's shape and element representation, checked before allocation.
struct PeerLayout {
    shape: Vec<i64>,
    kind: Option<crate::dense::DenseKind>,
    complex: Option<crate::complex_abi::ComplexAbiLayout>,
}

fn peer_layout(peer: &TensorValue) -> Result<PeerLayout, AxisConcatError> {
    let data = &peer.data;
    // WHY: Scalar `FreshZeros` synthesizes zero elements on logical reads without
    // materializing; record-row, deferred-vector, and bit-packed backings are still refused.
    if data.record_size().is_some()
        || (data.is_deferred_zeros() && data.kind().is_none())
        || data.packed_facts().is_some()
    {
        return Err(AxisConcatError::UnsupportedStorage);
    }
    Ok(PeerLayout {
        shape: peer.shape.clone(),
        kind: data.kind(),
        complex: data.complex_layout(),
    })
}

fn same_element(a: &PeerLayout, b: &PeerLayout) -> bool {
    a.kind == b.kind && a.complex.map(|l| l.format()) == b.complex.map(|l| l.format())
}

/// Checked product of a shape prefix; `None` on overflow.
fn checked_product(extents: &[i64]) -> Option<usize> {
    let mut product = 1_usize;
    for extent in extents {
        let extent = usize::try_from(*extent).ok()?;
        product = product.checked_mul(extent)?;
    }
    Some(product)
}

/// Allocate fresh row-major output storage with `layout`'s element representation.
fn allocate(
    layout: &PeerLayout,
    shape: Vec<i64>,
    values: Vec<crate::value::Value>,
) -> Result<TensorValue, AxisConcatError> {
    let storage = if let Some(complex) = layout.complex {
        DenseStorage::complex_from_values(complex.format(), values)
            .ok_or(AxisConcatError::UnsupportedStorage)?
    } else {
        DenseStorage::from_values_exact(values, layout.kind)
    };
    TensorValue::try_contiguous_typed(storage, shape).ok_or(AxisConcatError::Overflow)
}

/// Concatenate `peers` along zero-based `axis` into fresh row-major storage.
///
/// Every peer must share one rank and compatible element representation; on every other axis all extents
/// must agree. Peers are copied in operand order within each outer slab, reading each operand
/// logically, so the result is exact for an interior axis and for unequal or zero widths.
///
/// # Errors
///
/// Returns the first [`AxisConcatError`] found; nothing is allocated before every check passes.
pub fn concat_axis(peers: &[&TensorValue], axis: usize) -> Result<TensorValue, AxisConcatError> {
    if peers.len() < 2 {
        return Err(AxisConcatError::TooFewPeers);
    }
    let first = peer_layout(peers[0])?;
    let rank = first.shape.len();
    if axis >= rank {
        return Err(AxisConcatError::Axis { axis, rank });
    }
    let mut widths = Vec::with_capacity(peers.len());
    let mut mixed_f32 = false;
    for peer in peers {
        let layout = peer_layout(peer)?;
        if layout.shape.len() != rank {
            return Err(AxisConcatError::Rank {
                expected: rank,
                found: layout.shape.len(),
            });
        }
        if !same_element(&first, &layout) {
            if first.complex.is_none()
                && layout.complex.is_none()
                && matches!(
                    (first.kind, layout.kind),
                    (Some(DenseKind::F32), None) | (None, Some(DenseKind::F32))
                )
            {
                mixed_f32 = true;
            } else {
                return Err(AxisConcatError::ElementType);
            }
        }
        for (dim, (expected, found)) in first.shape.iter().zip(&layout.shape).enumerate() {
            if *found < 0 {
                return Err(AxisConcatError::NegativeExtent { axis: dim });
            }
            if dim != axis && expected != found {
                return Err(AxisConcatError::Extent {
                    axis: dim,
                    expected: *expected,
                    found: *found,
                });
            }
        }
        widths.push(layout.shape[axis]);
    }
    if mixed_f32 {
        for (position, peer) in peers.iter().enumerate() {
            if peer.data.kind().is_none() {
                if peer.data.with_values(|_| ()).is_none() {
                    return Err(AxisConcatError::ElementType);
                }
                let len = checked_product(&peer.shape).ok_or(AxisConcatError::Overflow)?;
                for index in 0..len {
                    let value = peer
                        .value_at(index)
                        .ok_or(AxisConcatError::Unreadable { peer: position })?;
                    if !matches!(value, crate::value::Value::Float(_)) {
                        return Err(AxisConcatError::ElementType);
                    }
                }
            }
        }
    }
    let outer = checked_product(&first.shape[..axis]).ok_or(AxisConcatError::Overflow)?;
    let inner = checked_product(&first.shape[axis + 1..]).ok_or(AxisConcatError::Overflow)?;
    let mut output_width = 0_i64;
    for width in &widths {
        output_width = output_width
            .checked_add(*width)
            .ok_or(AxisConcatError::Overflow)?;
    }
    let output_len = outer
        .checked_mul(
            usize::try_from(output_width)
                .ok()
                .ok_or(AxisConcatError::Overflow)?,
        )
        .and_then(|len| len.checked_mul(inner))
        .ok_or(AxisConcatError::Overflow)?;
    let mut values = Vec::with_capacity(output_len);
    for slab in 0..outer {
        for (position, peer) in peers.iter().enumerate() {
            let width = usize::try_from(widths[position])
                .ok()
                .ok_or(AxisConcatError::Overflow)?;
            for row in 0..width {
                for column in 0..inner {
                    let index = (slab * width + row)
                        .checked_mul(inner)
                        .and_then(|index| index.checked_add(column))
                        .ok_or(AxisConcatError::Overflow)?;
                    let value = peer
                        .value_at(index)
                        .ok_or(AxisConcatError::Unreadable { peer: position })?;
                    values.push(value);
                }
            }
        }
    }
    debug_assert_eq!(values.len(), output_len);
    let mut shape = first.shape.clone();
    shape[axis] = output_width;
    allocate(&first, shape, values)
}

/// Slice `source` along `axis` for input `index` of a concatenation whose peer widths are
/// witnessed by `witnesses`, copying into fresh row-major storage.
///
/// The window is `[sum(widths[..index]), sum(widths[..=index]))` along `axis`; every other
/// extent of each witness must agree with `source`'s. The result has `witnesses[index]`'s
/// extent on `axis` and the source's elsewhere.
///
/// # Errors
///
/// Returns the first [`AxisConcatError`] found; nothing is allocated before every check passes.
pub fn slice_axis(
    source: &TensorValue,
    witnesses: &[&TensorValue],
    axis: usize,
    index: usize,
) -> Result<TensorValue, AxisConcatError> {
    if index >= witnesses.len() {
        return Err(AxisConcatError::SliceIndex {
            index,
            witnesses: witnesses.len(),
        });
    }
    let layout = peer_layout(source)?;
    let rank = layout.shape.len();
    if axis >= rank {
        return Err(AxisConcatError::Axis { axis, rank });
    }
    let mut widths = Vec::with_capacity(witnesses.len());
    for witness in witnesses {
        let witness_layout = peer_layout(witness)?;
        if witness_layout.shape.len() != rank {
            return Err(AxisConcatError::Rank {
                expected: rank,
                found: witness_layout.shape.len(),
            });
        }
        for (dim, (expected, found)) in layout.shape.iter().zip(&witness_layout.shape).enumerate() {
            if *found < 0 {
                return Err(AxisConcatError::NegativeExtent { axis: dim });
            }
            if dim != axis && expected != found {
                return Err(AxisConcatError::Extent {
                    axis: dim,
                    expected: *expected,
                    found: *found,
                });
            }
        }
        widths.push(witness_layout.shape[axis]);
    }
    let mut start = 0_i64;
    for width in &widths[..index] {
        start = start.checked_add(*width).ok_or(AxisConcatError::Overflow)?;
    }
    let length = widths[index];
    let mut total = 0_i64;
    for width in &widths {
        total = total.checked_add(*width).ok_or(AxisConcatError::Overflow)?;
    }
    if total != layout.shape[axis] {
        return Err(AxisConcatError::Extent {
            axis,
            expected: layout.shape[axis],
            found: total,
        });
    }
    let outer = checked_product(&layout.shape[..axis]).ok_or(AxisConcatError::Overflow)?;
    let inner = checked_product(&layout.shape[axis + 1..]).ok_or(AxisConcatError::Overflow)?;
    let start = usize::try_from(start)
        .ok()
        .ok_or(AxisConcatError::Overflow)?;
    let length = usize::try_from(length)
        .ok()
        .ok_or(AxisConcatError::Overflow)?;
    let output_len = outer
        .checked_mul(length)
        .and_then(|len| len.checked_mul(inner))
        .ok_or(AxisConcatError::Overflow)?;
    let source_width = usize::try_from(layout.shape[axis])
        .ok()
        .ok_or(AxisConcatError::Overflow)?;
    let mut values = Vec::with_capacity(output_len);
    for slab in 0..outer {
        for row in 0..length {
            for column in 0..inner {
                let index = ((slab * source_width + start + row) * inner)
                    .checked_add(column)
                    .ok_or(AxisConcatError::Overflow)?;
                let value = source
                    .value_at(index)
                    .ok_or(AxisConcatError::Unreadable { peer: 0 })?;
                values.push(value);
            }
        }
    }
    let mut shape = layout.shape.clone();
    shape[axis] = widths[index];
    allocate(&layout, shape, values)
}

#[cfg(test)]
#[path = "tensor_concat_test.rs"]
mod tensor_concat_test;
