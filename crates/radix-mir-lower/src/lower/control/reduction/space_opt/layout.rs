//! Checked factor-table storage layout planning and canonical ordinal indexing for whole-space
//! quadratic extremum optimization.
//!
//! Layout depends strictly on declared axis capacities (`extents`)—never surviving member counts
//! or materialized Cartesian products—and checks every product, sum, alignment step, address
//! limit, and scratch-byte budget before any downstream allocation occurs.

use super::candidate::SpaceExtremumCandidate;
use super::normalize::NormalizedQuadratic;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_types::{SpaceAxisValue, SpaceDecodeError};
use std::collections::{BTreeMap, BTreeSet};

/// Target buffer geometry, alignment, and safety caps for factor-table planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FactorLayoutConfig {
    pub cell_size_bytes: u64,
    pub alignment_bytes: u64,
    pub max_scratch_bytes: u64,
    pub max_address_bytes: u64,
}

impl FactorLayoutConfig {
    /// Host `i64` scratch buffer configuration (8-byte cells, 8-byte aligned, `i64::MAX` address cap).
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub const fn host_i64(max_scratch_bytes: u64) -> Self {
        Self { cell_size_bytes: 8, alignment_bytes: 8, max_scratch_bytes, max_address_bytes: i64::MAX.cast_unsigned() }
    }

    /// Host `i128` scratch buffer configuration (16-byte cells, 16-byte aligned, `i64::MAX` address cap).
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub const fn host_i128(max_scratch_bytes: u64) -> Self {
        Self {
            cell_size_bytes: 16,
            alignment_bytes: 16,
            max_scratch_bytes,
            max_address_bytes: i64::MAX.cast_unsigned(),
        }
    }

    /// Device `i64` scratch buffer configuration (8-byte cells, 8-byte aligned, 32-bit address cap).
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub const fn device_i64(max_scratch_bytes: u64) -> Self {
        Self { cell_size_bytes: 8, alignment_bytes: 8, max_scratch_bytes, max_address_bytes: u32::MAX as u64 }
    }
}

/// Pure structural layout request over declared axis extents and active factor slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorLayoutRequest {
    pub extents: Vec<u64>,
    pub present_unary_axes: Vec<usize>,
    pub present_pairs: Vec<(usize, usize)>,
    pub config: FactorLayoutConfig,
}

/// Logical cell range and aligned byte span for one factor section inside a scratch buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FactorBufferSlice {
    pub offset_cells: u64,
    pub len_cells: u64,
    pub offset_bytes: u64,
    pub len_bytes: u64,
}

/// Laid-out unary factor slice for axis `axis_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnaryFactorSlice {
    pub axis_index: usize,
    pub extent: u64,
    pub slice: FactorBufferSlice,
}

/// Laid-out canonical pair slice with `left_axis < right_axis`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairFactorSlice {
    pub left_axis: usize,
    pub right_axis: usize,
    pub left_extent: u64,
    pub right_extent: u64,
    pub slice: FactorBufferSlice,
}

/// Complete checked layout of constant, unary, and canonical pair factor slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorTableLayout {
    pub extents: Vec<u64>,
    pub config: FactorLayoutConfig,
    pub constant: FactorBufferSlice,
    pub unary: BTreeMap<usize, UnaryFactorSlice>,
    pub pairs: BTreeMap<(usize, usize), PairFactorSlice>,
    pub unary_cell_count: u64,
    pub pair_cell_count: u64,
    pub logical_cell_count: u64,
    pub logical_bytes: u64,
    pub padded_total_bytes: u64,
    pub padding_bytes: u64,
}

/// Reason a factor-table layout request was declined prior to allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactorLayoutDecline {
    InvalidCellSize(u64),
    InvalidAlignment(u64),
    AxisOutOfRange {
        axis: usize,
        rank: usize,
    },
    SelfPairNotAllowed(usize),
    ArithmeticOverflow,
    AddressRangeExceeded {
        required_bytes: u64,
        max_address_bytes: u64,
    },
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
}

/// Checked lookup/indexing error against a planned [`FactorTableLayout`] or space descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactorIndexError {
    MissingUnaryAxis(usize),
    MissingPair(usize, usize),
    SelfPair(usize),
    PositionOutOfBounds { axis: usize, position: u64, extent: u64 },
    AxisOutOfRange { axis: usize, rank: usize },
    AxisValueNotFound(usize),
    ArithmeticOverflow,
}

fn checked_align_up(value: u64, alignment_bytes: u64) -> Option<u64> {
    let mask = alignment_bytes.checked_sub(1)?;
    value.checked_add(mask).map(|v| v & !mask)
}

fn place_slice(
    len_cells: u64,
    cell_size_bytes: u64,
    alignment_bytes: u64,
    cell_cursor: &mut u64,
    byte_cursor: &mut u64,
) -> Result<FactorBufferSlice, FactorLayoutDecline> {
    let len_bytes = len_cells
        .checked_mul(cell_size_bytes)
        .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
    let offset_bytes =
        checked_align_up(*byte_cursor, alignment_bytes).ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
    let next_byte_cursor = offset_bytes
        .checked_add(len_bytes)
        .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
    let offset_cells = *cell_cursor;
    let next_cell_cursor = offset_cells
        .checked_add(len_cells)
        .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
    *cell_cursor = next_cell_cursor;
    *byte_cursor = next_byte_cursor;
    Ok(FactorBufferSlice { offset_cells, len_cells, offset_bytes, len_bytes })
}

impl FactorTableLayout {
    /// Plan a checked factor-table storage layout without allocating any factor buffer.
    ///
    /// # Errors
    /// Returns [`FactorLayoutDecline`] when geometry is invalid, an axis index is out of range,
    /// a self-pair is requested, checked arithmetic overflows `u64`, or total padded bytes exceed
    /// `max_address_bytes`, host `usize`, or `max_scratch_bytes`.
    pub fn plan(request: &FactorLayoutRequest) -> Result<Self, FactorLayoutDecline> {
        let config = request.config;
        if config.cell_size_bytes == 0 {
            return Err(FactorLayoutDecline::InvalidCellSize(config.cell_size_bytes));
        }
        if config.alignment_bytes == 0 || !config.alignment_bytes.is_power_of_two() {
            return Err(FactorLayoutDecline::InvalidAlignment(config.alignment_bytes));
        }

        let rank = request.extents.len();
        let mut unary_axes = BTreeSet::new();
        for &axis in &request.present_unary_axes {
            if axis >= rank {
                return Err(FactorLayoutDecline::AxisOutOfRange { axis, rank });
            }
            unary_axes.insert(axis);
        }

        let mut pair_axes = BTreeSet::new();
        for &(a, b) in &request.present_pairs {
            if a == b {
                return Err(FactorLayoutDecline::SelfPairNotAllowed(a));
            }
            if a >= rank {
                return Err(FactorLayoutDecline::AxisOutOfRange { axis: a, rank });
            }
            if b >= rank {
                return Err(FactorLayoutDecline::AxisOutOfRange { axis: b, rank });
            }
            let canonical = if a < b { (a, b) } else { (b, a) };
            pair_axes.insert(canonical);
        }

        let mut cell_cursor = 0u64;
        let mut byte_cursor = 0u64;
        let constant = place_slice(
            1,
            config.cell_size_bytes,
            config.alignment_bytes,
            &mut cell_cursor,
            &mut byte_cursor,
        )?;

        let mut unary = BTreeMap::new();
        let mut unary_cell_count = 0u64;
        for axis_index in unary_axes {
            let extent = request.extents[axis_index];
            let slice = place_slice(
                extent,
                config.cell_size_bytes,
                config.alignment_bytes,
                &mut cell_cursor,
                &mut byte_cursor,
            )?;
            unary_cell_count = unary_cell_count
                .checked_add(extent)
                .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
            unary.insert(axis_index, UnaryFactorSlice { axis_index, extent, slice });
        }

        let mut pairs = BTreeMap::new();
        let mut pair_cell_count = 0u64;
        for (left_axis, right_axis) in pair_axes {
            let left_extent = request.extents[left_axis];
            let right_extent = request.extents[right_axis];
            let len_cells = left_extent
                .checked_mul(right_extent)
                .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
            let slice = place_slice(
                len_cells,
                config.cell_size_bytes,
                config.alignment_bytes,
                &mut cell_cursor,
                &mut byte_cursor,
            )?;
            pair_cell_count = pair_cell_count
                .checked_add(len_cells)
                .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
            pairs.insert(
                (left_axis, right_axis),
                PairFactorSlice { left_axis, right_axis, left_extent, right_extent, slice },
            );
        }

        let logical_cell_count = cell_cursor;
        let logical_bytes = logical_cell_count
            .checked_mul(config.cell_size_bytes)
            .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
        let padded_total_bytes =
            checked_align_up(byte_cursor, config.alignment_bytes).ok_or(FactorLayoutDecline::ArithmeticOverflow)?;
        let padding_bytes = padded_total_bytes
            .checked_sub(logical_bytes)
            .ok_or(FactorLayoutDecline::ArithmeticOverflow)?;

        if padded_total_bytes > config.max_address_bytes {
            return Err(FactorLayoutDecline::AddressRangeExceeded {
                required_bytes: padded_total_bytes,
                max_address_bytes: config.max_address_bytes,
            });
        }
        if usize::try_from(padded_total_bytes).is_err() {
            return Err(FactorLayoutDecline::AddressRangeExceeded {
                required_bytes: padded_total_bytes,
                max_address_bytes: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
            });
        }
        if padded_total_bytes > config.max_scratch_bytes {
            return Err(FactorLayoutDecline::ScratchBudgetExceeded {
                required_bytes: padded_total_bytes,
                budget_bytes: config.max_scratch_bytes,
            });
        }

        Ok(Self {
            extents: request.extents.clone(),
            config,
            constant,
            unary,
            pairs,
            unary_cell_count,
            pair_cell_count,
            logical_cell_count,
            logical_bytes,
            padded_total_bytes,
            padding_bytes,
        })
    }

    /// Plan a factor-table layout directly from a normalized quadratic and space descriptor.
    ///
    /// # Errors
    /// Propagates [`FactorLayoutDecline`] from [`Self::plan`].
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn from_normalized(
        normalized: &NormalizedQuadratic,
        descriptor: &SpaceLoweringDescriptor,
        config: FactorLayoutConfig,
    ) -> Result<Self, FactorLayoutDecline> {
        let request = FactorLayoutRequest {
            extents: descriptor.extents().to_vec(),
            present_unary_axes: normalized.present_unary_axes(),
            present_pairs: normalized.present_pairs(),
            config,
        };
        Self::plan(&request)
    }

    /// Plan a factor-table layout from an eligible candidate's declared extents and active slices.
    ///
    /// # Errors
    /// Propagates [`FactorLayoutDecline`] from [`Self::plan`].
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn from_candidate_axes(
        candidate: &SpaceExtremumCandidate,
        present_unary_axes: Vec<usize>,
        present_pairs: Vec<(usize, usize)>,
        config: FactorLayoutConfig,
    ) -> Result<Self, FactorLayoutDecline> {
        let request = FactorLayoutRequest { extents: candidate.extents(), present_unary_axes, present_pairs, config };
        Self::plan(&request)
    }

    fn unary_slice_checked(&self, axis: usize, position: u64) -> Result<&UnaryFactorSlice, FactorIndexError> {
        let rank = self.extents.len();
        if axis >= rank {
            return Err(FactorIndexError::AxisOutOfRange { axis, rank });
        }
        let Some(slice) = self.unary.get(&axis) else {
            return Err(FactorIndexError::MissingUnaryAxis(axis));
        };
        if position >= slice.extent {
            return Err(FactorIndexError::PositionOutOfBounds { axis, position, extent: slice.extent });
        }
        Ok(slice)
    }

    fn pair_slice_and_local_index(
        &self,
        axis_a: usize,
        pos_a: u64,
        axis_b: usize,
        pos_b: u64,
    ) -> Result<(&PairFactorSlice, u64), FactorIndexError> {
        if axis_a == axis_b {
            return Err(FactorIndexError::SelfPair(axis_a));
        }
        let rank = self.extents.len();
        if axis_a >= rank {
            return Err(FactorIndexError::AxisOutOfRange { axis: axis_a, rank });
        }
        if axis_b >= rank {
            return Err(FactorIndexError::AxisOutOfRange { axis: axis_b, rank });
        }
        let (left, pl, right, pr) = if axis_a < axis_b {
            (axis_a, pos_a, axis_b, pos_b)
        } else {
            (axis_b, pos_b, axis_a, pos_a)
        };
        let Some(pair) = self.pairs.get(&(left, right)) else {
            return Err(FactorIndexError::MissingPair(left, right));
        };
        if pl >= pair.left_extent {
            return Err(FactorIndexError::PositionOutOfBounds { axis: left, position: pl, extent: pair.left_extent });
        }
        if pr >= pair.right_extent {
            return Err(FactorIndexError::PositionOutOfBounds { axis: right, position: pr, extent: pair.right_extent });
        }
        let local_index = pl
            .checked_mul(pair.right_extent)
            .and_then(|row| row.checked_add(pr))
            .ok_or(FactorIndexError::ArithmeticOverflow)?;
        Ok((pair, local_index))
    }

    /// Resolve the logical cell index for `(axis, position)` inside the unary section.
    ///
    /// # Errors
    /// Returns [`FactorIndexError`] when `axis` is out of range/missing, `position >= extent`, or
    /// addition overflows `u64`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn unary_cell_index(&self, axis: usize, position: u64) -> Result<u64, FactorIndexError> {
        let slice = self.unary_slice_checked(axis, position)?;
        slice
            .slice
            .offset_cells
            .checked_add(position)
            .ok_or(FactorIndexError::ArithmeticOverflow)
    }

    /// Resolve the aligned byte offset for `(axis, position)` inside the unary section.
    ///
    /// # Errors
    /// Returns [`FactorIndexError`] when `axis` is out of range/missing, `position >= extent`, or
    /// byte arithmetic overflows `u64`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn unary_byte_offset(&self, axis: usize, position: u64) -> Result<u64, FactorIndexError> {
        let slice = self.unary_slice_checked(axis, position)?;
        let delta_bytes = position
            .checked_mul(self.config.cell_size_bytes)
            .ok_or(FactorIndexError::ArithmeticOverflow)?;
        slice
            .slice
            .offset_bytes
            .checked_add(delta_bytes)
            .ok_or(FactorIndexError::ArithmeticOverflow)
    }

    /// Resolve the canonical row-major local cell index (`0..left_extent * right_extent`) for
    /// `(axis_a, pos_a)` and `(axis_b, pos_b)`, supporting transposed axis orders seamlessly.
    ///
    /// # Errors
    /// Returns [`FactorIndexError`] for self-pairs, missing/out-of-range axes, out-of-bounds
    /// positions, or `u64` overflow.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn pair_local_index(
        &self,
        axis_a: usize,
        pos_a: u64,
        axis_b: usize,
        pos_b: u64,
    ) -> Result<u64, FactorIndexError> {
        let (_, local_index) = self.pair_slice_and_local_index(axis_a, pos_a, axis_b, pos_b)?;
        Ok(local_index)
    }

    /// Resolve the logical cell index for `(axis_a, pos_a)` and `(axis_b, pos_b)` in the pair
    /// table, canonicalizing transposed orders to the same cell.
    ///
    /// # Errors
    /// Propagates [`FactorIndexError`] from [`Self::pair_local_index`] or on `u64` overflow.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn pair_cell_index(
        &self,
        axis_a: usize,
        pos_a: u64,
        axis_b: usize,
        pos_b: u64,
    ) -> Result<u64, FactorIndexError> {
        let (pair, local_index) = self.pair_slice_and_local_index(axis_a, pos_a, axis_b, pos_b)?;
        pair.slice
            .offset_cells
            .checked_add(local_index)
            .ok_or(FactorIndexError::ArithmeticOverflow)
    }

    /// Resolve the aligned byte offset for `(axis_a, pos_a)` and `(axis_b, pos_b)` in the pair
    /// table, canonicalizing transposed orders to the same byte offset.
    ///
    /// # Errors
    /// Propagates [`FactorIndexError`] from [`Self::pair_local_index`] or on `u64` overflow.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn pair_byte_offset(
        &self,
        axis_a: usize,
        pos_a: u64,
        axis_b: usize,
        pos_b: u64,
    ) -> Result<u64, FactorIndexError> {
        let (pair, local_index) = self.pair_slice_and_local_index(axis_a, pos_a, axis_b, pos_b)?;
        let delta_bytes = local_index
            .checked_mul(self.config.cell_size_bytes)
            .ok_or(FactorIndexError::ArithmeticOverflow)?;
        pair.slice
            .offset_bytes
            .checked_add(delta_bytes)
            .ok_or(FactorIndexError::ArithmeticOverflow)
    }
}

/// Resolve a declared [`SpaceAxisValue`] to its zero-based declaration-order position on
/// `axis_index`, independent of any space membership predicate holes.
///
/// # Errors
/// Returns [`FactorIndexError::AxisOutOfRange`] when `axis_index >= rank`,
/// [`FactorIndexError::ArithmeticOverflow`] if encoding overflows `u64`, or
/// [`FactorIndexError::AxisValueNotFound`] when `value` is absent from the axis domain.
#[allow(dead_code)] // Consumed by downstream optimization units and tests.
pub(crate) fn axis_position_for_value(
    descriptor: &SpaceLoweringDescriptor,
    axis_index: usize,
    value: &SpaceAxisValue,
) -> Result<u64, FactorIndexError> {
    let rank = descriptor.spec.axes.len();
    let Some(axis) = descriptor.spec.axes.get(axis_index) else {
        return Err(FactorIndexError::AxisOutOfRange { axis: axis_index, rank });
    };
    match axis.domain.encode_value(axis.order, value, None) {
        Ok(pos) => Ok(pos),
        Err(SpaceDecodeError::Overflow) => Err(FactorIndexError::ArithmeticOverflow),
        Err(_) => Err(FactorIndexError::AxisValueNotFound(axis_index)),
    }
}
