//! Dense numeric tensor runtime for generated Rust code.

use std::fmt::Debug;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::tensor_edge::{
    BuiltinEdgePolicy, CustomEdgePolicyError, CustomEdgeValueError, TensorEdgeDescriptor,
    TensorEdgeResolution, map_axis_small, resolve_builtin, resolve_custom_value, resolve_optional,
    small_extent, small_shift,
};
#[doc(hidden)]
pub use crate::tensor_loop_access::{
    DenseRead, LaneRead, LaneWrite, TensorDestinationAccess, TensorLaneSet, TensorLoopAccess,
};

#[cfg(test)]
static MATMUL_FLOAT_POOL_THREADS_STARTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
static MATMUL_PARALLEL_ROWS_POOL_CHUNKS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn matmul_float_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("faber-matmul-{index}"))
            .start_handler(|_| {
                #[cfg(test)]
                MATMUL_FLOAT_POOL_THREADS_STARTED
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })
            .build()
            .expect("failed to create the shared matmul worker pool")
    })
}

#[cfg(test)]
fn matmul_float_pool_threads_started() -> usize {
    MATMUL_FLOAT_POOL_THREADS_STARTED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn matmul_float_pool_capacity() -> usize {
    matmul_float_pool().current_num_threads()
}

#[cfg(test)]
fn matmul_parallel_rows_pool_chunks_on_workers() -> usize {
    MATMUL_PARALLEL_ROWS_POOL_CHUNKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The layout used for rotary position embeddings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorRopeLayout {
    Interleaved,
    Half,
}

/// The mask used for tensor softmax.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorSoftmaxMask {
    Full,
    Causal,
}

/// The edge rule used to resolve a shifted tensor view.
#[derive(Debug)]
pub enum TensorEdgePolicy<T> {
    Clamp,
    Reflect,
    Wrap,
    Custom {
        remap: fn(&[i64]) -> Vec<i64>,
        transform: Option<fn(&[i64], T) -> T>,
    },
}

impl<T> Copy for TensorEdgePolicy<T> {}

impl<T> Clone for TensorEdgePolicy<T> {
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Debug)]
struct TensorLogicalView<P> {
    base_shape: Vec<usize>,
    base_strides: Vec<usize>,
    base_offset: usize,
    layers: Vec<TensorViewLayer<P>>,
}

#[derive(Clone, Debug)]
enum TensorViewLayer<P> {
    Shift {
        shape: Vec<usize>,
        descriptor: TensorEdgeDescriptor<P>,
    },
    Reshape {
        input_shape: Vec<usize>,
        output_shape: Vec<usize>,
    },
    SliceAxisZero {
        input_shape: Vec<usize>,
        start: usize,
        step: usize,
    },
    TransposeTrailingAxes {
        input_shape: Vec<usize>,
    },
    Expanded {
        input_shape: Vec<usize>,
        target_to_source: Vec<Option<usize>>,
    },
}

/// Homogeneous numeric buffer with runtime shape metadata.
#[derive(Clone, Debug)]
pub struct Tensor<T> {
    data: Arc<Mutex<Vec<T>>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    logical_view: Option<TensorLogicalView<TensorEdgePolicy<T>>>,
}

enum LogicalRead<'a, T> {
    Borrowed {
        guard: MutexGuard<'a, Vec<T>>,
        count: usize,
    },
    Owned(Vec<T>),
}

impl<T> LogicalRead<'_, T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed { guard, count } => &guard[..*count],
            Self::Owned(values) => values,
        }
    }
}

// Test-only count of [`Tensor::planata`] staging copies taken on the current
// thread: a fast-path migration asserts zero, proving it read standard-layout
// storage under a guard instead of snapshotting. (Doc comments do not attach
// to a macro invocation; this stays a plain comment.)
#[cfg(test)]
thread_local! {
    static PLANATA_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn planata_calls_on_this_thread() -> usize {
    PLANATA_CALLS.with(|calls| calls.get())
}

#[cfg(test)]
fn reset_planata_calls_on_this_thread() {
    PLANATA_CALLS.with(|calls| calls.set(0));
}

/// The per-operand acquisition decision of a heterogeneous multi-read: a
/// standard-layout storage no earlier operand repeats is deferred to a guard;
/// a view, an offset slice or a later alias is snapshotted before the first
/// guard is taken (a snapshot's own lock behind a held guard on the same
/// storage would deadlock). `key` is the storage address the guards order on.
struct OperandSlot {
    key: usize,
    count: usize,
    standard: bool,
}

/// Classify one operand of a multi-read and, when it cannot be guarded
/// (nonstandard layout or a repeated storage), take its snapshot immediately —
/// before any guard exists. Unresolved-edge errors surface in operand order.
fn plan_operand<T: Clone + Default>(
    tensor: &Tensor<T>,
    earlier_keys: &[usize],
    snapshot: &mut Option<Vec<T>>,
) -> Result<OperandSlot, &'static str> {
    if tensor.has_unresolved_edge() {
        return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
    }
    let key = Arc::as_ptr(&tensor.data) as usize;
    let count = tensor.element_count();
    let standard = Tensor::admits_dense_loop_side(tensor) && !earlier_keys.contains(&key);
    if !standard {
        *snapshot = Some(tensor.planata()?);
    }
    Ok(OperandSlot {
        key,
        count,
        standard,
    })
}

/// Take one deferred standard-layout guard: one storage lock, the admitted
/// shape, the borrowed prefix of the logical image.
fn take_standard_guard<'a, T>(
    tensor: &'a Tensor<T>,
    slot: &OperandSlot,
) -> Result<LogicalRead<'a, T>, &'static str> {
    let guard = tensor_data(&tensor.data);
    if guard.len() < slot.count {
        return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
    }
    Ok(LogicalRead::Borrowed {
        guard,
        count: slot.count,
    })
}

/// One logical read per operand for a two-operand heterogeneous lift: every
/// operand a dense loop side admits and no earlier operand repeats borrows its
/// storage under one guard, the rest snapshots. Distinct standard guards are
/// taken in storage-address order, so two concurrent acquisitions of the same
/// pair cannot deadlock each other.
fn acquire_logical_reads2<'a, A: Clone + Default, B: Clone + Default>(
    first: &'a Tensor<A>,
    second: &'a Tensor<B>,
) -> Result<(LogicalRead<'a, A>, LogicalRead<'a, B>), &'static str> {
    let mut first_snapshot = None;
    let mut second_snapshot = None;
    let first_slot = plan_operand(first, &[], &mut first_snapshot)?;
    let second_slot = plan_operand(second, &[first_slot.key], &mut second_snapshot)?;
    let (first_read, second_read) =
        if first_slot.standard && second_slot.standard && first_slot.key > second_slot.key {
            // Both deferred: lock in address order, return in operand order.
            let second_read = take_standard_guard(second, &second_slot)?;
            let first_read = take_standard_guard(first, &first_slot)?;
            (Some(first_read), Some(second_read))
        } else {
            let first_read = first_slot
                .standard
                .then(|| take_standard_guard(first, &first_slot))
                .transpose()?;
            let second_read = second_slot
                .standard
                .then(|| take_standard_guard(second, &second_slot))
                .transpose()?;
            (first_read, second_read)
        };
    Ok((
        first_read.unwrap_or_else(|| LogicalRead::Owned(first_snapshot.expect("snapshot slot"))),
        second_read.unwrap_or_else(|| LogicalRead::Owned(second_snapshot.expect("snapshot slot"))),
    ))
}

/// [`acquire_logical_reads2`] over three operands: the snapshots precede every
/// guard, and the deferred standard guards are taken in ascending storage-
/// address order regardless of operand order.
fn acquire_logical_reads3<'a, A: Clone + Default, B: Clone + Default, C: Clone + Default>(
    first: &'a Tensor<A>,
    second: &'a Tensor<B>,
    third: &'a Tensor<C>,
) -> Result<(LogicalRead<'a, A>, LogicalRead<'a, B>, LogicalRead<'a, C>), &'static str> {
    let mut first_snapshot = None;
    let mut second_snapshot = None;
    let mut third_snapshot = None;
    let first_slot = plan_operand(first, &[], &mut first_snapshot)?;
    let second_slot = plan_operand(second, &[first_slot.key], &mut second_snapshot)?;
    let third_slot = plan_operand(
        third,
        &[first_slot.key, second_slot.key],
        &mut third_snapshot,
    )?;
    let slots = [first_slot, second_slot, third_slot];
    let mut standard_order: Vec<(usize, usize)> = slots
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standard)
        .map(|(position, slot)| (slot.key, position))
        .collect();
    standard_order.sort_unstable_by_key(|(key, _)| *key);
    let mut first_guard = None;
    let mut second_guard = None;
    let mut third_guard = None;
    for (_, position) in standard_order {
        match position {
            0 => first_guard = Some(take_standard_guard(first, &slots[0])?),
            1 => second_guard = Some(take_standard_guard(second, &slots[1])?),
            _ => third_guard = Some(take_standard_guard(third, &slots[2])?),
        }
    }
    let first_read = match first_guard {
        Some(read) => read,
        None => LogicalRead::Owned(first_snapshot.expect("snapshot slot")),
    };
    let second_read = match second_guard {
        Some(read) => read,
        None => LogicalRead::Owned(second_snapshot.expect("snapshot slot")),
    };
    let third_read = match third_guard {
        Some(read) => read,
        None => LogicalRead::Owned(third_snapshot.expect("snapshot slot")),
    };
    Ok((first_read, second_read, third_read))
}

struct LayerNormReads<'a> {
    owned: [Option<Vec<f32>>; 3],
    storage_keys: [Option<usize>; 3],
    counts: [Option<usize>; 3],
    guards: Vec<(usize, MutexGuard<'a, Vec<f32>>)>,
}

impl LayerNormReads<'_> {
    fn get(&self, position: usize) -> Option<&[f32]> {
        if let Some(values) = &self.owned[position] {
            return Some(values);
        }
        let key = self.storage_keys[position]?;
        let count = self.counts[position]?;
        self.guards
            .iter()
            .find(|(guard_key, _)| *guard_key == key)
            .map(|(_, guard)| &guard[..count])
    }
}

impl<T> Tensor<T> {
    pub(crate) fn from_contiguous(data: Vec<T>, shape: Vec<usize>) -> Self {
        Self {
            data: Arc::new(Mutex::new(data)),
            strides: row_major_strides(&shape),
            shape,
            offset: 0,
            logical_view: None,
        }
    }

    /// Publish row-major lane writes after a successful launch validation.
    ///
    /// # Panics
    /// Panics if this tensor is not dense row-major storage, its shape or
    /// backing store is invalid, or any write index is out of bounds.
    #[doc(hidden)]
    pub fn apply_lane_writes(&mut self, writes: impl IntoIterator<Item = (usize, T)>) {
        assert!(
            self.offset == 0
                && self.logical_view.is_none()
                && self.strides == row_major_strides(&self.shape),
            "lane launch destination is not dense row-major storage"
        );
        let count = checked_element_count_usize(&self.shape)
            .expect("lane launch destination shape overflows");
        let mut data = tensor_data(&self.data);
        assert!(
            data.len() >= count,
            "lane launch destination storage is short"
        );
        for (index, value) in writes {
            let slot = data
                .get_mut(index)
                .expect("lane write index is outside destination");
            *slot = value;
        }
    }
}

// ── Error messages ─────────────────────────────────────────────────────────
// Shared error strings are the contract authority's; ops implemented in this
// file own their local domain messages. Both surfaces resolve through
// `faber::tensor::*`.

// Contract-authority re-exports: the single canonical definition lives at
// radix-runtime-contract/src/tensor.rs (the compiler-side authority).
pub use crate::contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_BROADCAST_SHAPE, ERR_CREA_INVALID_SHAPE,
    ERR_DIVIDE_NON_FINITE_INPUT, ERR_DIVIDE_NON_FINITE_RESULT, ERR_DIVIDE_ZERO_DENOMINATOR,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_LAYOUT_NOT_VIEWABLE,
    ERR_FORMA_RESHAPE_COUNT, ERR_INDEX_OUT_OF_BOUNDS, ERR_INVALID_SLICE_RANGE,
    ERR_MATMUL_ARGUMENT_RANK, ERR_MATMUL_BATCH_DIMENSION, ERR_MATMUL_INNER_DIMENSION,
    ERR_MATMUL_RECEIVER_RANK, ERR_NEGATIVE_DIM, ERR_NEGATIVE_INDEX, ERR_NEGATIVE_SLICE,
    ERR_PERMUTE_AXIS_OUT_OF_RANGE, ERR_PERMUTE_DUPLICATE_AXIS, ERR_PERMUTE_NEGATIVE_AXIS,
    ERR_PERMUTE_RANK, ERR_PONDE_INVALID_INDEX, ERR_SECTIO_INVALID_SLICE_BOUNDS,
    ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH,
    ERR_TENSOR_EDGE_NOT_SHIFTED, ERR_TENSOR_EDGE_POLICY_INVALID, ERR_TENSOR_EDGE_RANK_MISMATCH,
    ERR_TENSOR_EDGE_READ_ONLY, ERR_TENSOR_EDGE_UNRESOLVED_READ, ERR_TENSOR_MATERIALIZE_UNRESOLVED,
    ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED, ERR_TRANSPOSE_RANK, tensor_dim_non_negative,
    tensor_flat_offset, tensor_shape_element_count,
};

// Local domain messages, grouped by op so each kernel's error surface is
// visible at a glance. `pub(crate)` = internal to this crate; the `pub`
// layernorm messages are part of the generated-code error surface.
// ── relu / sqrt / gelu ──
pub(crate) const ERR_RELU_NON_FINITE_INPUT: &str =
    "ReLU requires finite input; NaN or inf was given.";
pub(crate) const ERR_SQRT_NON_FINITE_INPUT: &str =
    "Sqrt requires finite input; NaN or inf was given.";
pub(crate) const ERR_SQRT_NEGATIVE_INPUT: &str = "Sqrt requires non-negative input.";
pub(crate) const ERR_GELU_NON_FINITE_INPUT: &str =
    "Gelu input must be finite; NaN or inf was given.";
// ── exp / log ──
pub(crate) const ERR_EXP_NON_FINITE_INPUT: &str = "Exp input must be finite; NaN or inf was given.";
pub(crate) const ERR_EXP_OVERFLOW: &str = "Exp overflow: output is non-finite.";
pub(crate) const ERR_LOG_NON_FINITE_INPUT: &str = "Log input must be finite; NaN or inf was given.";
pub(crate) const ERR_LOG_NON_POSITIVE_INPUT: &str = "Log requires positive input.";
pub(crate) const ERR_LOG_NON_FINITE_RESULT: &str = "Log produced non-finite result.";
// ── softmax ──
pub(crate) const ERR_SOFTMAX_NON_FINITE_INPUT: &str =
    "Softmax input must be finite; NaN or inf was given.";
pub(crate) const ERR_SOFTMAX_EMPTY_TENSOR: &str = "Softmax requires non-empty tensor.";
pub(crate) const ERR_SOFTMAX_RANK: &str = "Softmax requires rank-1 or rank-2 tensor.";
pub(crate) const ERR_SOFTMAX_CAUSAL_RANK: &str = "Causal softmax requires rank-2 to rank-4 tensor.";
pub(crate) const ERR_SOFTMAX_CAUSAL_EMPTY: &str = "Causal softmax requires positive dimensions.";
// ── crux_entropia ──
pub(crate) const ERR_CRUX_ENTROPIA_NON_FINITE_INPUT: &str =
    "Cross-entropy logits must be finite; NaN or inf was given.";
pub(crate) const ERR_CRUX_ENTROPIA_EMPTY_TENSOR: &str = "Cross-entropy requires non-empty tensor.";
pub(crate) const ERR_CRUX_ENTROPIA_TARGET_NON_FINITE: &str =
    "Cross-entropy targets must be finite; NaN or inf was given.";
pub(crate) const ERR_CRUX_ENTROPIA_TARGET_RANGE: &str = "Cross-entropy targets must be in [0, 1].";
pub(crate) const ERR_CRUX_ENTROPIA_SHAPE_MISMATCH: &str =
    "Cross-entropy logits and targets must have the same shape.";
pub(crate) const ERR_CRUX_ENTROPIA_RANK: &str = "Cross-entropy requires rank-1 or rank-2 tensor.";
// ── gather ──
pub(crate) const ERR_GATHER_RECEIVER_RANK: &str = "Gather requires a rank-2 table.";
pub(crate) const ERR_GATHER_ID_RANGE: &str = "Gather id is out of range for the table's rows.";
// ── layernorm (pub) ──
pub const ERR_LAYERNORM_NON_FINITE_INPUT: &str =
    "layernorm requires finite input; NaN or inf was given.";
pub const ERR_LAYERNORM_EMPTY_TENSOR: &str = "layernorm requires non-empty tensor.";
pub const ERR_LAYERNORM_RANK_TOO_HIGH: &str = "layernorm requires rank-1 or rank-2 tensor.";
pub const ERR_LAYERNORM_AXIS_OUT_OF_RANGE: &str = "layernorm axis out of range.";
pub const ERR_LAYERNORM_GAMMA_SHAPE_MISMATCH: &str =
    "layernorm gamma shape does not match input shape at normalization axis.";
pub const ERR_LAYERNORM_BETA_SHAPE_MISMATCH: &str =
    "layernorm beta shape does not match input shape at normalization axis.";
pub const ERR_LAYERNORM_GAMMA_NON_FINITE: &str =
    "layernorm gamma must be finite; NaN or inf was given.";
pub const ERR_LAYERNORM_BETA_NON_FINITE: &str =
    "layernorm beta must be finite; NaN or inf was given.";
pub const ERR_LAYERNORM_EPSILON_INVALID: &str = "layernorm epsilon must be > 0 and finite.";

#[must_use]
/// # Errors
/// Returns an error when the requested operation cannot be completed.
pub fn tensor_shape_has_element_count(shape: &[i64], actual: usize) -> bool {
    tensor_shape_element_count(shape) == Some(actual)
}

/// The `structa` count mismatch nothing handles: the conversion's own failure
/// with the counts the shape determines, in the conversion exit class (65),
/// exactly as the MIR runner reports it. The expected count is the shape's
/// dimension product; a product past `usize` is larger than any actual
/// buffer, so it is reported saturating.
///
/// # Panics
///
/// Always, with the runner's count-mismatch text.
pub fn conversion_count_mismatch(shape: &[i64], actual: usize) -> ! {
    let expected = shape
        .iter()
        .try_fold(1_usize, |product, &dim| {
            product.checked_mul(usize::try_from(dim).ok()?)
        })
        .unwrap_or(usize::MAX);
    crate::trap::fail_with(
        crate::contract::trap::EXIT_CONVERSION,
        format_args!("tensor conversion expected {expected} elements, got {actual}"),
    );
}

fn shape_dims(shape: &[i64]) -> Result<Vec<usize>, &'static str> {
    shape
        .iter()
        .map(|&dim| parse_non_negative(dim, ERR_NEGATIVE_DIM))
        .collect()
}

fn infer_shape_hole(
    shape: &[Option<i64>],
    element_count: usize,
    mismatch: &'static str,
) -> Result<Vec<i64>, &'static str> {
    let holes: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, dimension)| dimension.is_none().then_some(axis))
        .collect();
    if shape.iter().flatten().any(|dimension| *dimension < 0) {
        return Err(ERR_NEGATIVE_DIM);
    }
    if holes.is_empty() {
        return shape
            .iter()
            .map(|dimension| dimension.ok_or(ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED))
            .collect();
    }
    if holes.len() != 1 {
        return Err(ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED);
    }

    let hole = holes[0];
    let known_product = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, dimension)| (axis != hole).then_some(*dimension))
        .try_fold(1_usize, |product, dimension| {
            let dimension = usize::try_from(dimension?).ok()?;
            product.checked_mul(dimension)
        })
        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
    if known_product == 0 {
        return Err(ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED);
    }
    if !element_count.is_multiple_of(known_product) {
        return Err(mismatch);
    }
    let inferred =
        i64::try_from(element_count / known_product).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW)?;
    shape
        .iter()
        .enumerate()
        .map(|(axis, dimension)| {
            if axis == hole {
                Ok(inferred)
            } else {
                dimension.ok_or(ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED)
            }
        })
        .collect()
}

fn shape_dims_and_count<T>(shape: &[i64]) -> Result<(Vec<usize>, usize), &'static str> {
    let dims = shape_dims(shape)?;
    let count = checked_allocation_count::<T>(&dims)?;
    Ok((dims, count))
}

fn index_dims(indices: &[i64]) -> Result<Vec<usize>, &'static str> {
    indices
        .iter()
        .map(|&index| parse_non_negative(index, ERR_NEGATIVE_INDEX))
        .collect()
}

/// Run `f` over the parsed index without allocating for ordinary ranks: a
/// scalar `accipe`/`ponde` is on the hot path of every element loop, and the
/// index `Vec` was most of its cost. Every index is parsed (and a negative one
/// rejected) before `f` runs, so error precedence is unchanged.
fn with_index<R>(indices: &[i64], f: impl FnOnce(&[usize]) -> R) -> Result<R, &'static str> {
    const STACK_RANK: usize = 8;
    if indices.len() > STACK_RANK {
        return Ok(f(&index_dims(indices)?));
    }
    let mut parsed = [0_usize; STACK_RANK];
    for (slot, &index) in parsed.iter_mut().zip(indices) {
        *slot = parse_non_negative(index, ERR_NEGATIVE_INDEX)?;
    }
    Ok(f(&parsed[..indices.len()]))
}

fn parse_non_negative(value: i64, message: &'static str) -> Result<usize, &'static str> {
    if value < 0 {
        Err(message)
    } else {
        // SAFETY: guarded by non-negative check above.
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        Ok(value as usize)
    }
}

fn slice_bounds(start: i64, end: i64) -> Result<(usize, usize), &'static str> {
    let start = parse_non_negative(start, ERR_NEGATIVE_SLICE)?;
    let end = parse_non_negative(end, ERR_NEGATIVE_SLICE)?;
    if end < start {
        return Err(ERR_INVALID_SLICE_RANGE);
    }
    Ok((start, end))
}

fn tensor_data<T>(data: &Arc<Mutex<Vec<T>>>) -> MutexGuard<'_, Vec<T>> {
    match data.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The row-major flat offset of an index tuple over literal `dims`
/// (`((i0 · d1 + i1) · d2 + i2)`, additive accessor): what
/// [`Tensor::snapshot_flat`] images are indexed by.
///
/// This performs no per-axis check: a caller that has not proven every axis
/// index inside its own dimension uses [`flat_offset_checked`], because an
/// out-of-range axis can land on a valid flat offset of a different element
/// (`t[0, 3]` on a `[2, 3]` tensor is the offset of `t[1, 0]`).
#[inline]
#[must_use]
pub fn flat_offset(indices: &[i64], dims: &[i64]) -> i64 {
    let mut offset = 0i64;
    for (index, dim) in indices.iter().zip(dims) {
        offset = offset.saturating_mul(*dim).saturating_add(*index);
    }
    offset
}

/// [`flat_offset`] with the axes flagged in `unproven` checked against their
/// own dimension, so a snapshot read traps exactly where [`Tensor::index_get`]
/// does. Axes not flagged are proven in range by the caller and keep the
/// unchecked path.
///
/// # Panics
///
/// Panics with `ERR_ACCIPE_INVALID_INDEX` (the text `index_get` raises) when a
/// flagged axis index is negative or not below its dimension.
#[inline]
#[must_use]
pub fn flat_offset_checked(indices: &[i64], dims: &[i64], unproven: &[bool]) -> i64 {
    for ((index, dim), check) in indices.iter().zip(dims).zip(unproven) {
        assert!(
            !*check || (0..*dim).contains(index),
            "{ERR_ACCIPE_INVALID_INDEX}"
        );
    }
    flat_offset(indices, dims)
}

impl<T: Clone> Tensor<T> {
    /// The per-side layout admission shared by both loop-access paths (the
    /// pair path checks it for source and destination, the destination-only
    /// path for its one root): zero offset, no logical view, exactly
    /// row-major strides, and no zero stride (a zero extent can otherwise
    /// make a row-major layout carry a zero stride). Views, offset slices and
    /// stride tricks all decline here.
    ///
    /// PERF (p3-c): the row-major comparison is allocation-free —
    /// [`admits_row_major_strides`] recomputes each expected stride instead
    /// of building a `row_major_strides` Vec per admission (the old compare
    /// cost one allocation, memcmp, and deallocation per side, several per
    /// advance/initialize call).
    fn admits_dense_loop_side(tensor: &Self) -> bool {
        tensor.offset == 0
            && tensor.logical_view.is_none()
            && admits_row_major_strides(&tensor.strides, &tensor.shape)
            && tensor.strides.iter().all(|&stride| stride != 0)
    }

    /// One prompt destination-guard acquisition, shared by both loop-access
    /// paths: `None` on contention (the fast path declines rather than waits)
    /// and a recovered poisoned lock (a panicked body leaves its completed
    /// prefix writes in place, so the storage is still the truth).
    fn try_destination_guard(data: &Arc<Mutex<Vec<T>>>) -> Option<MutexGuard<'_, Vec<T>>> {
        match data.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        }
    }

    pub(crate) fn try_with_loop_access<'a>(
        source: &'a Self,
        destination: &'a mut Self,
        body: impl FnOnce(&mut TensorLoopAccess<'a, T>),
    ) -> bool {
        if source.shape != destination.shape
            || !Self::admits_dense_loop_side(source)
            || !Self::admits_dense_loop_side(destination)
            || Arc::ptr_eq(&source.data, &destination.data)
        {
            return false;
        }

        let Some(count) = checked_element_count_usize(&source.shape) else {
            return false;
        };
        let source_data = tensor_data(&source.data);
        let Some(destination_data) = Self::try_destination_guard(&destination.data) else {
            return false;
        };
        if source_data.len() < count || destination_data.len() < count {
            return false;
        }

        let mut access = TensorLoopAccess::new(source_data, destination_data, &source.shape);
        body(&mut access);
        true
    }

    /// PERF (n2-5): destination-only admission for unused-binder lane loops —
    /// one written tensor root, no source read, one storage guard. The
    /// admission is the pair path's per-side check
    /// ([`Self::admits_dense_loop_side`]) applied to the destination alone,
    /// declining promptly on `try_lock` contention; the body sees only
    /// [`TensorDestinationAccess`], which cannot read a source at all.
    pub(crate) fn try_with_destination_only<'a>(
        destination: &'a mut Self,
        body: impl FnOnce(&mut TensorDestinationAccess<'a, T>),
    ) -> bool {
        if !Self::admits_dense_loop_side(destination) {
            return false;
        }
        let Some(count) = checked_element_count_usize(&destination.shape) else {
            return false;
        };
        let Some(destination_data) = Self::try_destination_guard(&destination.data) else {
            return false;
        };
        if destination_data.len() < count {
            return false;
        }

        let mut access = TensorDestinationAccess::new(destination_data, &destination.shape);
        body(&mut access);
        true
    }

    /// Duplicate the tensor into independently owned storage.
    ///
    /// The shape, strides, offset, and logical view are preserved, while the
    /// complete backing buffer receives a fresh allocation. This retains the
    /// tensor's view behavior without sharing writes with the source.
    #[must_use]
    pub fn deep_copy(&self) -> Self {
        Self {
            data: Arc::new(Mutex::new(tensor_data(&self.data).clone())),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: self.offset,
            logical_view: self.logical_view.clone(),
        }
    }
}

fn acquire_layernorm_reads<'a>(
    input: &'a Tensor<f32>,
    gamma: Option<&'a Tensor<f32>>,
    beta: Option<&'a Tensor<f32>>,
) -> Result<LayerNormReads<'a>, &'static str> {
    let tensors = [Some(input), gamma, beta];
    let mut owned: [Option<Vec<f32>>; 3] = std::array::from_fn(|_| None);
    let mut storage_keys = [None; 3];
    let mut seen_keys = [None; 3];
    let counts =
        std::array::from_fn(|position| tensors[position].map(|tensor| tensor.element_count()));
    let mut standard_slots = Vec::with_capacity(3);

    // Materialize every view and every repeated storage before taking any
    // long-lived standard-layout guard; planata may itself lock that storage.
    for (position, tensor) in tensors.iter().enumerate() {
        let Some(tensor) = tensor else {
            continue;
        };
        if tensor.has_unresolved_edge() {
            return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
        }
        let key = Arc::as_ptr(&tensor.data) as usize;
        let repeated = seen_keys[..position].contains(&Some(key));
        seen_keys[position] = Some(key);
        if !Tensor::admits_dense_loop_side(tensor) || repeated {
            owned[position] = Some(tensor.planata()?);
        } else {
            storage_keys[position] = Some(key);
            standard_slots.push((key, position));
        }
    }

    standard_slots.sort_unstable_by_key(|(key, _)| *key);
    let mut guards = Vec::with_capacity(standard_slots.len());
    for (key, position) in standard_slots {
        let tensor = tensors[position].expect("standard slot has a tensor");
        let guard = tensor_data(&tensor.data);
        if guard.len() < tensor.element_count() {
            return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
        }
        guards.push((key, guard));
    }
    Ok(LayerNormReads {
        owned,
        storage_keys,
        counts,
        guards,
    })
}

impl<T: Clone + Default> Tensor<T> {
    fn logical_read(&self) -> Result<LogicalRead<'_, T>, &'static str> {
        if self.has_unresolved_edge() {
            return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
        }
        if Self::admits_dense_loop_side(self) {
            let count = self.element_count();
            let guard = tensor_data(&self.data);
            if guard.len() < count {
                return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
            }
            return Ok(LogicalRead::Borrowed { guard, count });
        }
        self.planata().map(LogicalRead::Owned)
    }

    /// PERF: the many-tensor admission behind [`TensorLaneSet::try_with`].
    ///
    /// Every written tensor and every dense read takes one storage guard for
    /// the whole loop (`try_lock`, declining on contention). A read that is
    /// not dense (a view, an offset slice, a strided layout) is snapshotted
    /// once into an owned row-major copy, which is exactly what per-element
    /// reads would observe because no written tensor shares its storage.
    /// Declines for a shape mismatch, a written tensor that is not dense, any
    /// storage shared with a written tensor, two dense reads over one
    /// storage, or a snapshot that cannot be read.
    // The written tensors are taken by value only so the call site must hold
    // them exclusively for the loop; admission itself needs shared access.
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn try_with_lane_set<const R: usize, const W: usize>(
        reads: [&Self; R],
        writes: [&mut Self; W],
        body: impl for<'g> FnOnce([LaneRead<'g, T>; R], [LaneWrite<'g, T>; W]),
    ) -> bool {
        if R == 0 || W == 0 {
            return false;
        }
        let shape: &[usize] = &reads[0].shape;
        let Some(count) = checked_element_count_usize(shape) else {
            return false;
        };
        let aliases_a_write = |tensor: &Self| {
            writes
                .iter()
                .any(|write| Arc::ptr_eq(&tensor.data, &write.data))
        };
        for (position, write) in writes.iter().enumerate() {
            if write.shape != shape
                || !Self::admits_dense_loop_side(write)
                || writes[..position]
                    .iter()
                    .any(|earlier| Arc::ptr_eq(&earlier.data, &write.data))
            {
                return false;
            }
        }
        // Views are read in full, in row order, before any guard exists: a
        // snapshot takes the view's own lock, which a held guard on the same
        // storage would deadlock.
        let mut snapshots: Vec<Option<Vec<T>>> = Vec::with_capacity(R);
        for (position, read) in reads.iter().enumerate() {
            if read.shape != shape || aliases_a_write(read) {
                return false;
            }
            if Self::admits_dense_loop_side(read) {
                if reads[..position]
                    .iter()
                    .any(|earlier| Arc::ptr_eq(&earlier.data, &read.data))
                {
                    return false;
                }
                snapshots.push(None);
            } else {
                match read.planata() {
                    Ok(values) if values.len() == count => snapshots.push(Some(values)),
                    _ => return false,
                }
            }
        }
        let mut read_guards: Vec<Option<MutexGuard<'_, Vec<T>>>> = Vec::with_capacity(R);
        for (read, snapshot) in reads.iter().zip(&snapshots) {
            if snapshot.is_some() {
                read_guards.push(None);
                continue;
            }
            let Some(guard) = Self::try_destination_guard(&read.data) else {
                return false;
            };
            if guard.len() < count {
                return false;
            }
            read_guards.push(Some(guard));
        }
        let mut write_guards: Vec<MutexGuard<'_, Vec<T>>> = Vec::with_capacity(W);
        for write in &writes {
            let Some(guard) = Self::try_destination_guard(&write.data) else {
                return false;
            };
            if guard.len() < count {
                return false;
            }
            write_guards.push(guard);
        }

        let read_slots: [LaneRead<'_, T>; R] = std::array::from_fn(|position| {
            let data: &[T] = match (&snapshots[position], &read_guards[position]) {
                (Some(values), _) => values,
                (None, Some(guard)) => guard,
                (None, None) => unreachable!("every read has a snapshot or a guard"),
            };
            LaneRead::new(data, shape)
        });
        let mut remaining = write_guards.iter_mut();
        let write_slots: [LaneWrite<'_, T>; W] = std::array::from_fn(|_| {
            let guard = remaining.next().expect("one guard per written tensor");
            LaneWrite::new(guard, shape)
        });
        body(read_slots, write_slots);
        true
    }

    pub(crate) fn linea(data: Vec<T>) -> Self {
        let shape = vec![data.len()];
        Self::from_contiguous(data, shape)
    }

    /// Whole-value equality: equal shapes and equal elements. NaN equals nothing,
    /// so a tensor holding one is not equal to itself; a differing shape is
    /// `false`, never an error. A tensor with an unresolved shifted edge has no
    /// readable value and is not equal to anything.
    #[must_use]
    pub fn aequalis(&self, other: &Tensor<T>) -> bool
    where
        T: PartialEq,
    {
        if self.shape != other.shape {
            return false;
        }
        match (self.planata(), other.planata()) {
            (Ok(left), Ok(right)) => left == right,
            _ => false,
        }
    }

    /// Rank-0 tensor: one default-initialized element slot.
    #[must_use]
    pub fn vacua() -> Self {
        Self::from_contiguous(vec![T::default()], Vec::new())
    }

    /// Element count (`prod(shape)`): `longitudo` is the count on every
    /// collection (operator ruling 2026-10-15, Q-X1). The rank is [`Self::rank`].
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        // SAFETY: element count fits in i64 for practical use.
        #[allow(clippy::cast_possible_wrap)]
        let count = self.element_count() as i64;
        count
    }

    /// Rank: the number of extents (axes).
    #[must_use]
    pub fn rank(&self) -> i64 {
        // SAFETY: shape length fits in i64 for practical use.
        #[allow(clippy::cast_possible_wrap)]
        let rank = self.shape.len() as i64;
        rank
    }

    #[must_use]
    pub fn magnitudines(&self) -> Vec<i64> {
        // SAFETY: each dimension fits in i64 for practical tensor shapes.
        self.shape
            .iter()
            .map(|&d| {
                #[allow(clippy::cast_possible_wrap)]
                let d = d as i64;
                d
            })
            .collect()
    }

    #[must_use]
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn element_count(&self) -> usize {
        element_count_usize(&self.shape)
    }

    /// Create a new tensor filled with the given value.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any dimension is negative or the element count overflows.
    pub fn crea(shape: &[i64], fill: T) -> Result<Self, &'static str> {
        let (dims, count) = shape_dims_and_count::<T>(shape)?;
        Ok(Self::from_contiguous(vec![fill; count], dims))
    }

    /// Create a tensor from data and shape.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any dimension is negative or if the data length does
    /// not match the shape element count.
    pub fn structa(data: Vec<T>, shape: &[i64]) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        if !tensor_shape_has_element_count(shape, data.len()) {
            return Err("tensor element count does not match shape");
        }
        Ok(Self::from_contiguous(data, dims))
    }

    /// Create a tensor from a flat buffer while resolving at most one shape hole.
    ///
    /// A hole is inferred only when the supplied element count determines an
    /// exact, unique non-negative extent. Multiple holes and zero known product
    /// remain ambiguous, including an empty buffer.
    ///
    /// # Errors
    ///
    /// Returns an error for negative dimensions, an ambiguous hole, or a data
    /// count that does not match the resolved shape.
    pub fn structa_with_holes(data: Vec<T>, shape: &[Option<i64>]) -> Result<Self, &'static str> {
        let resolved = infer_shape_hole(
            shape,
            data.len(),
            "tensor element count does not match shape",
        )?;
        Self::structa(data, &resolved)
    }

    /// PERF: the one logical row-major walk. Every flattening consumer —
    /// `planata` collects, the exact-integer sum folds — visits elements
    /// through this method, so the storage lock strategy, the edge checks and
    /// the odometer order exist exactly once and can never drift apart. The
    /// sink receives each logical element in the order `planata` yields it;
    /// returning `Err` aborts the walk with that error.
    fn walk_logical_elements(
        &self,
        mut sink: impl FnMut(&T) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if self.has_unresolved_edge() {
            return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
        }
        let count = self.element_count();
        if self.is_standard_layout() {
            for value in &tensor_data(&self.data)[..count] {
                sink(value)?;
            }
            return Ok(());
        }
        let mut index = vec![0_usize; self.shape.len()];
        let Some(logical_view) = &self.logical_view else {
            // Strides-only view: one lock for the whole walk, offsets from the
            // same checked arithmetic as `offset_for_layout`.
            let data = tensor_data(&self.data);
            for _ in 0..count {
                let Some(offset) =
                    offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                else {
                    return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
                };
                let Some(value) = data.get(offset) else {
                    return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
                };
                sink(value)?;
                advance_odometer(&mut index, &self.shape);
            }
            return Ok(());
        };
        // PERF: a view made only of resolved built-in `shift` layers (the
        // stencil neighbour view: `t.shift(..).edge<via wrap>()`) maps each axis
        // independently, so the whole walk is one lock and one table lookup
        // per element instead of per-element coordinate vectors and locks.
        if let Some(walked) = self.walk_builtin_shift_view(logical_view, count, &mut sink) {
            return walked;
        }
        // View layers remap coordinates (and custom policies re-enter the
        // buffer lock inside their callbacks), so reads stay per element on
        // the existing layer machinery; only the ordinal walk is hoisted.
        let layer_count = logical_view.layers.len();
        for _ in 0..count {
            let value = self
                .read_through_layers(logical_view, layer_count, &index)?
                .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
            sink(&value)?;
            advance_odometer(&mut index, &self.shape);
        }
        Ok(())
    }

    /// Flatten logical values in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error when an unresolved shifted optional element or an
    /// invalid custom edge-policy coordinate would become a plain value.
    pub fn planata(&self) -> Result<Vec<T>, &'static str> {
        #[cfg(test)]
        PLANATA_CALLS.with(|calls| calls.set(calls.get() + 1));
        if self.has_unresolved_edge() {
            return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
        }
        if let Some(view) = &self.logical_view
            && let Some(values) = self.collect_builtin_shift_view(view)
        {
            return Ok(values);
        }
        let count = self.element_count();
        let mut values = Vec::with_capacity(count);
        self.walk_logical_elements(|value| {
            values.push(value.clone());
            Ok(())
        })?;
        Ok(values)
    }

    /// Gather rows of a rank-2 table by rank-1 ids: row `i` of the result is
    /// row `ids[i]` of the table and the result shape is
    /// `[ids.len(), columns]`, mirroring the MIR runner's `gather`.
    ///
    /// # Errors
    /// Returns an error when the receiver is not rank two, an id falls
    /// outside `0..rows`, or the flat read fails.
    pub fn gather(&self, ids: &[i64]) -> Result<Self, &'static str> {
        if self.rank() != 2 {
            return Err(ERR_GATHER_RECEIVER_RANK);
        }
        let [rows, columns] = self.shape.as_slice() else {
            return Err(ERR_GATHER_RECEIVER_RANK);
        };
        // PERF: the requested-row fast path. A standard-layout table borrows
        // its storage under one guard and only the requested rows are copied;
        // a view table snapshots through the shared logical read exactly as a
        // full `planata` did. The read errors before any id is inspected, so
        // the error precedence of the flat copy is unchanged.
        let read = self.logical_read()?;
        let flat = read.as_slice();
        let mut data = Vec::with_capacity(ids.len() * *columns);
        for &id in ids {
            let Ok(row) = usize::try_from(id) else {
                return Err(ERR_GATHER_ID_RANGE);
            };
            if row >= *rows {
                return Err(ERR_GATHER_ID_RANGE);
            }
            let base = row * *columns;
            data.extend_from_slice(&flat[base..base + *columns]);
        }
        // SAFETY: each dimension fits in i64 for practical tensor shapes.
        #[allow(clippy::cast_possible_wrap)]
        let picked = ids.len() as i64;
        // SAFETY: each dimension fits in i64 for practical tensor shapes.
        #[allow(clippy::cast_possible_wrap)]
        let columns_i64 = *columns as i64;
        Self::structa(data, &[picked, columns_i64])
    }

    /// Reshape the tensor without copying its backing storage.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any dimension is negative, if the element count does
    /// not match the new shape, or if the logical order cannot be represented
    /// by strides alone.
    pub fn forma(&self, shape: &[i64]) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        if !tensor_shape_has_element_count(shape, self.element_count()) {
            return Err(ERR_FORMA_RESHAPE_COUNT);
        }
        let strides = reshape_view_strides(&self.shape, &self.strides, &dims)
            .ok_or(ERR_FORMA_LAYOUT_NOT_VIEWABLE)?;
        let logical_view = self.append_view_layer(TensorViewLayer::Reshape {
            input_shape: self.shape.clone(),
            output_shape: dims.clone(),
        });
        Ok(Self::view(
            Arc::clone(&self.data),
            dims,
            strides,
            self.offset,
            logical_view,
        ))
    }

    /// Reshape after inferring a single extent from this tensor's element count.
    ///
    /// # Errors
    ///
    /// Returns an error for negative dimensions, an ambiguous hole, a count
    /// mismatch, or a layout that cannot represent the requested view.
    pub fn forma_with_holes(&self, shape: &[Option<i64>]) -> Result<Self, &'static str> {
        let resolved = infer_shape_hole(shape, self.element_count(), ERR_FORMA_RESHAPE_COUNT)?;
        self.forma(&resolved)
    }

    /// Read the value at the given indices.
    ///
    /// Returns `Ok(None)` for in-bounds indices that fall within a view gap.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any index is negative.
    pub fn accipe(&self, indices: &[i64]) -> Result<Option<T>, &'static str> {
        with_index(indices, |index| self.read_logical_index(index))?
    }

    /// The failable method form `t.accipe(idx)`: the element, or the runner's
    /// text error for a negative, out-of-bounds or view-gap index. The `Option`
    /// layer is kept so the call shape matches `accipe`; it is always `Some`.
    ///
    /// # Errors
    ///
    /// Returns `Err(ERR_ACCIPE_INVALID_INDEX)` when no element is readable.
    pub fn accipe_checked(&self, indices: &[i64]) -> Result<Option<T>, &'static str> {
        match self.accipe(indices) {
            Ok(Some(value)) => Ok(Some(value)),
            _ => Err(ERR_ACCIPE_INVALID_INDEX),
        }
    }

    /// Write a value at the given indices.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any index is negative or out of bounds.
    pub fn ponde(&mut self, indices: &[i64], value: T) -> Result<(), &'static str> {
        if self.logical_view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        let offset = with_index(indices, |index| self.offset_for_index(index))?
            .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
        tensor_data(&self.data)[offset] = value;
        Ok(())
    }

    /// One lock, then the tensor's logical image as a flat row-major
    /// `Vec` — the snapshot a proof-licensed read region reads unchecked
    /// (additive accessor; fusion receipts perf-2026-11-04, increment 2).
    /// `None` for gapped or exotic layouts, where a flat offset is not the
    /// logical position: the caller keeps its checked reads.
    #[must_use]
    pub fn snapshot_flat(&self) -> Option<Vec<T>> {
        if !self.is_standard_layout() {
            return None;
        }
        let count = self.element_count();
        let data = tensor_data(&self.data);
        Some(data[..count].to_vec())
    }

    /// Borrow the tensor's dense row-major storage for a read region: one
    /// guard, the admitted shape and a linear read, with no snapshot copy.
    ///
    /// `None` when the tensor is not a dense loop side (a view, an offset
    /// slice, non-row-major or zero strides), when the storage lock is held
    /// elsewhere (the fast path declines rather than waits), or when the
    /// backing store is shorter than the element count. A poisoned lock is
    /// recovered, as every other read accessor does.
    #[must_use]
    pub fn try_read_dense(&self) -> Option<DenseRead<'_, T>> {
        if !Self::admits_dense_loop_side(self) {
            return None;
        }
        let count = self.element_count();
        let data = match self.data.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return None,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        };
        if data.len() < count {
            return None;
        }
        Some(DenseRead::new(data, &self.shape))
    }

    /// Whether two tensors share one storage (additive accessor): the
    /// runtime aliasing guard of a read region, which declines its fast
    /// body when a mutable parameter could write the snapshot's origin.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    /// Index-form read (`t[i]`): the element, or a FATAL fault.
    ///
    /// The index form has no error channel (K11-c); every target traps with
    /// the same text as the runner's `runner_tensor_accipe_invalid_index`.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_ACCIPE_INVALID_INDEX` when the index is negative, out
    /// of bounds, or falls in a view gap.
    #[must_use]
    pub fn index_get(&self, indices: &[i64]) -> T {
        match self.accipe(indices) {
            Ok(Some(value)) => value,
            _ => panic!("{ERR_ACCIPE_INVALID_INDEX}"),
        }
    }

    /// Index-form store (`t[i] ← v`): stores, or a FATAL fault.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_PONDE_INVALID_INDEX` (the runner's
    /// `runner_tensor_ponde_invalid_index` text) when the store fails.
    pub fn index_set(&mut self, indices: &[i64], value: T) {
        assert!(
            self.ponde(indices, value).is_ok(),
            "{ERR_PONDE_INVALID_INDEX}"
        );
    }

    /// Replace every element in the tensor with one value.
    ///
    /// # Errors
    ///
    /// Returns an error when the logical offsets are invalid or the tensor is
    /// a shifted or resolved edge view, which is read-only.
    pub fn reple(&mut self, value: T) -> Result<(), &'static str> {
        if self.logical_view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        let count = self.element_count();
        if self.is_standard_layout() {
            // The logical image is `data[..count]`; a truncated `sectio` view
            // still shares trailing slots with its parent, so never fill past
            // `count` even though the layout is row-major from zero.
            tensor_data(&self.data)[..count].fill(value);
            return Ok(());
        }
        // Strides-only view: validate every logical offset first (no element
        // is written on error, matching the old offset-table behavior), then
        // write under one lock in row-major order.
        let mut index = vec![0_usize; self.shape.len()];
        for _ in 0..count {
            if offset_for_layout(&index, &self.shape, &self.strides, self.offset).is_none() {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            advance_odometer(&mut index, &self.shape);
        }
        let mut data = tensor_data(&self.data);
        for _ in 0..count.saturating_sub(1) {
            let offset = offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
            data[offset] = value.clone();
            advance_odometer(&mut index, &self.shape);
        }
        if count > 0 {
            let offset = offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
            data[offset] = value;
        }
        Ok(())
    }

    /// Copy every logical value of `source` through this tensor's strides into
    /// its existing storage (`target ⇇ source`).
    ///
    /// The destination keeps its allocation: every handle that shares its
    /// storage observes the new values. The source is read in full before the
    /// first write, so a source that shares storage with the destination (a
    /// view of it) copies the values it held when the call began.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the shapes differ, when this tensor is a shifted or
    /// resolved edge view (read-only), or when `source` holds an unresolved
    /// optional element or an invalid edge-policy coordinate. No element is
    /// written on error.
    pub fn write_values(&mut self, source: &Tensor<T>) -> Result<(), &'static str> {
        if self.logical_view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        if self.shape != source.shape {
            return Err(ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH);
        }
        // PERF: ordered-lock fast path. A non-aliasing standard-layout source
        // borrows its storage and the values move straight from its guard — no
        // full-table snapshot copy runs first. The two guards are taken in
        // storage-address order, so two concurrent copies in opposite
        // directions cannot deadlock. An aliased or nonstandard source keeps
        // the snapshot contract: read in full before the first write.
        if !self.shares_storage_with(source) && Tensor::admits_dense_loop_side(source) {
            let count = source.element_count();
            let source_key = Arc::as_ptr(&source.data) as usize;
            let destination_key = Arc::as_ptr(&self.data) as usize;
            let (source_guard, mut destination_guard) = if destination_key < source_key {
                let destination = tensor_data(&self.data);
                let source = tensor_data(&source.data);
                (source, destination)
            } else {
                let source = tensor_data(&source.data);
                let destination = tensor_data(&self.data);
                (source, destination)
            };
            if source_guard.len() < count {
                return Err(ERR_TENSOR_EDGE_UNRESOLVED_READ);
            }
            if self.is_standard_layout() {
                // The logical image is the buffer prefix: one slice move.
                let target = destination_guard
                    .get_mut(..count)
                    .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
                target.clone_from_slice(&source_guard[..count]);
                return Ok(());
            }
            // Strided destination: validate every offset against the buffer
            // before the first write, so an error leaves the destination
            // untouched, then write through an odometer reading the borrowed
            // source.
            let mut index = vec![0_usize; self.shape.len()];
            for _ in 0..count {
                if offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                    .is_none_or(|offset| offset >= destination_guard.len())
                {
                    return Err(ERR_INDEX_OUT_OF_BOUNDS);
                }
                advance_odometer(&mut index, &self.shape);
            }
            index.fill(0);
            for value in source_guard[..count].iter().cloned() {
                let offset = offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                    .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
                destination_guard[offset] = value;
                advance_odometer(&mut index, &self.shape);
            }
            return Ok(());
        }
        let values = source.planata()?;
        let mut data = tensor_data(&self.data);
        if self.is_standard_layout() {
            // The logical image is the buffer prefix: one slice move.
            let target = data
                .get_mut(..values.len())
                .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
            for (slot, value) in target.iter_mut().zip(values) {
                *slot = value;
            }
            return Ok(());
        }
        // Strided destination: validate every offset against the buffer
        // before the first write, so an error leaves the destination
        // untouched, then write through an odometer with no per-element
        // allocation.
        let mut index = vec![0_usize; self.shape.len()];
        for _ in 0..values.len() {
            if offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                .is_none_or(|offset| offset >= data.len())
            {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            advance_odometer(&mut index, &self.shape);
        }
        index.fill(0);
        for value in values {
            let offset = offset_for_layout(&index, &self.shape, &self.strides, self.offset)
                .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
            data[offset] = value;
            advance_odometer(&mut index, &self.shape);
        }
        Ok(())
    }

    /// Elementwise lift over two tensors of one shape: `map(self[i], other[i])`
    /// for every element, keeping the shape.
    ///
    /// # Callback precondition
    ///
    /// `map` runs while both operand reads are alive — guards over
    /// standard-layout storage, snapshots for views and repeated storages. It
    /// receives owned element values and must not itself access tensor
    /// storage: reading or writing an operand captured in the closure would
    /// lock a mutex the lift already holds.
    ///
    /// # Errors
    ///
    /// Returns an error when the shapes differ or either operand has an
    /// unresolved edge.
    pub fn lift_with<B, R>(
        &self,
        other: &Tensor<B>,
        map: impl Fn(T, B) -> R,
    ) -> Result<Tensor<R>, &'static str>
    where
        B: Clone + Default,
        R: Clone + Default,
    {
        if self.shape != other.shape {
            return Err(ERR_BROADCAST_SHAPE);
        }
        let (left, right) = acquire_logical_reads2(self, other)?;
        let mut data = Vec::with_capacity(left.as_slice().len());
        for (a, b) in left
            .as_slice()
            .iter()
            .cloned()
            .zip(right.as_slice().iter().cloned())
        {
            data.push(map(a, b));
        }
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// [`Tensor::lift_with`] over three tensors of one shape.
    ///
    /// # Callback precondition
    ///
    /// `map` runs while all three operand reads are alive — guards over
    /// standard-layout storage, snapshots for views and repeated storages. It
    /// receives owned element values and must not itself access tensor
    /// storage: reading or writing an operand captured in the closure would
    /// lock a mutex the lift already holds.
    ///
    /// # Errors
    ///
    /// Returns an error when the shapes differ or an operand has an unresolved
    /// edge.
    pub fn lift_with3<B, C, R>(
        &self,
        second: &Tensor<B>,
        third: &Tensor<C>,
        map: impl Fn(T, B, C) -> R,
    ) -> Result<Tensor<R>, &'static str>
    where
        B: Clone + Default,
        C: Clone + Default,
        R: Clone + Default,
    {
        if self.shape != second.shape || self.shape != third.shape {
            return Err(ERR_BROADCAST_SHAPE);
        }
        let (a, b, c) = acquire_logical_reads3(self, second, third)?;
        let mut data = Vec::with_capacity(a.as_slice().len());
        for ((a, b), c) in a
            .as_slice()
            .iter()
            .cloned()
            .zip(b.as_slice().iter().cloned())
            .zip(c.as_slice().iter().cloned())
        {
            data.push(map(a, b, c));
        }
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// Element-wise conversion preserving shape metadata.
    ///
    /// Codegen supplies the per-element map so tensor `↦` mirrors scalar conversio
    /// rules (widening casts, fractus→numerus truncation, and so on).
    ///
    /// # Callback precondition
    ///
    /// `map` runs while the source read is alive — a guard over standard-layout
    /// storage, a snapshot for a view. It receives owned element values and
    /// must not itself access tensor storage: reading or writing the source
    /// captured in the closure would lock a mutex the conversion already
    /// holds.
    ///
    /// # Errors
    ///
    /// Returns an error when the source view contains an unresolved optional
    /// element or a custom edge policy produces an invalid coordinate.
    pub fn convert_elements<B, F>(&self, map: F) -> Result<Tensor<B>, &'static str>
    where
        B: Clone + Default,
        F: Fn(T) -> B,
    {
        let read = self.logical_read()?;
        let elems: Vec<B> = read.as_slice().iter().cloned().map(map).collect();
        Ok(Tensor::from_contiguous(elems, self.shape.clone()))
    }

    /// Fallibly transform every element in row-major logical order.
    ///
    /// # Errors
    ///
    /// Returns an error when the source view contains an unresolved optional
    /// element, a custom edge policy produces an invalid coordinate, or `map`
    /// fails on an element.
    pub fn try_convert_elements<B, F>(&self, map: F) -> Result<Tensor<B>, String>
    where
        B: Clone + Default,
        F: Fn(T) -> Result<B, String>,
    {
        let read = self.logical_read().map_err(str::to_owned)?;
        let elems: Vec<B> = read
            .as_slice()
            .iter()
            .cloned()
            .map(map)
            .collect::<Result<Vec<B>, String>>()?;
        Ok(Tensor::from_contiguous(elems, self.shape.clone()))
    }

    /// View a contiguous slice along axis 0 from `start` (inclusive) to `end` (exclusive).
    ///
    /// # Errors
    ///
    /// Returns `Err` if bounds are negative, `end < start`, or `end` exceeds
    /// the first dimension.
    pub fn sectio(&self, start: i64, end: i64) -> Result<Self, &'static str> {
        self.sectio_strided(start, end, 1)
    }

    /// View an axis-0 slice with a positive step.
    ///
    /// # Errors
    ///
    /// Returns `Err` if bounds are negative, `end < start`, the range exceeds
    /// the first dimension, or `step` is not positive.
    pub fn sectio_strided(&self, start: i64, end: i64, step: i64) -> Result<Self, &'static str> {
        if step <= 0 {
            return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
        }
        let (start, end) = slice_bounds(start, end)?;
        if self.shape.is_empty() || end > self.shape[0] {
            return Err(ERR_INDEX_OUT_OF_BOUNDS);
        }
        let step = usize::try_from(step).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW)?;
        let range_len = end - start;
        let first_dim = range_len / step + usize::from(range_len % step != 0);
        let stride = self.strides[0]
            .checked_mul(step)
            .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        let offset = self
            .offset
            .checked_add(
                start
                    .checked_mul(self.strides[0])
                    .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
            )
            .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        let mut shape = self.shape.clone();
        shape[0] = first_dim;
        let mut strides = self.strides.clone();
        strides[0] = stride;
        let logical_view = self.append_view_layer(TensorViewLayer::SliceAxisZero {
            input_shape: self.shape.clone(),
            start,
            step,
        });
        Ok(Self::view(
            Arc::clone(&self.data),
            shape,
            strides,
            offset,
            logical_view,
        ))
    }

    /// View a slice on every axis at once, dropping the axes asked to go.
    ///
    /// `starts`, `ends`, `steps`, `keeps` and `inclusives` each carry one entry
    /// per axis. A kept axis contributes `ceil((end_eff - start) / step)`
    /// elements with `stride[axis] * step`; a dropped axis contributes no
    /// extent or stride and only advances the base offset to its `start`
    /// element. `end_eff` is `end + 1` when the axis is inclusive, so an
    /// exclusive range matches `sectio_strided`.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the five lists disagree with each other or with the
    /// rank, a start or end is negative, `end_eff < start`, a step is not
    /// positive, a bound exceeds its axis, a dropped axis starts past its
    /// extent, or the layout arithmetic overflows.
    pub fn sectio_nd_strided(
        &self,
        starts: &[i64],
        ends: &[i64],
        steps: &[i64],
        keeps: &[bool],
        inclusives: &[bool],
    ) -> Result<Self, &'static str> {
        let rank = self.shape.len();
        if starts.len() != rank
            || ends.len() != rank
            || steps.len() != rank
            || keeps.len() != rank
            || inclusives.len() != rank
        {
            return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
        }
        let mut shape = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        let mut offset = self.offset;
        for axis in 0..rank {
            let step = steps[axis];
            if step <= 0 {
                return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
            }
            let end_eff = ends[axis]
                .checked_add(i64::from(inclusives[axis]))
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            let (start, end) = slice_bounds(starts[axis], end_eff)?;
            if end > self.shape[axis] || (!keeps[axis] && start >= self.shape[axis]) {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            let step = usize::try_from(step).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW)?;
            let axis_stride = self.strides[axis];
            offset = offset
                .checked_add(
                    start
                        .checked_mul(axis_stride)
                        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                )
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            if keeps[axis] {
                let range_len = end - start;
                let extent = range_len / step + usize::from(range_len % step != 0);
                shape.push(extent);
                strides.push(
                    axis_stride
                        .checked_mul(step)
                        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                );
            }
        }
        Ok(Self::view(
            Arc::clone(&self.data),
            shape,
            strides,
            offset,
            None,
        ))
    }

    /// Index-form multi-axis slice (`t[a:b, c, …]`): the view, or a FATAL fault.
    ///
    /// The slice form has no error channel; every target traps instead.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_SECTIO_INVALID_SLICE_BOUNDS` when a step is not
    /// positive or the lists disagree with the rank, and with
    /// `ERR_INDEX_OUT_OF_BOUNDS` for every other invalid bound.
    #[must_use]
    pub fn index_slice_nd(
        &self,
        starts: &[i64],
        ends: &[i64],
        steps: &[i64],
        keeps: &[bool],
        inclusives: &[bool],
    ) -> Tensor<T> {
        match self.sectio_nd_strided(starts, ends, steps, keeps, inclusives) {
            Ok(view) => view,
            Err(error) => {
                let message = if error == ERR_SECTIO_INVALID_SLICE_BOUNDS {
                    ERR_SECTIO_INVALID_SLICE_BOUNDS
                } else {
                    ERR_INDEX_OUT_OF_BOUNDS
                };
                panic!("{message}");
            }
        }
    }

    /// Explicitly expand or insert axes as a zero-copy broadcast view.
    ///
    /// Source axes are matched to target axes in order. Exact extents are
    /// preferred; source extents of one may stretch with a zero stride, and
    /// unmatched target axes are inserted with a zero stride. If several
    /// exact mappings are possible, the rightmost mapping is chosen.
    ///
    /// # Errors
    ///
    /// Returns `Err` if a dimension is negative, the target element count
    /// overflows, or no ordered source-axis mapping satisfies the target shape.
    pub fn expanded(&self, shape: &[i64]) -> Result<Self, &'static str> {
        let shape = shape_dims(shape)?;
        checked_element_count_usize(&shape).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        let (strides, target_to_source) = expanded_view_layout(&self.shape, &self.strides, &shape)?;
        let logical_view = self.append_view_layer(TensorViewLayer::Expanded {
            input_shape: self.shape.clone(),
            target_to_source,
        });
        Ok(Self::view(
            Arc::clone(&self.data),
            shape,
            strides,
            self.offset,
            logical_view,
        ))
    }

    /// Expand a view with holes filled from the statically resolved result shape.
    ///
    /// # Errors
    ///
    /// Returns an error when a requested extent disagrees with the witness,
    /// either shape contains a negative extent, or the expansion is invalid.
    pub fn expanded_with_witness(
        &self,
        shape: &[Option<i64>],
        expected_shape: &[i64],
    ) -> Result<Self, &'static str> {
        if shape.len() != expected_shape.len() {
            return Err(ERR_BROADCAST_SHAPE);
        }
        let resolved: Vec<i64> = shape
            .iter()
            .zip(expected_shape)
            .map(|(requested, &expected)| {
                if expected < 0 {
                    return Err(ERR_NEGATIVE_DIM);
                }
                match requested {
                    Some(requested) if *requested < 0 => Err(ERR_NEGATIVE_DIM),
                    Some(requested) if *requested != expected => Err(ERR_BROADCAST_SHAPE),
                    Some(requested) => Ok(*requested),
                    None => Ok(expected),
                }
            })
            .collect::<Result<_, _>>()?;
        self.expanded(&resolved)
    }

    /// Displace each logical read coordinate while retaining the same storage.
    ///
    /// # Errors
    ///
    /// Returns an error when the offset rank differs from the tensor rank.
    pub fn shift(&self, offsets: &[i64]) -> Result<Self, &'static str> {
        if offsets.len() != self.shape.len() {
            return Err(ERR_TENSOR_EDGE_RANK_MISMATCH);
        }
        let descriptor =
            TensorEdgeDescriptor::shifted(offsets.iter().copied().map(i128::from).collect());
        let mut logical_view = self
            .logical_view
            .clone()
            .unwrap_or_else(|| TensorLogicalView {
                base_shape: self.shape.clone(),
                base_strides: self.strides.clone(),
                base_offset: self.offset,
                layers: Vec::new(),
            });
        logical_view.layers.push(TensorViewLayer::Shift {
            shape: self.shape.clone(),
            descriptor,
        });
        Ok(Self::view(
            Arc::clone(&self.data),
            self.shape.clone(),
            self.strides.clone(),
            self.offset,
            Some(logical_view),
        ))
    }

    /// Resolve the latest shifted optional view without copying its storage.
    ///
    /// # Errors
    ///
    /// Returns an error when no unresolved shifted view is available.
    pub fn limes(&self, policy: TensorEdgePolicy<T>) -> Result<Self, &'static str> {
        let Some(mut logical_view) = self.logical_view.clone() else {
            return Err(ERR_TENSOR_EDGE_NOT_SHIFTED);
        };
        let resolution = match policy {
            TensorEdgePolicy::Clamp => TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Clamp),
            TensorEdgePolicy::Reflect => TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Reflect),
            TensorEdgePolicy::Wrap => TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap),
            custom @ TensorEdgePolicy::Custom { .. } => TensorEdgeResolution::Custom(custom),
        };
        let Some(TensorViewLayer::Shift { descriptor, .. }) =
            logical_view.layers.iter_mut().rev().find(|layer| {
                matches!(
                    layer,
                    TensorViewLayer::Shift {
                        descriptor: TensorEdgeDescriptor {
                            resolution: TensorEdgeResolution::Optional,
                            ..
                        },
                        ..
                    }
                )
            })
        else {
            return Err(ERR_TENSOR_EDGE_NOT_SHIFTED);
        };
        *descriptor = descriptor
            .clone()
            .limes(resolution)
            .ok_or(ERR_TENSOR_EDGE_NOT_SHIFTED)?;
        Ok(Self::view(
            Arc::clone(&self.data),
            self.shape.clone(),
            self.strides.clone(),
            self.offset,
            Some(logical_view),
        ))
    }

    /// # Errors
    /// Returns an error for unresolved optional elements or invalid custom
    /// edge-policy mappings.
    pub fn materialize(&self) -> Result<Self, &'static str> {
        if self.has_unresolved_edge() {
            return Err(ERR_TENSOR_MATERIALIZE_UNRESOLVED);
        }
        Ok(Self::from_contiguous(self.planata()?, self.shape.clone()))
    }

    /// Resolve optional shifted reads with a fallback in one logical pass.
    ///
    /// # Errors
    ///
    /// Returns an error when no unresolved shifted optional view exists or a
    /// resolved custom edge policy produces an invalid coordinate.
    // The owned fallback is cloned only for optional cells; one input can
    // replace any number of missing logical values.
    #[allow(clippy::needless_pass_by_value)]
    pub fn coalesce(&self, fallback: T) -> Result<Self, &'static str> {
        if !self.has_unresolved_edge() {
            return Err(ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL);
        }
        let mut values = Vec::with_capacity(self.element_count());
        for ordinal in 0..self.element_count() {
            let index = unravel_index(ordinal, &self.shape);
            values.push(
                self.read_logical_index(&index)?
                    .unwrap_or_else(|| fallback.clone()),
            );
        }
        Ok(Self::from_contiguous(values, self.shape.clone()))
    }

    /// Transpose the trailing two axes as a zero-copy view.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the tensor rank is less than 2.
    pub fn transpose_rank2(&self) -> Result<Self, &'static str> {
        if self.shape.len() < 2 {
            return Err(ERR_TRANSPOSE_RANK);
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        let last_axis = shape.len() - 1;
        shape.swap(last_axis - 1, last_axis);
        strides.swap(last_axis - 1, last_axis);
        let logical_view = self.append_view_layer(TensorViewLayer::TransposeTrailingAxes {
            input_shape: self.shape.clone(),
        });
        Ok(Self::view(
            Arc::clone(&self.data),
            shape,
            strides,
            self.offset,
            logical_view,
        ))
    }

    /// Materialized axis permutation. The result is a copy with row-major strides.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the axis count does not match the tensor rank, any axis
    /// is negative or out of range, an axis is duplicated, or the element count
    /// overflows.
    pub fn permute(&self, axes: &[i64]) -> Result<Self, &'static str> {
        let axes = permute_axes(axes, self.shape.len())?;
        let shape: Vec<usize> = axes.iter().map(|&axis| self.shape[axis]).collect();
        let count = checked_allocation_count::<T>(&shape)?;
        let mut data = Vec::with_capacity(count);
        if self.logical_view.is_none() {
            // No view layers: the permuted tensor reads the buffer through
            // the receiver's strides taken in axis order. One lock and one
            // odometer walk, with no index allocation per element; an offset
            // outside the buffer fails exactly as the per-element read did.
            let strides: Vec<usize> = axes.iter().map(|&axis| self.strides[axis]).collect();
            let guard = tensor_data(&self.data);
            let mut index = vec![0_usize; shape.len()];
            for _ in 0..count {
                let offset = offset_for_layout(&index, &shape, &strides, self.offset)
                    .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
                data.push(
                    guard
                        .get(offset)
                        .cloned()
                        .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?,
                );
                advance_odometer(&mut index, &shape);
            }
            return Ok(Self::from_contiguous(data, shape));
        }
        for ordinal in 0..count {
            let output_index = unravel_index(ordinal, &shape);
            let mut input_index = vec![0; self.shape.len()];
            for (output_axis, &input_axis) in axes.iter().enumerate() {
                input_index[input_axis] = output_index[output_axis];
            }
            data.push(
                self.read_logical_index(&input_index)?
                    .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?,
            );
        }
        Ok(Self::from_contiguous(data, shape))
    }

    fn view(
        data: Arc<Mutex<Vec<T>>>,
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        logical_view: Option<TensorLogicalView<TensorEdgePolicy<T>>>,
    ) -> Self {
        Self {
            data,
            shape,
            strides,
            offset,
            logical_view,
        }
    }

    fn append_view_layer(
        &self,
        layer: TensorViewLayer<TensorEdgePolicy<T>>,
    ) -> Option<TensorLogicalView<TensorEdgePolicy<T>>> {
        let mut logical_view = self.logical_view.clone()?;
        logical_view.layers.push(layer);
        Some(logical_view)
    }

    fn has_unresolved_edge(&self) -> bool {
        self.logical_view.as_ref().is_some_and(|view| {
            view.layers.iter().any(|layer| {
                matches!(
                    layer,
                    TensorViewLayer::Shift {
                        descriptor: TensorEdgeDescriptor {
                            resolution: TensorEdgeResolution::Optional,
                            ..
                        },
                        ..
                    }
                )
            })
        })
    }

    /// True when the logical row-major image of this tensor is exactly the
    /// buffer prefix `data[offset..offset + element_count()]`, so reads and
    /// writes can run as one dense slice under a single lock.
    ///
    /// The trap: `logical_view.is_none()` alone does NOT imply this layout.
    /// `forma`, `sectio_strided` and `transpose_rank2` all produce strides-only
    /// views with no view layers whose strides skip or reorder the buffer, and
    /// an unshifted `expanded` view even uses zero strides.
    fn is_standard_layout(&self) -> bool {
        self.offset == 0
            && self.logical_view.is_none()
            && admits_row_major_strides(&self.strides, &self.shape)
    }

    fn read_logical_index(&self, index: &[usize]) -> Result<Option<T>, &'static str> {
        let Some(logical_view) = &self.logical_view else {
            let Some(offset) = self.offset_for_index(index) else {
                return Ok(None);
            };
            return Ok(tensor_data(&self.data).get(offset).cloned());
        };
        if !index_is_in_bounds(index, &self.shape) {
            return Ok(None);
        }
        if let Some(read) = self.read_builtin_shift_view(logical_view, index) {
            return read;
        }
        self.read_through_layers(logical_view, logical_view.layers.len(), index)
    }

    /// The built-in edge policy and displacement of one view layer when it is
    /// a resolved `shift` over exactly this tensor's shape; `None` for every
    /// other layer kind (reshape, slice, transpose, expand, optional or
    /// custom edges), which keep the general layer machinery.
    fn builtin_shift_layer<'v>(
        &self,
        layer: &'v TensorViewLayer<TensorEdgePolicy<T>>,
    ) -> Option<(BuiltinEdgePolicy, &'v [i128])> {
        let TensorViewLayer::Shift { shape, descriptor } = layer else {
            return None;
        };
        let TensorEdgeResolution::Builtin(policy) = descriptor.resolution else {
            return None;
        };
        (*shape == self.shape && descriptor.shift.len() == self.shape.len())
            .then_some((policy, descriptor.shift.as_slice()))
    }

    /// PERF: one element read through a view of resolved built-in `shift`
    /// layers only, with no allocation: the logical coordinate runs through
    /// each layer's per-axis mapping in `i64` and lands on the base layout.
    /// `None` declines to the general layer machinery (other layer kinds,
    /// rank above the stack bound, or magnitudes beyond the `i64` mapping),
    /// which yields the same value.
    fn read_builtin_shift_view(
        &self,
        view: &TensorLogicalView<TensorEdgePolicy<T>>,
        index: &[usize],
    ) -> Option<Result<Option<T>, &'static str>> {
        if index.is_empty()
            || index.len() > 8
            || view.base_shape != self.shape
            || view.base_strides.len() != self.shape.len()
        {
            return None;
        }
        let mut offset = view.base_offset;
        for (axis, &logical) in index.iter().enumerate() {
            let mut coordinate = i64::try_from(logical).ok()?;
            for layer in view.layers.iter().rev() {
                let (policy, shift) = self.builtin_shift_layer(layer)?;
                let extent = small_extent(self.shape[axis])?;
                coordinate =
                    map_axis_small(policy, coordinate + small_shift(shift[axis])?, extent)?;
            }
            let mapped = usize::try_from(coordinate).ok()?;
            offset = offset.checked_add(mapped.checked_mul(view.base_strides[axis])?)?;
        }
        Some(Ok(tensor_data(&self.data).get(offset).cloned()))
    }

    /// The per-axis base-layout offset tables of a view made only of resolved
    /// built-in `shift` layers: entry `i` of axis `a`'s table is where logical
    /// coordinate `i` lands on that axis after every layer (outermost first),
    /// already multiplied by the base stride, so an element's storage offset
    /// is `base_offset` plus one table entry per axis. `None` declines to the
    /// per-element layer machinery (other layer kinds, an empty tensor, or
    /// magnitudes beyond the `i64` mapping, or offsets that could leave the
    /// buffer).
    fn builtin_shift_axis_offsets(
        &self,
        view: &TensorLogicalView<TensorEdgePolicy<T>>,
        buffer_len: usize,
    ) -> Option<Vec<Vec<usize>>> {
        let rank = self.shape.len();
        if rank == 0
            || self.shape.contains(&0)
            || view.base_shape != self.shape
            || view.base_strides.len() != rank
        {
            return None;
        }
        let mut axis_offsets: Vec<Vec<usize>> = Vec::with_capacity(rank);
        for axis in 0..rank {
            let extent = small_extent(self.shape[axis])?;
            let mut table: Vec<usize> = (0..self.shape[axis]).collect();
            for layer in view.layers.iter().rev() {
                let (policy, shift) = self.builtin_shift_layer(layer)?;
                let shift = small_shift(shift[axis])?;
                for entry in &mut table {
                    let displaced = i64::try_from(*entry).ok()? + shift;
                    *entry = usize::try_from(map_axis_small(policy, displaced, extent)?).ok()?;
                }
            }
            for entry in &mut table {
                *entry = entry.checked_mul(view.base_strides[axis])?;
            }
            axis_offsets.push(table);
        }
        // Every offset a row can reach, summed once, is the bound that makes
        // the per-element adds of the walks unable to overflow or leave the
        // buffer.
        let mut reach = view.base_offset;
        for table in &axis_offsets {
            reach = reach.checked_add(*table.iter().max()?)?;
        }
        (reach < buffer_len).then_some(axis_offsets)
    }

    /// PERF: the whole-view walk for resolved built-in `shift` layers: rows
    /// are read under one storage lock through the axis tables of
    /// [`Self::builtin_shift_axis_offsets`]. `None` declines to the
    /// per-element layer machinery.
    fn walk_builtin_shift_view(
        &self,
        view: &TensorLogicalView<TensorEdgePolicy<T>>,
        count: usize,
        sink: &mut impl FnMut(&T) -> Result<(), &'static str>,
    ) -> Option<Result<(), &'static str>> {
        let data = tensor_data(&self.data);
        let axis_offsets = self.builtin_shift_axis_offsets(view, data.len())?;
        let rank = axis_offsets.len();
        let (columns, outer) = axis_offsets.split_last()?;
        let rows = count / self.shape[rank - 1];
        let mut index = vec![0_usize; rank - 1];
        for _ in 0..rows {
            let row = outer
                .iter()
                .zip(&index)
                .fold(view.base_offset, |row, (table, &at)| row + table[at]);
            for &column in columns {
                if let Err(error) = sink(&data[row + column]) {
                    return Some(Err(error));
                }
            }
            advance_odometer(&mut index, &self.shape[..rank - 1]);
        }
        Some(Ok(()))
    }

    /// PERF: [`Self::planata`] of a built-in `shift` view as slice copies.
    /// A wrapped or clamped neighbour view reads each row as a few runs of
    /// consecutive storage (one run for a shift along an outer axis, two for
    /// a wrap along the row), so the rows move as `extend_from_slice` copies
    /// instead of one pushed element at a time. `None` declines to the
    /// element walk.
    fn collect_builtin_shift_view(
        &self,
        view: &TensorLogicalView<TensorEdgePolicy<T>>,
    ) -> Option<Vec<T>> {
        let count = checked_element_count_usize(&self.shape)?;
        let data = tensor_data(&self.data);
        let axis_offsets = self.builtin_shift_axis_offsets(view, data.len())?;
        let rank = axis_offsets.len();
        let (columns, outer) = axis_offsets.split_last()?;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &offset in columns {
            match runs.last_mut() {
                Some((start, length)) if *start + *length == offset => *length += 1,
                _ => runs.push((offset, 1)),
            }
        }
        let mut values = Vec::with_capacity(count);
        let mut index = vec![0_usize; rank - 1];
        for _ in 0..count / self.shape[rank - 1] {
            let row = outer
                .iter()
                .zip(&index)
                .fold(view.base_offset, |row, (table, &at)| row + table[at]);
            if runs.len() == columns.len() {
                // No two columns are adjacent (strided base): copy singly.
                values.extend(columns.iter().map(|&column| data[row + column].clone()));
            } else {
                for &(start, length) in &runs {
                    values.extend_from_slice(&data[row + start..row + start + length]);
                }
            }
            advance_odometer(&mut index, &self.shape[..rank - 1]);
        }
        Some(values)
    }

    fn read_through_layers(
        &self,
        logical_view: &TensorLogicalView<TensorEdgePolicy<T>>,
        layer_count: usize,
        index: &[usize],
    ) -> Result<Option<T>, &'static str> {
        if layer_count == 0 {
            if !index_is_in_bounds(index, &logical_view.base_shape) {
                return Ok(None);
            }
            return self.base_value_at(logical_view, index).map(Some);
        }

        match &logical_view.layers[layer_count - 1] {
            TensorViewLayer::Shift { shape, descriptor } => {
                self.read_shift_layer(logical_view, layer_count - 1, index, shape, descriptor)
            }
            TensorViewLayer::Reshape {
                input_shape,
                output_shape,
            } => {
                if !index_is_in_bounds(index, output_shape) {
                    return Ok(None);
                }
                let ordinal =
                    row_major_ordinal(index, output_shape).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
                let input_index = unravel_index(ordinal, input_shape);
                self.read_through_layers(logical_view, layer_count - 1, &input_index)
            }
            TensorViewLayer::SliceAxisZero {
                input_shape,
                start,
                step,
            } => {
                if index.len() != input_shape.len() {
                    return Ok(None);
                }
                let mut input_index = index.to_vec();
                let Some(first) = input_index.first_mut() else {
                    return Ok(None);
                };
                *first = start
                    .checked_add(first.checked_mul(*step).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?)
                    .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
                self.read_through_layers(logical_view, layer_count - 1, &input_index)
            }
            TensorViewLayer::TransposeTrailingAxes { input_shape } => {
                if index.len() != input_shape.len() || input_shape.len() < 2 {
                    return Ok(None);
                }
                let mut input_index = index.to_vec();
                let last = input_index.len() - 1;
                input_index.swap(last - 1, last);
                self.read_through_layers(logical_view, layer_count - 1, &input_index)
            }
            TensorViewLayer::Expanded {
                input_shape,
                target_to_source,
            } => {
                if index.len() != target_to_source.len() {
                    return Ok(None);
                }
                let mut input_index = vec![0; input_shape.len()];
                for (target_axis, source_axis) in target_to_source.iter().enumerate() {
                    if let Some(source_axis) = source_axis {
                        input_index[*source_axis] = if input_shape[*source_axis] == 1 {
                            0
                        } else {
                            index[target_axis]
                        };
                    }
                }
                self.read_through_layers(logical_view, layer_count - 1, &input_index)
            }
        }
    }

    fn read_shift_layer(
        &self,
        logical_view: &TensorLogicalView<TensorEdgePolicy<T>>,
        prior_layer_count: usize,
        index: &[usize],
        shape: &[usize],
        descriptor: &TensorEdgeDescriptor<TensorEdgePolicy<T>>,
    ) -> Result<Option<T>, &'static str> {
        let coordinate: Vec<i128> = index
            .iter()
            .map(|&value| i128::try_from(value).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW))
            .collect::<Result<_, _>>()?;
        match &descriptor.resolution {
            TensorEdgeResolution::Optional => {
                let Some(mapped) = resolve_optional(&coordinate, &descriptor.shift, shape) else {
                    return Ok(None);
                };
                self.read_through_layers(logical_view, prior_layer_count, &mapped)
            }
            TensorEdgeResolution::Builtin(policy) => {
                let Some(mapped) = resolve_builtin(*policy, &coordinate, &descriptor.shift, shape)
                else {
                    return Ok(None);
                };
                self.read_through_layers(logical_view, prior_layer_count, &mapped)
            }
            TensorEdgeResolution::Custom(TensorEdgePolicy::Custom { remap, transform }) => {
                resolve_custom_value(
                    &coordinate,
                    &descriptor.shift,
                    shape,
                    *remap,
                    |mapped| {
                        self.read_through_layers(logical_view, prior_layer_count, mapped)?
                            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)
                    },
                    |coordinate, value| match *transform {
                        Some(apply) => apply(coordinate, value),
                        None => value,
                    },
                )
                .map(Some)
                .map_err(map_custom_edge_error)
            }
            TensorEdgeResolution::Custom(_) => Err(ERR_TENSOR_EDGE_POLICY_INVALID),
        }
    }

    fn offset_for_index(&self, index: &[usize]) -> Option<usize> {
        offset_for_layout(index, &self.shape, &self.strides, self.offset)
    }

    fn value_at_logical(&self, index: &[usize]) -> Result<T, &'static str> {
        self.read_logical_index(index)?
            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)
    }

    fn base_value_at(
        &self,
        logical_view: &TensorLogicalView<TensorEdgePolicy<T>>,
        index: &[usize],
    ) -> Result<T, &'static str> {
        let offset = offset_for_layout(
            index,
            &logical_view.base_shape,
            &logical_view.base_strides,
            logical_view.base_offset,
        )
        .ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
        tensor_data(&self.data)
            .get(offset)
            .cloned()
            .ok_or(ERR_INDEX_OUT_OF_BOUNDS)
    }
}

fn map_custom_edge_error(error: CustomEdgeValueError<&'static str>) -> &'static str {
    match error {
        CustomEdgeValueError::Policy(
            CustomEdgePolicyError::CoordinateRankMismatch
            | CustomEdgePolicyError::MappedCoordinateRankMismatch,
        ) => ERR_TENSOR_EDGE_RANK_MISMATCH,
        CustomEdgeValueError::Policy(_) => ERR_TENSOR_EDGE_POLICY_INVALID,
        CustomEdgeValueError::Read(error) => error,
    }
}

fn element_count_usize(shape: &[usize]) -> usize {
    checked_element_count_usize(shape).expect("tensor shape has checked element count")
}

fn checked_element_count_usize(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1_usize, |acc, dim| acc.checked_mul(*dim))
}

fn checked_allocation_count<T>(shape: &[usize]) -> Result<usize, &'static str> {
    let count = checked_element_count_usize(shape).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
    let element_size = std::mem::size_of::<T>();
    if element_size != 0 && count > (isize::MAX as usize) / element_size {
        return Err(ERR_ELEMENT_COUNT_OVERFLOW);
    }
    Ok(count)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    let mut next = 1_usize;
    for (idx, dim) in shape.iter().enumerate().rev() {
        strides[idx] = next;
        next = next.saturating_mul(*dim);
    }
    strides
}

/// PERF (p3-c): allocation-free form of `strides == row_major_strides(shape)`.
/// Walks the same reverse trajectory that builder runs — `next` starts at 1
/// and saturating-multiplies by each extent from the last axis inward — and
/// compares the given stride at each axis against the value the builder
/// would have stored there, so saturating overflow, zero extents, and the
/// empty shape decide identically. The length check carries the `Vec == Vec`
/// length equality, so short and long stride vectors decline.
fn admits_row_major_strides(strides: &[usize], shape: &[usize]) -> bool {
    if strides.len() != shape.len() {
        return false;
    }
    let mut next = 1_usize;
    for axis in (0..shape.len()).rev() {
        if strides[axis] != next {
            return false;
        }
        next = next.saturating_mul(shape[axis]);
    }
    true
}

fn reshape_view_strides(
    source_shape: &[usize],
    source_strides: &[usize],
    target_shape: &[usize],
) -> Option<Vec<usize>> {
    let element_count = checked_element_count_usize(source_shape)?;
    if element_count != checked_element_count_usize(target_shape)? {
        return None;
    }
    if element_count == 0 {
        return Some(row_major_strides(target_shape));
    }

    // Divide the source layout into maximal physically contiguous chunks,
    // ignoring singleton axes whose stride cannot affect logical iteration.
    let mut chunks = Vec::new();
    let mut source_axis = 0;
    while source_axis < source_shape.len() {
        if source_shape[source_axis] <= 1 {
            source_axis += 1;
            continue;
        }
        let mut last_axis = source_axis;
        let mut chunk_count = source_shape[source_axis];
        let mut next_axis = source_axis + 1;
        while next_axis < source_shape.len() {
            if source_shape[next_axis] <= 1 {
                next_axis += 1;
                continue;
            }
            let contiguous_stride =
                source_strides[next_axis].checked_mul(source_shape[next_axis])?;
            if source_strides[last_axis] != contiguous_stride {
                break;
            }
            chunk_count = chunk_count.checked_mul(source_shape[next_axis])?;
            last_axis = next_axis;
            next_axis += 1;
        }
        chunks.push((chunk_count, source_strides[last_axis]));
        source_axis = next_axis;
    }

    if chunks.is_empty() {
        return Some(row_major_strides(target_shape));
    }

    let target_axes: Vec<usize> = target_shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| (extent > 1).then_some(axis))
        .collect();
    let mut target_strides = row_major_strides(target_shape);
    let mut target_cursor = 0;
    for (chunk_count, innermost_stride) in chunks {
        let first_target_cursor = target_cursor;
        let mut target_chunk_count = 1_usize;
        while target_chunk_count < chunk_count {
            let axis = *target_axes.get(target_cursor)?;
            target_chunk_count = target_chunk_count.checked_mul(target_shape[axis])?;
            if target_chunk_count > chunk_count {
                return None;
            }
            target_cursor += 1;
        }
        if target_chunk_count != chunk_count {
            return None;
        }

        let mut stride = innermost_stride;
        for target_position in (first_target_cursor..target_cursor).rev() {
            let axis = target_axes[target_position];
            target_strides[axis] = stride;
            stride = stride.checked_mul(target_shape[axis])?;
        }
    }
    if target_cursor != target_axes.len() {
        return None;
    }
    Some(target_strides)
}

pub(crate) fn expanded_view_layout(
    source_shape: &[usize],
    source_strides: &[usize],
    target_shape: &[usize],
) -> Result<(Vec<usize>, Vec<Option<usize>>), &'static str> {
    const IMPOSSIBLE: usize = usize::MAX;

    let source_rank = source_shape.len();
    let target_rank = target_shape.len();
    let mut costs = vec![vec![IMPOSSIBLE; target_rank + 1]; source_rank + 1];
    costs[source_rank].fill(0);
    for source_axis in (0..source_rank).rev() {
        for target_axis in (0..target_rank).rev() {
            let skip_target = costs[source_axis][target_axis + 1];
            let stretch_cost = if source_shape[source_axis] == target_shape[target_axis] {
                0
            } else if source_shape[source_axis] == 1 {
                1
            } else {
                IMPOSSIBLE
            };
            let map_target = if stretch_cost == IMPOSSIBLE
                || costs[source_axis + 1][target_axis + 1] == IMPOSSIBLE
            {
                IMPOSSIBLE
            } else {
                costs[source_axis + 1][target_axis + 1] + stretch_cost
            };
            costs[source_axis][target_axis] = skip_target.min(map_target);
        }
    }
    if costs[0][0] == IMPOSSIBLE {
        return Err(ERR_BROADCAST_SHAPE);
    }

    let mut source_to_target = vec![0; source_rank];
    let (mut source_axis, mut target_axis) = (0, 0);
    while source_axis < source_rank {
        let skip_target = costs[source_axis][target_axis + 1];
        let exact_match = source_shape[source_axis] == target_shape[target_axis];
        let stretch_cost = if exact_match {
            0
        } else if source_shape[source_axis] == 1 {
            1
        } else {
            IMPOSSIBLE
        };
        let map_target = if stretch_cost == IMPOSSIBLE
            || costs[source_axis + 1][target_axis + 1] == IMPOSSIBLE
        {
            IMPOSSIBLE
        } else {
            costs[source_axis + 1][target_axis + 1] + stretch_cost
        };
        if skip_target <= map_target {
            target_axis += 1;
        } else {
            source_to_target[source_axis] = target_axis;
            source_axis += 1;
            target_axis += 1;
        }
    }

    let mut target_strides = vec![0; target_rank];
    let mut target_to_source = vec![None; target_rank];
    for (source_axis, &target_axis) in source_to_target.iter().enumerate() {
        target_to_source[target_axis] = Some(source_axis);
        if source_shape[source_axis] == target_shape[target_axis] {
            target_strides[target_axis] = source_strides[source_axis];
        }
    }
    Ok((target_strides, target_to_source))
}

fn index_is_in_bounds(index: &[usize], shape: &[usize]) -> bool {
    index.len() == shape.len()
        && index
            .iter()
            .zip(shape)
            .all(|(index, extent)| index < extent)
}

fn offset_for_layout(
    index: &[usize],
    shape: &[usize],
    strides: &[usize],
    base_offset: usize,
) -> Option<usize> {
    if index.len() != shape.len() || shape.len() != strides.len() {
        return None;
    }
    let mut offset = base_offset;
    for ((index, extent), stride) in index.iter().zip(shape).zip(strides) {
        if index >= extent {
            return None;
        }
        offset = offset.checked_add(index.checked_mul(*stride)?)?;
    }
    Some(offset)
}

fn row_major_ordinal(index: &[usize], shape: &[usize]) -> Option<usize> {
    if index.len() != shape.len() {
        return None;
    }
    index
        .iter()
        .zip(shape)
        .try_fold(0_usize, |ordinal, (&index, &extent)| {
            if index >= extent {
                return None;
            }
            ordinal.checked_mul(extent)?.checked_add(index)
        })
}

fn unravel_index(mut ordinal: usize, shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut index = vec![0; shape.len()];
    for (axis, dim) in shape.iter().enumerate().rev() {
        index[axis] = ordinal % dim;
        ordinal /= dim;
    }
    index
}

fn permute_axes(axis_order: &[i64], rank: usize) -> Result<Vec<usize>, &'static str> {
    if axis_order.len() != rank {
        return Err(ERR_PERMUTE_RANK);
    }
    let mut parsed = Vec::with_capacity(rank);
    let mut seen = vec![false; rank];
    for &requested_axis in axis_order {
        let axis_index = parse_non_negative(requested_axis, ERR_PERMUTE_NEGATIVE_AXIS)?;
        if axis_index >= rank {
            return Err(ERR_PERMUTE_AXIS_OUT_OF_RANGE);
        }
        if seen[axis_index] {
            return Err(ERR_PERMUTE_DUPLICATE_AXIS);
        }
        seen[axis_index] = true;
        parsed.push(axis_index);
    }
    Ok(parsed)
}

fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, &'static str> {
    let rank = lhs.len().max(rhs.len());
    let mut shape = Vec::with_capacity(rank);
    for axis in 0..rank {
        let lhs_dim = broadcast_dim(lhs, rank, axis);
        let rhs_dim = broadcast_dim(rhs, rank, axis);
        let dim = if lhs_dim == rhs_dim {
            lhs_dim
        } else if lhs_dim == 1 {
            rhs_dim
        } else if rhs_dim == 1 {
            lhs_dim
        } else {
            return Err(ERR_BROADCAST_SHAPE);
        };
        shape.push(dim);
    }
    Ok(shape)
}

fn broadcast_dim(shape: &[usize], rank: usize, axis: usize) -> usize {
    let pad = rank - shape.len();
    if axis < pad { 1 } else { shape[axis - pad] }
}

/// Row-major odometer: bump the last axis, carrying into the previous axis on
/// wrap. Leaves the index all-zero again after the final element.
fn advance_odometer(index: &mut [usize], shape: &[usize]) {
    for axis in (0..index.len()).rev() {
        index[axis] += 1;
        if index[axis] < shape[axis] {
            return;
        }
        index[axis] = 0;
    }
}

/// Per output axis, the stride to step when the broadcast output coordinate
/// advances. Axes inserted by the broadcast or stretched from an extent of one
/// read one fixed slot, so their stride is zero — the flat-walk equivalent of
/// the logical index that `broadcast_index` used to build per element.
fn broadcast_strides(shape: &[usize], strides: &[usize], out_rank: usize) -> Vec<usize> {
    let pad = out_rank - shape.len();
    (0..out_rank)
        .map(|axis| {
            if axis < pad || shape[axis - pad] == 1 {
                0
            } else {
                strides[axis - pad]
            }
        })
        .collect()
}

/// Shared walk behind `tensor_elementwise` and `divide`. The two locks are
/// taken together only here: receiver first, then argument — the fixed order
/// every two-lock site in this file must keep so concurrent calls agree on an
/// acquisition order. A shared buffer takes a single guard instead, because
/// `std::sync::Mutex` is not reentrant. These reads never call user code, so
/// no lock is ever held across a callback.
fn elementwise_data<T>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    shape: &[usize],
    count: usize,
    mut op: impl FnMut(T, T) -> Result<T, &'static str>,
) -> Result<Vec<T>, &'static str>
where
    T: Clone + Default,
{
    let same_dense = lhs.shape == rhs.shape && lhs.is_standard_layout() && rhs.is_standard_layout();
    let strides_only = lhs.logical_view.is_none() && rhs.logical_view.is_none();
    if !same_dense && !strides_only {
        // View layers remap coordinates and custom edge policies re-enter the
        // buffer lock inside their callbacks, so such operands stay on the
        // per-element layer machinery with no guard held across reads.
        return elementwise_through_layers(lhs, rhs, shape, count, op);
    }

    let lhs_guard;
    let rhs_guard;
    let (lhs_data, rhs_data): (&[T], &[T]) = if Arc::ptr_eq(&lhs.data, &rhs.data) {
        lhs_guard = tensor_data(&lhs.data);
        (&lhs_guard[..], &lhs_guard[..])
    } else {
        // Lock order: receiver, then argument.
        lhs_guard = tensor_data(&lhs.data);
        rhs_guard = tensor_data(&rhs.data);
        (&lhs_guard[..], &rhs_guard[..])
    };

    let mut data = Vec::with_capacity(count);
    if same_dense {
        for (a, b) in lhs_data[..count].iter().zip(rhs_data[..count].iter()) {
            data.push(op(a.clone(), b.clone())?);
        }
        return Ok(data);
    }

    // Broadcast/strided: the two stride tables are computed once, stretched
    // axes carry stride zero, and offsets use the same checked arithmetic as
    // `offset_for_layout`, so an unreachable offset fails like the old
    // per-element path: `ERR_TENSOR_EDGE_UNRESOLVED_READ` at that element.
    let rank = shape.len();
    let lhs_strides = broadcast_strides(&lhs.shape, &lhs.strides, rank);
    let rhs_strides = broadcast_strides(&rhs.shape, &rhs.strides, rank);
    let mut index = vec![0_usize; rank];
    for _ in 0..count {
        let lhs_at = offset_for_layout(&index, shape, &lhs_strides, lhs.offset)
            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
        let rhs_at = offset_for_layout(&index, shape, &rhs_strides, rhs.offset)
            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
        let a = lhs_data
            .get(lhs_at)
            .cloned()
            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
        let b = rhs_data
            .get(rhs_at)
            .cloned()
            .ok_or(ERR_TENSOR_EDGE_UNRESOLVED_READ)?;
        data.push(op(a, b)?);
        advance_odometer(&mut index, shape);
    }
    Ok(data)
}

/// Per-element fallback for operands carrying view layers: reads go through
/// `value_at_logical` exactly as before, with the output and both operand
/// indices maintained in place by the odometer instead of allocated per
/// element. Evaluation order per element is unchanged: lhs, then rhs, then op.
fn elementwise_through_layers<T>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    shape: &[usize],
    count: usize,
    mut op: impl FnMut(T, T) -> Result<T, &'static str>,
) -> Result<Vec<T>, &'static str>
where
    T: Clone + Default,
{
    let rank = shape.len();
    let lhs_pad = rank - lhs.shape.len();
    let rhs_pad = rank - rhs.shape.len();
    let mut index = vec![0_usize; rank];
    let mut lhs_index = vec![0_usize; lhs.shape.len()];
    let mut rhs_index = vec![0_usize; rhs.shape.len()];
    let mut data = Vec::with_capacity(count);
    for _ in 0..count {
        for (axis, &ordinal) in index.iter().enumerate() {
            if axis >= lhs_pad {
                let operand_axis = axis - lhs_pad;
                lhs_index[operand_axis] = if lhs.shape[operand_axis] == 1 {
                    0
                } else {
                    ordinal
                };
            }
            if axis >= rhs_pad {
                let operand_axis = axis - rhs_pad;
                rhs_index[operand_axis] = if rhs.shape[operand_axis] == 1 {
                    0
                } else {
                    ordinal
                };
            }
        }
        data.push(op(
            lhs.value_at_logical(&lhs_index)?,
            rhs.value_at_logical(&rhs_index)?,
        )?);
        advance_odometer(&mut index, shape);
    }
    Ok(data)
}

fn tensor_elementwise<T, F>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    op: F,
) -> Result<Tensor<T>, &'static str>
where
    T: Clone + Default,
    F: Fn(T, T) -> T,
{
    let shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let count = checked_allocation_count::<T>(&shape)?;
    let data = elementwise_data(lhs, rhs, &shape, count, |a, b| Ok(op(a, b)))?;
    Ok(Tensor::from_contiguous(data, shape))
}

/// A crate-created capability for a callback-free guarded fold. Its private
/// field prevents external carriers from supplying a fold executed under a
/// storage guard; their trait method is called before acquiring that guard.
#[doc(hidden)]
pub struct SummaFastPath<T>(Option<fn(&[T]) -> T>);

/// Float and integer carriers whose tensor sum has one explicit accumulator
/// policy. `f32` widens each input to `f64` and rounds once after the fold;
/// integer and `f64` carriers retain their element-width fold.
pub trait SummaCarrier: Copy + Default + std::ops::Add<Output = Self> {
    /// Internal capability for built-in carriers; external carriers use snapshots.
    #[doc(hidden)]
    fn summa_fast_path() -> SummaFastPath<Self> {
        SummaFastPath(None)
    }

    /// Fold logical tensor elements into the carrier's result type.
    fn summa_values(values: impl Iterator<Item = Self>) -> Self;
}

macro_rules! summa_element_carrier {
    ($($carrier:ty),* $(,)?) => {
        $(
            impl SummaCarrier for $carrier {
                fn summa_fast_path() -> SummaFastPath<Self> {
                    SummaFastPath(Some(|values| values.iter().copied().fold(Self::default(), |a, b| a + b)))
                }
                #[inline]
                fn summa_values(values: impl Iterator<Item = Self>) -> Self {
                    values.fold(Self::default(), |total, value| total + value)
                }
            }
        )*
    };
}

summa_element_carrier!(i8, i16, i32, i64, u8, u16, u32, u64, f64);

/// Sum exactly representable `f32` inputs in the wider host carrier. The final
/// `f64` total is rounded to the requested result width by the caller.
fn sum_f32_as_f64(values: impl Iterator<Item = f32>) -> f64 {
    values.map(f64::from).sum()
}

impl SummaCarrier for f32 {
    fn summa_fast_path() -> SummaFastPath<Self> {
        SummaFastPath(Some(summa_f32_slice))
    }
    fn summa_values(values: impl Iterator<Item = Self>) -> Self {
        let total = sum_f32_as_f64(values);
        // The tensor result is f32; this is its one required final rounding.
        #[allow(clippy::cast_possible_truncation)]
        let rounded = total as f32;
        rounded
    }
}

/// The guarded fold behind the standard-carrier `f32` summa: `f64`
/// accumulation, one final rounding, and no [`SummaCarrier`] dispatch —
/// calling the publicly implementable trait method under a storage guard
/// would let an external re-entering implementation deadlock against it.
fn summa_f32_slice(values: &[f32]) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    let rounded = sum_f32_as_f64(values.iter().copied()) as f32;
    rounded
}

/// Integer element carriers whose exact sum is computed in `i128`.
///
/// mid-reduction. `Tensor::summa` widens `f32` and rounds once; other
/// carriers retain their element-width fold.
pub trait SummaExacta: Copy + Default {
    /// This carrier's value as an exact integer intermediate.
    fn in_i128(self) -> i128;
}

macro_rules! summa_exacta_carrier {
    ($($carrier:ty),* $(,)?) => {
        $(
            impl SummaExacta for $carrier {
                #[inline]
                fn in_i128(self) -> i128 {
                    i128::from(self)
                }
            }
        )*
    };
}

summa_exacta_carrier!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Integer carriers with exact summation support and a checked `i128` store.
pub trait MatmulExacta: SummaExacta + TryFrom<i128> {}

impl<T> MatmulExacta for T where T: SummaExacta + TryFrom<i128> {}

/// Elementwise broadcast arithmetic. Each op is its own `impl` block so the
/// `std::ops` bound is only required where the kernel actually needs it.
impl<T> Tensor<T>
where
    T: Clone + Default + std::ops::Add<Output = T>,
{
    /// Elementwise `self + other` after NumPy-style broadcast unification.
    ///
    /// # Errors
    ///
    /// Returns `Err` if shapes are not broadcast-compatible or the element
    /// count overflows.
    pub fn addita(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        tensor_elementwise(self, other, |lhs, rhs| lhs + rhs)
    }
}

impl<T: SummaCarrier> Tensor<T> {
    /// Sum of all logical elements. `f32` values accumulate in `f64` and round
    /// once to `f32`, matching the runner's exact-then-rounded tensor sum.
    /// Other carriers retain their element-width fold; integer tensor sums
    /// that need the exact-wide store path use [`Tensor::summa_exacta`].
    ///
    /// This is the snapshot path for carriers implemented outside this crate:
    /// `planata` completes every storage read (and releases every guard)
    /// before [`SummaCarrier::summa_values`] runs, so an extensible carrier's
    /// fold may re-enter tensor storage without deadlocking against this
    /// reduction's own read guard. The borrowed guarded fast path exists only
    /// on this crate's own carrier types, whose folds never touch storage.
    ///
    /// # Errors
    ///
    /// Returns an error when a logical read is unresolved or a custom edge
    /// policy produces an invalid coordinate.
    pub fn summa(&self) -> Result<T, &'static str> {
        let fast_path = T::summa_fast_path();
        match self.logical_read()? {
            LogicalRead::Borrowed { guard, count } => {
                if let Some(fold) = fast_path.0 {
                    return Ok(fold(&guard[..count]));
                }
            }
            LogicalRead::Owned(values) => {
                // Snapshot path with no guard held: the extensible carrier's
                // fold may re-enter tensor storage.
                return Ok(T::summa_values(values.into_iter()));
            }
        }
        // Extensible carrier on a standard layout: the borrowed read above
        // ends, then `planata` snapshots so `summa_values` runs with no lock
        // held.
        Ok(T::summa_values(self.planata()?.into_iter()))
    }
}

impl<T: SummaExacta> Tensor<T> {
    /// PERF: exact integer sum folded directly over the logical walk, with no
    /// intermediate `planata` staging copy. The emitted identity `sum`
    /// reduction used to call `planata` per fold, paying alloc + memcpy +
    /// dealloc of the whole tensor under the storage mutex just to fold it
    /// (10% of the benchmark `total`'s post-fix samples, n2-6); this walks the
    /// storage once — one lock on standard and strides-only layouts — and
    /// accumulates in place. Each partial still passes the
    /// [`crate::exact::add`] window check (a branch per element, kept on
    /// purpose), so an overflowing sum traps at exactly the same partial as
    /// the emitted loop; the wins are the staging copy, the lock scope and the
    /// loop, not the check. Read errors are `planata`'s, verbatim.
    ///
    /// # Errors
    ///
    /// Returns an error when a logical read is unresolved or a custom edge
    /// policy produces an invalid coordinate.
    pub fn dense_sum_exact(&self) -> Result<i128, &'static str> {
        // PERF: the standard-layout image folds as a plain locked slice,
        // skipping the shared walker's per-element `Result` sink — generated
        // identity sums are hot, and the interleaved A/B (n2-4.1) measured
        // that one extra per-element branch as about 1% of whole solves.
        // Views and strided tensors keep the walker, which owns edge policy.
        // WHY `exact::add` and not `+=`: the fold must trap `numerus
        // overflow` at the same partial sums as the emitted exact loop,
        // never silently wrap and never trap earlier or later.
        if !self.has_unresolved_edge() && self.is_standard_layout() {
            let count = self.element_count();
            let data = tensor_data(&self.data);
            let mut total: i128 = 0;
            for value in &data[..count] {
                total = crate::exact::add(total, value.in_i128());
            }
            return Ok(total);
        }
        let mut total: i128 = 0;
        self.walk_logical_elements(|value| {
            total = crate::exact::add(total, value.in_i128());
            Ok(())
        })?;
        Ok(total)
    }

    /// Exact integer sum: folds in `i128` through [`crate::exact::add`] so
    /// partials are checked only against the 64-bit ether
    /// `[i64::MIN, u64::MAX]` (ruling 17); the consumer's store narrows once.
    ///
    /// # Errors
    ///
    /// Returns an error when a logical read is unresolved or a custom edge
    /// policy produces an invalid coordinate.
    pub fn summa_exacta(&self) -> Result<i128, &'static str> {
        self.dense_sum_exact()
    }
}

impl<T: MatmulExacta> Tensor<T> {
    /// Exact integer matrix multiply for a rank-2 matrix receiver or batched
    /// rank-3/rank-4 receivers, with rank-2-or-higher arguments. Argument batch
    /// axes must match a prefix of receiver batch axes. Each cell contracts in
    /// `i128` and narrows once at the collection-element store.
    ///
    /// # Errors
    ///
    /// A rank-2 receiver also accepts a rank-1 vector. Returns the standard
    /// matmul rank or inner-dimension error for an unsupported rank or
    /// mismatched contraction, the batch-dimension error for mismatched batch
    /// prefixes, or an element-count error if the result shape cannot be
    /// allocated. Logical read errors are propagated unchanged.
    ///
    /// # Panics
    ///
    /// Panics if an exact intermediate leaves the integer ether or if a
    /// completed cell does not fit `T` at its collection-element store.
    fn matmul_exacta_batched(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        let receiver_rank = self.shape.len();
        let argument_rank = other.shape.len();
        if argument_rank < 2 || argument_rank > receiver_rank {
            return Err(ERR_MATMUL_ARGUMENT_RANK);
        }

        let receiver_batch_rank = receiver_rank - 2;
        let argument_batch_rank = argument_rank - 2;
        for axis in 0..argument_batch_rank {
            if self.shape[axis] != other.shape[axis] {
                return Err(ERR_MATMUL_BATCH_DIMENSION);
            }
        }

        let rows = self.shape[receiver_rank - 2];
        let inner = self.shape[receiver_rank - 1];
        let argument_inner = other.shape[argument_rank - 2];
        let columns = other.shape[argument_rank - 1];
        if inner != argument_inner {
            return Err(ERR_MATMUL_INNER_DIMENSION);
        }

        let mut result_shape = self.shape[..receiver_batch_rank].to_vec();
        result_shape.push(rows);
        result_shape.push(columns);
        let result_count = checked_allocation_count::<T>(&result_shape)?;
        let mut result = Vec::with_capacity(result_count);
        if result_count == 0 {
            return Ok(Tensor::from_contiguous(result, result_shape));
        }

        // WHY: exact contractions use logical indices so materialized tensors
        // and stride/offset views share the same batched path. Argument batch
        // axes match the receiver prefix; trailing receiver axes broadcast.
        let receiver_batch_shape = &self.shape[..receiver_batch_rank];
        let batch_count =
            checked_element_count_usize(receiver_batch_shape).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        for batch_ordinal in 0..batch_count {
            let receiver_batch = unravel_index(batch_ordinal, receiver_batch_shape);
            let mut lhs_index = receiver_batch.clone();
            lhs_index.push(0);
            lhs_index.push(0);
            let mut rhs_index = receiver_batch[..argument_batch_rank].to_vec();
            rhs_index.push(0);
            rhs_index.push(0);
            for row in 0..rows {
                lhs_index[receiver_batch_rank] = row;
                for column in 0..columns {
                    rhs_index[argument_batch_rank] = 0;
                    rhs_index[argument_batch_rank + 1] = column;
                    let mut cell = 0_i128;
                    for k in 0..inner {
                        lhs_index[receiver_batch_rank + 1] = k;
                        rhs_index[argument_batch_rank] = k;
                        cell = crate::exact::add(
                            cell,
                            crate::exact::mul(
                                self.value_at_logical(&lhs_index)?.in_i128(),
                                other.value_at_logical(&rhs_index)?.in_i128(),
                            ),
                        );
                    }
                    result.push(crate::exact::store::<T>(cell, "collection element"));
                }
            }
        }
        Ok(Tensor::from_contiguous(result, result_shape))
    }

    /// Exact integer matrix multiply for a rank-2 receiver and a rank-1 or
    /// rank-2 argument, or for rank-3/rank-4 batched receivers. Each cell
    /// contracts in `i128` and narrows once at the collection-element store.
    ///
    /// # Errors
    ///
    /// Returns the standard matmul rank or inner-dimension error for an
    /// unsupported rank or mismatched contraction, the batch-dimension error
    /// for mismatched batch prefixes, or an element-count error if the result
    /// shape cannot be allocated. Logical read errors are propagated
    /// unchanged.
    ///
    /// # Panics
    ///
    /// Panics if an exact intermediate leaves the integer ether or if a
    /// completed cell does not fit `T` at its collection-element store.
    pub fn matmul_exacta(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        let receiver_rank = self.shape.len();
        if !(2..=4).contains(&receiver_rank) {
            return Err(ERR_MATMUL_RECEIVER_RANK);
        }
        let argument_rank = other.shape.len();

        if receiver_rank == 2 && argument_rank == 1 {
            let rows = self.shape[0];
            let inner = self.shape[1];
            if inner != other.shape[0] {
                return Err(ERR_MATMUL_INNER_DIMENSION);
            }
            let result_shape = vec![rows];
            let result_count = checked_allocation_count::<T>(&result_shape)?;
            let mut result = Vec::with_capacity(result_count);
            for row in 0..rows {
                let mut cell = 0_i128;
                for k in 0..inner {
                    cell = crate::exact::add(
                        cell,
                        crate::exact::mul(
                            self.value_at_logical(&[row, k])?.in_i128(),
                            other.value_at_logical(&[k])?.in_i128(),
                        ),
                    );
                }
                result.push(crate::exact::store::<T>(cell, "collection element"));
            }
            return Ok(Tensor::from_contiguous(result, result_shape));
        }

        self.matmul_exacta_batched(other)
    }
}

impl<T> Tensor<T>
where
    T: Clone + Default + std::ops::Sub<Output = T>,
{
    /// Elementwise `self - other` after NumPy-style broadcast unification.
    ///
    /// # Errors
    ///
    /// Returns `Err` if shapes are not broadcast-compatible or the element
    /// count overflows.
    pub fn subtrahe(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        tensor_elementwise(self, other, |lhs, rhs| lhs - rhs)
    }
}

impl<T> Tensor<T>
where
    T: Clone + Default + std::ops::Mul<Output = T>,
{
    /// Elementwise `self * other` after NumPy-style broadcast unification.
    ///
    /// # Errors
    ///
    /// Returns `Err` if shapes are not broadcast-compatible or the element
    /// count overflows.
    pub fn multiplica(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        tensor_elementwise(self, other, |lhs, rhs| lhs * rhs)
    }
}

impl Tensor<f32> {
    /// Rotate consecutive pairs using a table of cosine/sine values.
    ///
    /// `position` is part of the intrinsic call contract but the supplied
    /// table already contains the values for that position, so it is not
    /// otherwise used. The table shape is `[rows, dim / 2, 3]`, with the
    /// angle stored before cosine and sine in each entry.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported input rank, invalid dimension,
    /// mismatched table shape, or unresolved logical tensor read.
    pub fn rope(
        &self,
        _position: i64,
        dim: usize,
        table: &Tensor<f32>,
    ) -> Result<Tensor<f32>, &'static str> {
        self.tensor_rope(dim, table, false)
    }

    /// Rotate the two halves of each row using a table of cosine/sine values.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported input rank, invalid dimension,
    /// mismatched table shape, or unresolved logical tensor read.
    pub fn rope_half(
        &self,
        _position: i64,
        dim: usize,
        table: &Tensor<f32>,
    ) -> Result<Tensor<f32>, &'static str> {
        self.tensor_rope(dim, table, true)
    }

    fn tensor_rope(
        &self,
        dim: usize,
        table: &Tensor<f32>,
        rotate_half: bool,
    ) -> Result<Tensor<f32>, &'static str> {
        if !(1..=2).contains(&self.shape.len()) {
            return Err("tensor rope requires rank 1 or 2");
        }
        let width = *self.shape.last().expect("rank checked");
        if dim == 0 || !dim.is_multiple_of(2) || dim > width {
            return Err(
                "tensor rope dimension must be positive, even, and within the last-axis extent",
            );
        }
        let batch = self.element_count() / width;
        if batch == 0 {
            return Err("tensor rope requires non-empty tensor");
        }
        let half = dim / 2;
        let expected_shape = if self.shape.len() == 1 {
            vec![1, half, 3]
        } else {
            vec![self.shape[0], half, 3]
        };
        if table.shape != expected_shape {
            return Err("tensor rope table shape does not match input rows and dimension");
        }

        let mut output = self.planata()?;
        // The input copy above is the rope output and stays owned; only the
        // table read migrates: a standard-layout table borrows its storage
        // under one guard instead of taking a staging copy, and a view table
        // snapshots through the shared logical read exactly as `planata` did.
        let table_read = table.logical_read()?;
        let table_values = table_read.as_slice();
        for row in 0..batch {
            let base = row * width;
            for pair in 0..half {
                let table_base = (row * half + pair) * 3;
                let cosine = table_values[table_base + 1];
                let sine = table_values[table_base + 2];
                let (left, right) = if rotate_half {
                    (pair, pair + half)
                } else {
                    (2 * pair, 2 * pair + 1)
                };
                let x0 = output[base + left];
                let x1 = output[base + right];
                output[base + left] = x0 * cosine - x1 * sine;
                output[base + right] = x0 * sine + x1 * cosine;
            }
        }
        Ok(Tensor::from_contiguous(output, self.shape.clone()))
    }

    /// Elementwise negation preserving tensor shape.
    ///
    /// # Errors
    ///
    /// Returns an error when a logical read is unresolved or a custom edge
    /// policy produces an invalid coordinate.
    pub fn neg(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        Ok(Tensor::from_contiguous(
            read.as_slice()
                .iter()
                .copied()
                .map(|value| -value)
                .collect(),
            self.shape.clone(),
        ))
    }

    /// Elementwise rectified linear unit: max(0, x).
    ///
    /// Rejects non-finite inputs (NaN, inf) per the domain-sensitive primitive
    /// policy.  No other domain constraints.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any element is NaN or infinite.
    pub fn relu(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_RELU_NON_FINITE_INPUT);
            }
        }
        Ok(Tensor::from_contiguous(
            read.as_slice()
                .iter()
                .copied()
                .map(|value| value.max(0.0))
                .collect(),
            self.shape.clone(),
        ))
    }

    /// Elementwise square root with domain validation.
    ///
    /// Rejects non-finite inputs (NaN, inf) and negative inputs per the
    /// domain-sensitive primitive policy.  Returns `sqrt(x)` for all valid
    /// finite non-negative inputs.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any element is NaN, infinite, or negative.
    pub fn sqrt(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_SQRT_NON_FINITE_INPUT);
            }
            if value < 0.0 {
                return Err(ERR_SQRT_NEGATIVE_INPUT);
            }
        }
        Ok(Tensor::from_contiguous(
            read.as_slice().iter().copied().map(f32::sqrt).collect(),
            self.shape.clone(),
        ))
    }

    /// Elementwise Gaussian Error Linear Unit using the tanh approximation.
    ///
    /// Computes `0.5 * x * (1 + tanh(α * (x + β * x³)))` where
    /// α = √(2/π) and β = 0.044715. Error < 1e-6 vs exact Gelu.
    /// Rejects non-finite inputs (NaN, inf) per the domain-sensitive primitive
    /// policy. All finite f32 inputs are valid — no other domain constraints.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any element is NaN or infinite.
    pub fn gelu(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_GELU_NON_FINITE_INPUT);
            }
        }
        let alpha = 0.797_884_560_802_865_4_f64;
        let beta = 0.044_715_f64;
        Ok(Tensor::from_contiguous(
            read.as_slice()
                .iter()
                .copied()
                .map(|x| {
                    let x = f64::from(x);
                    let cube = x * x * x;
                    (0.5 * x * (1.0 + (alpha * (x + beta * cube)).tanh())) as f32
                })
                .collect(),
            self.shape.clone(),
        ))
    }

    /// Fused SiLU: `x / (1 + exp(-x))` kept in binary64 like the composed host
    /// activation, narrowed to the stored `f32` once at the end.
    ///
    /// # Errors
    /// Returns the exp non-finite input or f32 overflow error, as the composed path does.
    pub fn silu(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_EXP_NON_FINITE_INPUT);
            }
        }
        let mut data = Vec::with_capacity(self.element_count());
        for &value in read.as_slice() {
            if !(-value).exp().is_finite() {
                return Err(ERR_EXP_OVERFLOW);
            }
            let value = f64::from(value);
            data.push((value / (1.0 + (-value).exp())) as f32);
        }
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// Elementwise natural exponentiation: e^x.
    ///
    /// Rejects non-finite inputs (NaN, inf) and rejects results that overflow
    /// to infinity per the domain-sensitive primitive policy.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any input element is NaN or infinite, or if any
    /// result overflows to a non-finite value.
    pub fn exp(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_EXP_NON_FINITE_INPUT);
            }
        }
        let mut data = Vec::with_capacity(self.element_count());
        for value in read.as_slice().iter().copied() {
            let result = value.exp();
            if !result.is_finite() {
                return Err(ERR_EXP_OVERFLOW);
            }
            data.push(result);
        }
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// Elementwise natural logarithm: ln(x).
    ///
    /// Rejects non-finite inputs (NaN, inf), non-positive inputs (x ≤ 0),
    /// and non-finite results per the domain-sensitive primitive policy.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any input element is NaN, infinite, or zero/negative,
    /// or if any result is non-finite.
    pub fn log(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        for &value in read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_LOG_NON_FINITE_INPUT);
            }
            if value <= 0.0 {
                return Err(ERR_LOG_NON_POSITIVE_INPUT);
            }
        }
        let mut data = Vec::with_capacity(self.element_count());
        for value in read.as_slice().iter().copied() {
            let result = value.ln();
            if !result.is_finite() {
                return Err(ERR_LOG_NON_FINITE_RESULT);
            }
            data.push(result);
        }
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// Softmax: `exp(x_i` - max(x)) / `sum(exp(x_j` - max(x))) with numerical
    /// stability. Operates on rank-1 (vector) or rank-2 (batched row-wise,
    /// axis 1 — the last axis).
    ///
    /// Rejects non-finite inputs (NaN, inf), empty tensors, and rank-0
    /// tensors (no axis to normalize) per the domain-sensitive primitive
    /// policy. No VJP — Softmax backward is deferred to a follow-on goal.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any element is NaN or infinite, if the tensor
    /// is empty, or if the tensor has rank 0.
    pub fn softmax(&self) -> Result<Tensor<f32>, &'static str> {
        if self.element_count() == 0 {
            return Err(ERR_SOFTMAX_EMPTY_TENSOR);
        }
        let rank = self.shape.len();
        // A rank-0 tensor has one element but no axis; `shape[rank - 1]`
        // below would underflow.
        if rank == 0 {
            return Err(ERR_SOFTMAX_RANK);
        }
        // One logical read feeds both the domain check and every batch slice
        // below: a standard-layout operand borrows its storage and takes no
        // staging copy; views snapshot exactly as the flat copy did.
        let read = self.logical_read()?;
        let flat = read.as_slice();
        for &value in flat {
            if !value.is_finite() {
                return Err(ERR_SOFTMAX_NON_FINITE_INPUT);
            }
        }
        // v1: rank-1 (single axis) or rank-2 (axis 1 — the last axis).
        let last_dim = self.shape[rank - 1];
        let batch = self.element_count() / last_dim;

        let mut out_data = Vec::with_capacity(self.element_count());
        for b in 0..batch {
            let base = b * last_dim;
            // Find max for numerical stability.
            let mut max_val = f32::NEG_INFINITY;
            for i in 0..last_dim {
                max_val = max_val.max(flat[base + i]);
            }
            // Compute exp(x_i - max) and sum.
            let mut exps = Vec::with_capacity(last_dim);
            let mut exp_sum = 0.0_f32;
            for i in 0..last_dim {
                let exp_val = (flat[base + i] - max_val).exp();
                exps.push(exp_val);
                exp_sum += exp_val;
            }
            // Normalize.
            for exp_val in exps {
                out_data.push(exp_val / exp_sum);
            }
        }
        Ok(Tensor::from_contiguous(out_data, self.shape.clone()))
    }

    /// Causal softmax over each matrix row in the last two dimensions.
    ///
    /// # Errors
    /// Returns an error for invalid shapes or non-finite input.
    pub fn softmax_causal(&self) -> Result<Tensor<f32>, &'static str> {
        let rank = self.shape.len();
        if !(2..=4).contains(&rank) {
            return Err(ERR_SOFTMAX_CAUSAL_RANK);
        }
        if self.element_count() == 0 {
            return Err(ERR_SOFTMAX_CAUSAL_EMPTY);
        }
        let read = self.logical_read()?;
        let flat = read.as_slice();
        if flat.iter().any(|value| !value.is_finite()) {
            return Err(ERR_SOFTMAX_NON_FINITE_INPUT);
        }
        let rows = self.shape[rank - 2];
        let cols = self.shape[rank - 1];
        let mut out = vec![0.0; flat.len()];
        for (index, row) in flat.chunks_exact(cols).enumerate() {
            let visible = (index % rows + 1).min(cols);
            let max = row[..visible]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let dest = &mut out[index * cols..index * cols + visible];
            let mut sum = 0.0;
            for (result, value) in dest.iter_mut().zip(&row[..visible]) {
                *result = (*value - max).exp();
                sum += *result;
            }
            for result in dest {
                *result /= sum;
            }
        }
        Ok(Tensor::from_contiguous(out, self.shape.clone()))
    }

    /// Cross-entropy loss with internal softmax over the last axis.
    ///
    /// Computes `-sum(targets * log_softmax(logits)) / B` using a stable
    /// max-shifted log-softmax, where B is the batch row count (the
    /// product of all leading dimensions; 1 for rank-1). The loss is the mean
    /// over batch rows (ruling XENTDIV), not over classes.
    /// Operates on rank-1 (single example) or rank-2 (batched, row-wise).
    ///
    /// Domain validation: non-empty, finite logits, finite targets,
    /// targets in [0, 1], matching shapes, rank 1 or 2.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any domain constraint is violated.
    pub fn crux_entropia(&self, targets: &Tensor<f32>) -> Result<f32, &'static str> {
        if self.element_count() == 0 {
            return Err(ERR_CRUX_ENTROPIA_EMPTY_TENSOR);
        }
        // A target view can invoke user callbacks while it is read. Snapshot
        // logits first and release their guard before those callbacks, keeping
        // the original operand-read order without holding a lock across them.
        let (logits_read, targets_read) = if !Self::admits_dense_loop_side(targets) {
            let logits = match self.logical_read()? {
                LogicalRead::Borrowed { guard, count } => guard[..count].to_vec(),
                LogicalRead::Owned(values) => values,
            };
            (LogicalRead::Owned(logits), targets.logical_read()?)
        } else {
            acquire_logical_reads2(self, targets)?
        };
        for &value in logits_read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_CRUX_ENTROPIA_NON_FINITE_INPUT);
            }
        }
        for &value in targets_read.as_slice() {
            if !value.is_finite() {
                return Err(ERR_CRUX_ENTROPIA_TARGET_NON_FINITE);
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(ERR_CRUX_ENTROPIA_TARGET_RANGE);
            }
        }
        if self.magnitudines() != targets.magnitudines() {
            return Err(ERR_CRUX_ENTROPIA_SHAPE_MISMATCH);
        }
        let rank = self.shape.len();
        if !(1..=2).contains(&rank) {
            return Err(ERR_CRUX_ENTROPIA_RANK);
        }

        // The batch row count (product of the leading dimensions; 1 for rank-1)
        // must use integer-to-float rounding; repeated f32 addition stops
        // advancing once the count exceeds f32's consecutive integer range.
        #[allow(clippy::cast_precision_loss)]
        let batch = self.shape[..rank - 1].iter().product::<usize>() as f32;

        // Preserve the validated targets while releasing both guards before
        // the second logits read, which may invoke edge callbacks.
        let validated_targets = targets_read.as_slice().to_vec();
        drop(logits_read);
        drop(targets_read);
        let logits_read = self.logical_read()?;
        let logits = logits_read.as_slice();
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(ERR_SOFTMAX_NON_FINITE_INPUT);
        }
        let width = self.shape[rank - 1];
        let mut sum = 0.0_f64;
        for (row, targets) in logits
            .chunks_exact(width)
            .zip(validated_targets.chunks_exact(width))
        {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            // Remove one maximal term before summing, so a confident row's
            // small tail is not rounded away by adding it to 1.0.
            let mut skipped_max = false;
            let tail = row.iter().fold(0.0_f64, |sum, value| {
                if !skipped_max && *value == max {
                    skipped_max = true;
                    sum
                } else {
                    sum + (f64::from(*value) - f64::from(max)).exp()
                }
            });
            let log_sum = tail.ln_1p();
            for (&value, &target) in row.iter().zip(targets) {
                if target != 0.0 {
                    // Accumulate in f64 before dividing: f32 per-contribution
                    // division can erase subnormals, while an f32 sum can
                    // overflow even when the final mean is representable.
                    let difference = f64::from(value) - f64::from(max);
                    sum -= f64::from(target) * (difference - log_sum);
                }
            }
        }
        // Mean over the batch rows (ruling XENTDIV), not over classes.
        // For rank-1 shape [C]: batch = 1.
        // For rank-2 shape [B, C]: batch = B.
        Ok((sum / f64::from(batch)) as f32)
    }

    /// Elementwise scalar multiplication preserving tensor shape.
    ///
    /// # Errors
    ///
    /// Returns an error when a logical read is unresolved or a custom edge
    /// policy produces an invalid coordinate.
    pub fn scala(&self, factor: f32) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        Ok(Tensor::from_contiguous(
            read.as_slice()
                .iter()
                .copied()
                .map(|value| value * factor)
                .collect(),
            self.shape.clone(),
        ))
    }

    /// Elementwise checked division after NumPy-style broadcast unification.
    ///
    /// # Errors
    ///
    /// Returns `Err` if shapes are not broadcast-compatible, the element count
    /// overflows, any input is non-finite, the denominator is zero, or the
    /// result is non-finite.
    pub fn divide(&self, other: &Tensor<f32>) -> Result<Tensor<f32>, &'static str> {
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let count = checked_allocation_count::<f32>(&shape)?;
        let data = elementwise_data(self, other, &shape, count, checked_divide_f32)?;
        Ok(Tensor::from_contiguous(data, shape))
    }

    /// Elementwise checked reciprocal preserving tensor shape.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any input is non-finite, zero, or the division
    /// produces a non-finite result.
    pub fn reciproca(&self) -> Result<Tensor<f32>, &'static str> {
        let read = self.logical_read()?;
        let data = read
            .as_slice()
            .iter()
            .copied()
            .map(|value| checked_divide_f32(1.0, value))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Tensor::from_contiguous(data, self.shape.clone()))
    }

    /// Mean of all elements as an f32 scalar: `sum / count`.
    ///
    /// An empty tensor has sum 0 and count 0, so its mean is NaN (0/0), the
    /// same as every other target (need 3c8a23b9).
    ///
    /// # Errors
    ///
    /// Returns `Err` if the tensor's storage cannot be read.
    pub fn media(&self) -> Result<f32, &'static str> {
        let count = self.element_count();
        let sum = match self.logical_read()? {
            LogicalRead::Borrowed { guard, count } => {
                sum_f32_as_f64(guard[..count].iter().copied())
            }
            LogicalRead::Owned(values) => sum_f32_as_f64(values.iter().copied()),
        };
        // The runner divides the wide sum before rounding the f32 result.
        #[allow(clippy::cast_precision_loss)]
        let count = count as f64;
        #[allow(clippy::cast_possible_truncation)]
        let mean = (sum / count) as f32;
        Ok(mean)
    }

    /// Layer normalization over a specified axis.
    ///
    /// Computes `(x - mean) / sqrt(var + eps)` followed by optional affine
    /// transform `result * gamma + beta`. Mean and variance are computed
    /// over the normalization axis independently for each slice.
    ///
    /// Domain validation rejects non-finite input, empty tensors, rank > 2,
    /// out-of-range axis, shape-mismatched gamma/beta, non-finite
    /// gamma/beta, and invalid epsilon.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any domain constraint is violated.
    pub fn layernorm(
        &self,
        axis: i64,
        epsilon: f32,
        gamma: Option<&Tensor<f32>>,
        beta: Option<&Tensor<f32>>,
    ) -> Result<Tensor<f32>, &'static str> {
        // Domain validation
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ERR_LAYERNORM_EPSILON_INVALID);
        }
        let rank = self.shape.len();
        if self.element_count() == 0 {
            return Err(ERR_LAYERNORM_EMPTY_TENSOR);
        }
        if rank > 2 {
            return Err(ERR_LAYERNORM_RANK_TOO_HIGH);
        }
        if rank == 0 {
            return Err(ERR_LAYERNORM_RANK_TOO_HIGH);
        }
        let axis_usize = parse_non_negative(axis, ERR_LAYERNORM_AXIS_OUT_OF_RANGE)?;
        if axis_usize >= rank {
            return Err(ERR_LAYERNORM_AXIS_OUT_OF_RANGE);
        }

        {
            let input_read = self.logical_read()?;
            for &value in input_read.as_slice() {
                if !value.is_finite() {
                    return Err(ERR_LAYERNORM_NON_FINITE_INPUT);
                }
            }
        }

        // Validate gamma before beta; each logical read is released before
        // acquiring the combined reads below, preserving the historical error
        // precedence without holding competing operand locks.
        if let Some(g) = gamma {
            let gamma_read = g.logical_read()?;
            if g.shape.len() != 1 || g.shape[0] != self.shape[axis_usize] {
                return Err(ERR_LAYERNORM_GAMMA_SHAPE_MISMATCH);
            }
            for &value in gamma_read.as_slice() {
                if !value.is_finite() {
                    return Err(ERR_LAYERNORM_GAMMA_NON_FINITE);
                }
            }
        }

        if let Some(b) = beta {
            let beta_read = b.logical_read()?;
            if b.shape.len() != 1 || b.shape[0] != self.shape[axis_usize] {
                return Err(ERR_LAYERNORM_BETA_SHAPE_MISMATCH);
            }
            for &value in beta_read.as_slice() {
                if !value.is_finite() {
                    return Err(ERR_LAYERNORM_BETA_NON_FINITE);
                }
            }
        }

        let reads = acquire_layernorm_reads(self, gamma, beta)?;
        let input_data = reads.get(0).expect("input read is present");
        let gamma_data = reads.get(1);
        let beta_data = reads.get(2);
        if rank == 1 {
            Ok(layernorm_rank1(input_data, epsilon, gamma_data, beta_data))
        } else {
            Ok(layernorm_rank2(
                input_data,
                self.shape[0],
                self.shape[1],
                axis_usize,
                epsilon,
                gamma_data,
                beta_data,
            ))
        }
    }
}

fn layernorm_moments<I>(values: I) -> (f32, f32)
where
    I: Iterator<Item = f32> + Clone,
{
    // The moments accumulate in f64 so finite f32 inputs do not overflow their
    // sums. The runtime intentionally narrows each completed moment to f32.
    #[allow(clippy::cast_precision_loss)]
    let count = values.clone().count() as f64;
    let mean = values.clone().map(f64::from).sum::<f64>() / count;
    #[allow(clippy::cast_possible_truncation)]
    let mean = mean as f32;
    let variance = values
        .map(|value| {
            let distance = f64::from(value) - f64::from(mean);
            distance * distance
        })
        .sum::<f64>()
        / count;
    #[allow(clippy::cast_possible_truncation)]
    let variance = variance as f32;
    (mean, variance)
}

fn layernorm_value(
    value: f32,
    mean: f32,
    variance: f32,
    epsilon: f32,
    affine_index: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
) -> f32 {
    let inverse_standard_deviation = 1.0 / (variance + epsilon).sqrt();
    let normalized = (value - mean) * inverse_standard_deviation;
    match (gamma, beta) {
        (Some(gamma), Some(beta)) => normalized * gamma[affine_index] + beta[affine_index],
        (Some(gamma), None) => normalized * gamma[affine_index],
        (None, Some(beta)) => normalized + beta[affine_index],
        (None, None) => normalized,
    }
}

fn layernorm_rank1(
    input: &[f32],
    epsilon: f32,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
) -> Tensor<f32> {
    let (mean, variance) = layernorm_moments(input.iter().copied());
    let result = input
        .iter()
        .enumerate()
        .map(|(index, &value)| layernorm_value(value, mean, variance, epsilon, index, gamma, beta))
        .collect();
    Tensor::from_contiguous(result, vec![input.len()])
}

fn layernorm_rank2(
    input: &[f32],
    rows: usize,
    columns: usize,
    axis: usize,
    epsilon: f32,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
) -> Tensor<f32> {
    let mut result = vec![0.0_f32; rows * columns];
    if axis == 1 {
        for row in 0..rows {
            let row_start = row * columns;
            let row_end = row_start + columns;
            let (mean, variance) = layernorm_moments(input[row_start..row_end].iter().copied());
            for column in 0..columns {
                let index = row_start + column;
                result[index] =
                    layernorm_value(input[index], mean, variance, epsilon, column, gamma, beta);
            }
        }
    } else {
        for column in 0..columns {
            let values = (0..rows).map(|row| input[row * columns + column]);
            let (mean, variance) = layernorm_moments(values);
            for row in 0..rows {
                let index = row * columns + column;
                result[index] =
                    layernorm_value(input[index], mean, variance, epsilon, row, gamma, beta);
            }
        }
    }
    Tensor::from_contiguous(result, vec![rows, columns])
}

fn checked_divide_f32(numerator: f32, denominator: f32) -> Result<f32, &'static str> {
    if !numerator.is_finite() || !denominator.is_finite() {
        return Err(ERR_DIVIDE_NON_FINITE_INPUT);
    }
    if denominator == 0.0 {
        return Err(ERR_DIVIDE_ZERO_DENOMINATOR);
    }
    let result = numerator / denominator;
    if !result.is_finite() {
        return Err(ERR_DIVIDE_NON_FINITE_RESULT);
    }
    Ok(result)
}

/// The multiplication policy of a contraction's element width. `f32` widens
/// every product to `f64` and rounds once when the completed dot product is
/// stored, which is the rule `runtime/c/faber_tensor.inc` applies; every other
/// carrier folds in its own width.
pub trait MatmulElement: Copy + Default {
    /// The width products accumulate in before the single store rounding.
    type Accumulator: Copy
        + Default
        + std::ops::Add<Output = Self::Accumulator>
        + std::ops::Mul<Output = Self::Accumulator>
        + From<Self>;

    /// Round a completed dot product to the element width.
    fn round_cell(accumulator: Self::Accumulator) -> Self;
}

macro_rules! matmul_element_carrier {
    ($($element:ty),* $(,)?) => {
        $(
            impl MatmulElement for $element {
                type Accumulator = Self;
                #[inline]
                fn round_cell(accumulator: Self::Accumulator) -> Self {
                    accumulator
                }
            }
        )*
    };
}

matmul_element_carrier!(i8, i16, i32, i64, u8, u16, u32, u64, f64);

impl MatmulElement for f32 {
    type Accumulator = f64;
    #[inline]
    fn round_cell(accumulator: Self::Accumulator) -> Self {
        // The tensor cell is f32; this is its one required final rounding.
        #[allow(clippy::cast_possible_truncation)]
        let rounded = accumulator as f32;
        rounded
    }
}

/// Shape facts of a dense `matmul`: `batches` receiver matrices of
/// `rows × inner`, each multiplied by an argument matrix of `inner × columns`.
/// Argument matrix `b / rhs_batch_divisor` serves receiver batch `b`, which is
/// how trailing receiver batch axes broadcast one argument matrix.
struct MatmulDense {
    batches: usize,
    rows: usize,
    inner: usize,
    columns: usize,
    rhs_batch_divisor: usize,
}

/// `matmul` over two standard-layout tensors, or `None` when either operand
/// is a view (strides, offset, view layers) and must take the per-element
/// layer machinery.
///
/// i-k-j over the locked buffers: each output element still receives
/// `((0 + p₀) + p₁) + …` with `pₖ = lhs[i,k] · rhs[k,j]` in ascending `k`, the
/// exact sequence the per-element contraction produced, so the result is
/// bit-identical, rounding once per cell in [`MatmulElement`]. What changes is
/// the cost: no lock, bounds check, or offset computation per multiply-add, and
/// the inner loop runs over contiguous memory. A buffer shared by both operands
/// is locked once (`std::sync::Mutex` is not reentrant); distinct buffers lock
/// receiver, then argument, the order every two-lock site in this file keeps.
fn matmul_dense<T>(lhs: &Tensor<T>, rhs: &Tensor<T>, shape: &MatmulDense) -> Option<Vec<T>>
where
    T: MatmulElement,
{
    if !lhs.is_standard_layout() || !rhs.is_standard_layout() {
        return None;
    }
    let lhs_guard;
    let rhs_guard;
    let (lhs_data, rhs_data): (&[T], &[T]) = if Arc::ptr_eq(&lhs.data, &rhs.data) {
        lhs_guard = tensor_data(&lhs.data);
        (&lhs_guard[..], &lhs_guard[..])
    } else {
        lhs_guard = tensor_data(&lhs.data);
        rhs_guard = tensor_data(&rhs.data);
        (&lhs_guard[..], &rhs_guard[..])
    };

    let MatmulDense {
        batches,
        rows,
        inner,
        columns,
        rhs_batch_divisor,
    } = *shape;
    let lhs_matrix = rows * inner;
    let rhs_matrix = inner * columns;
    let out_matrix = rows * columns;
    let rhs_batches = batches.div_ceil(rhs_batch_divisor.max(1));
    if lhs_data.len() < batches * lhs_matrix || rhs_data.len() < rhs_batches * rhs_matrix {
        return None;
    }

    let mut out = vec![T::default(); batches * out_matrix];
    for batch in 0..batches {
        let lhs_rows = &lhs_data[batch * lhs_matrix..][..lhs_matrix];
        let rhs_rows = &rhs_data[(batch / rhs_batch_divisor.max(1)) * rhs_matrix..][..rhs_matrix];
        let out_rows = &mut out[batch * out_matrix..][..out_matrix];
        matmul_rows(lhs_rows, rhs_rows, out_rows, rows, inner, columns);
    }
    Some(out)
}

/// k-blocking width for the generic contraction. The k loop runs in blocks
/// of this many inner products, outermost, so a row pass touches one rhs
/// block at a time; each output element still folds its products in
/// ascending `k`, which keeps the result bit-identical to the unblocked
/// contraction.
const MATMUL_ROWS_K_BLOCK: usize = 64;

fn matmul_rows<T>(
    lhs_rows: &[T],
    rhs_rows: &[T],
    out_rows: &mut [T],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    T: MatmulElement,
{
    if rows == 0 {
        return;
    }

    let lhs_count = rows * inner;
    let output_count = rows * columns;
    let lhs_rows = &lhs_rows[..lhs_count];
    let out_rows = &mut out_rows[..output_count];
    if inner == 0 || columns == 0 {
        return;
    }
    let rhs_rows = &rhs_rows[..inner * columns];

    // The cells accumulate in the element width's accumulator so the single
    // rounding to `T` happens once per cell, after the complete dot product.
    let mut accumulators = vec![T::Accumulator::default(); output_count];
    for k_start in (0..inner).step_by(MATMUL_ROWS_K_BLOCK) {
        let k_end = (k_start + MATMUL_ROWS_K_BLOCK).min(inner);
        for (lhs_row, accumulator_row) in lhs_rows
            .chunks_exact(inner)
            .zip(accumulators.chunks_exact_mut(columns))
        {
            for (a, rhs_row) in lhs_row[k_start..k_end]
                .iter()
                .zip(rhs_rows[k_start * columns..k_end * columns].chunks_exact(columns))
            {
                let a = T::Accumulator::from(*a);
                for (slot, b) in accumulator_row.iter_mut().zip(rhs_row) {
                    *slot = *slot + a * T::Accumulator::from(*b);
                }
            }
        }
    }
    for (slot, accumulator) in out_rows.iter_mut().zip(accumulators.iter()) {
        *slot = T::round_cell(*accumulator);
    }
}

fn matmul_parallel_rows_float<T>(
    lhs_rows: &[T],
    rhs_rows: &[T],
    out_rows: &mut [T],
    rows: usize,
    inner: usize,
    columns: usize,
    workers: usize,
    kernel: fn(&[T], &[T], &mut [T], usize, usize, usize),
) where
    T: Send + Sync,
{
    if rows == 0 || columns == 0 {
        return;
    }
    let workers = workers.max(1).min(rows);
    if workers == 1 {
        kernel(lhs_rows, rhs_rows, out_rows, rows, inner, columns);
        return;
    }

    let rows_per_chunk = rows.div_ceil(workers);
    let output_chunk_size = rows_per_chunk * columns;
    matmul_float_pool().scope(|scope| {
        for (chunk_index, out_chunk) in out_rows.chunks_mut(output_chunk_size).enumerate() {
            let row_start = chunk_index * rows_per_chunk;
            let chunk_rows = out_chunk.len() / columns;
            let lhs_chunk = &lhs_rows[row_start * inner..][..chunk_rows * inner];
            scope.spawn(move |_| {
                kernel(lhs_chunk, rhs_rows, out_chunk, chunk_rows, inner, columns);
            });
        }
    });
}

fn matmul_float_tails<T>(
    lhs_rows: &[T],
    rhs_rows: &[T],
    out_rows: &mut [T],
    rows: usize,
    inner: usize,
    columns: usize,
    row_start: usize,
    column_start: usize,
) where
    T: MatmulElement,
{
    for row in row_start..rows {
        for column in 0..column_start {
            let mut accumulator = T::Accumulator::default();
            for k in 0..inner {
                let product = T::Accumulator::from(lhs_rows[row * inner + k])
                    * T::Accumulator::from(rhs_rows[k * columns + column]);
                accumulator = accumulator + product;
            }
            out_rows[row * columns + column] = T::round_cell(accumulator);
        }
    }
    for row in 0..rows {
        for column in column_start..columns {
            let mut accumulator = T::Accumulator::default();
            for k in 0..inner {
                let product = T::Accumulator::from(lhs_rows[row * inner + k])
                    * T::Accumulator::from(rhs_rows[k * columns + column]);
                accumulator = accumulator + product;
            }
            out_rows[row * columns + column] = T::round_cell(accumulator);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
macro_rules! define_scalar_float_matmul_kernel {
    ($name:ident, $float:ty, $accumulator:ty) => {
        fn $name(
            lhs_rows: &[$float],
            rhs_rows: &[$float],
            out_rows: &mut [$float],
            rows: usize,
            inner: usize,
            columns: usize,
        ) {
            const TILE: usize = 4;
            let full_rows = rows / TILE * TILE;
            let full_columns = columns / TILE * TILE;
            for row_base in (0..full_rows).step_by(TILE) {
                for column_base in (0..full_columns).step_by(TILE) {
                    let mut accumulators = [[0.0 as $accumulator; TILE]; TILE];
                    for k in 0..inner {
                        let rhs_start = k * columns + column_base;
                        let rhs_values = [
                            rhs_rows[rhs_start],
                            rhs_rows[rhs_start + 1],
                            rhs_rows[rhs_start + 2],
                            rhs_rows[rhs_start + 3],
                        ];
                        let lhs_start = row_base * inner + k;
                        for row_lane in 0..TILE {
                            let lhs_value =
                                <$accumulator>::from(lhs_rows[lhs_start + row_lane * inner]);
                            for column_lane in 0..TILE {
                                let product =
                                    lhs_value * <$accumulator>::from(rhs_values[column_lane]);
                                accumulators[row_lane][column_lane] =
                                    accumulators[row_lane][column_lane] + product;
                            }
                        }
                    }
                    for row_lane in 0..TILE {
                        let output_start = (row_base + row_lane) * columns + column_base;
                        for column_lane in 0..TILE {
                            out_rows[output_start + column_lane] =
                                <$float as MatmulElement>::round_cell(
                                    accumulators[row_lane][column_lane],
                                );
                        }
                    }
                }
            }
            matmul_float_tails(
                lhs_rows,
                rhs_rows,
                out_rows,
                rows,
                inner,
                columns,
                full_rows,
                full_columns,
            );
        }
    };
}

#[cfg(not(target_arch = "aarch64"))]
define_scalar_float_matmul_kernel!(matmul_rows_f32_scalar, f32, f64);
#[cfg(not(target_arch = "aarch64"))]
define_scalar_float_matmul_kernel!(matmul_rows_f64_scalar, f64, f64);

// The 4×4 f32 tile widens each product with an f64 lane pair and keeps the
// whole dot product in f64, so each output cell rounds exactly once when the
// completed dot product is stored.
#[cfg(target_arch = "aarch64")]
fn matmul_rows_f32(
    lhs_rows: &[f32],
    rhs_rows: &[f32],
    out_rows: &mut [f32],
    rows: usize,
    inner: usize,
    columns: usize,
) {
    use std::arch::aarch64::{
        vaddq_f64, vcombine_f32, vcvt_f32_f64, vcvt_f64_f32, vcvt_high_f64_f32, vdupq_n_f64,
        vget_low_f32, vld1q_f32, vmulq_f64, vst1q_f32,
    };

    const TILE: usize = 4;
    let full_rows = rows / TILE * TILE;
    let full_columns = columns / TILE * TILE;
    for row_base in (0..full_rows).step_by(TILE) {
        for column_base in (0..full_columns).step_by(TILE) {
            // SAFETY: each vector access lies within the complete 4×4 tile
            // admitted by these loop bounds; the dense caller validates the
            // operand and output lengths before entering this kernel.
            unsafe {
                let mut c00 = vdupq_n_f64(0.0);
                let mut c01 = vdupq_n_f64(0.0);
                let mut c10 = vdupq_n_f64(0.0);
                let mut c11 = vdupq_n_f64(0.0);
                let mut c20 = vdupq_n_f64(0.0);
                let mut c21 = vdupq_n_f64(0.0);
                let mut c30 = vdupq_n_f64(0.0);
                let mut c31 = vdupq_n_f64(0.0);
                for k in 0..inner {
                    let rhs_start = k * columns + column_base;
                    let b = vld1q_f32(rhs_rows.as_ptr().add(rhs_start));
                    let b0 = vcvt_f64_f32(vget_low_f32(b));
                    let b1 = vcvt_high_f64_f32(b);
                    let lhs_start = row_base * inner + k;
                    let lhs_ptr = lhs_rows.as_ptr().add(lhs_start);
                    let a0 = vdupq_n_f64(f64::from(*lhs_ptr));
                    let a1 = vdupq_n_f64(f64::from(*lhs_ptr.add(inner)));
                    let a2 = vdupq_n_f64(f64::from(*lhs_ptr.add(2 * inner)));
                    let a3 = vdupq_n_f64(f64::from(*lhs_ptr.add(3 * inner)));
                    c00 = vaddq_f64(c00, vmulq_f64(a0, b0));
                    c01 = vaddq_f64(c01, vmulq_f64(a0, b1));
                    c10 = vaddq_f64(c10, vmulq_f64(a1, b0));
                    c11 = vaddq_f64(c11, vmulq_f64(a1, b1));
                    c20 = vaddq_f64(c20, vmulq_f64(a2, b0));
                    c21 = vaddq_f64(c21, vmulq_f64(a2, b1));
                    c30 = vaddq_f64(c30, vmulq_f64(a3, b0));
                    c31 = vaddq_f64(c31, vmulq_f64(a3, b1));
                }
                let output_start = row_base * columns + column_base;
                vst1q_f32(
                    out_rows.as_mut_ptr().add(output_start),
                    vcombine_f32(vcvt_f32_f64(c00), vcvt_f32_f64(c01)),
                );
                vst1q_f32(
                    out_rows.as_mut_ptr().add(output_start + columns),
                    vcombine_f32(vcvt_f32_f64(c10), vcvt_f32_f64(c11)),
                );
                vst1q_f32(
                    out_rows.as_mut_ptr().add(output_start + 2 * columns),
                    vcombine_f32(vcvt_f32_f64(c20), vcvt_f32_f64(c21)),
                );
                vst1q_f32(
                    out_rows.as_mut_ptr().add(output_start + 3 * columns),
                    vcombine_f32(vcvt_f32_f64(c30), vcvt_f32_f64(c31)),
                );
            }
        }
    }
    matmul_float_tails(
        lhs_rows,
        rhs_rows,
        out_rows,
        rows,
        inner,
        columns,
        full_rows,
        full_columns,
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_rows_f32(
    lhs_rows: &[f32],
    rhs_rows: &[f32],
    out_rows: &mut [f32],
    rows: usize,
    inner: usize,
    columns: usize,
) {
    matmul_rows_f32_scalar(lhs_rows, rhs_rows, out_rows, rows, inner, columns);
}

// The 4×4 f64 tile uses two RHS vectors per k and reuses them across rows.
// Each accumulator lane follows its own ascending-k multiply-then-add fold.
#[cfg(target_arch = "aarch64")]
fn matmul_rows_f64(
    lhs_rows: &[f64],
    rhs_rows: &[f64],
    out_rows: &mut [f64],
    rows: usize,
    inner: usize,
    columns: usize,
) {
    use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64};

    const TILE: usize = 4;
    let full_rows = rows / TILE * TILE;
    let full_columns = columns / TILE * TILE;
    for row_base in (0..full_rows).step_by(TILE) {
        for column_base in (0..full_columns).step_by(TILE) {
            // SAFETY: each vector access lies within the complete 4×4 tile
            // admitted by these loop bounds; the dense caller validates the
            // operand and output lengths before entering this kernel.
            unsafe {
                let mut c00 = vdupq_n_f64(0.0);
                let mut c01 = vdupq_n_f64(0.0);
                let mut c10 = vdupq_n_f64(0.0);
                let mut c11 = vdupq_n_f64(0.0);
                let mut c20 = vdupq_n_f64(0.0);
                let mut c21 = vdupq_n_f64(0.0);
                let mut c30 = vdupq_n_f64(0.0);
                let mut c31 = vdupq_n_f64(0.0);
                for k in 0..inner {
                    let rhs_start = k * columns + column_base;
                    let b0 = vld1q_f64(rhs_rows.as_ptr().add(rhs_start));
                    let b1 = vld1q_f64(rhs_rows.as_ptr().add(rhs_start + 2));
                    let lhs_start = row_base * inner + k;
                    let lhs_ptr = lhs_rows.as_ptr().add(lhs_start);
                    let a0 = vdupq_n_f64(*lhs_ptr);
                    let a1 = vdupq_n_f64(*lhs_ptr.add(inner));
                    let a2 = vdupq_n_f64(*lhs_ptr.add(2 * inner));
                    let a3 = vdupq_n_f64(*lhs_ptr.add(3 * inner));
                    c00 = vaddq_f64(c00, vmulq_f64(a0, b0));
                    c01 = vaddq_f64(c01, vmulq_f64(a0, b1));
                    c10 = vaddq_f64(c10, vmulq_f64(a1, b0));
                    c11 = vaddq_f64(c11, vmulq_f64(a1, b1));
                    c20 = vaddq_f64(c20, vmulq_f64(a2, b0));
                    c21 = vaddq_f64(c21, vmulq_f64(a2, b1));
                    c30 = vaddq_f64(c30, vmulq_f64(a3, b0));
                    c31 = vaddq_f64(c31, vmulq_f64(a3, b1));
                }
                let output_start = row_base * columns + column_base;
                vst1q_f64(out_rows.as_mut_ptr().add(output_start), c00);
                vst1q_f64(out_rows.as_mut_ptr().add(output_start + 2), c01);
                vst1q_f64(out_rows.as_mut_ptr().add(output_start + columns), c10);
                vst1q_f64(out_rows.as_mut_ptr().add(output_start + columns + 2), c11);
                vst1q_f64(out_rows.as_mut_ptr().add(output_start + 2 * columns), c20);
                vst1q_f64(
                    out_rows.as_mut_ptr().add(output_start + 2 * columns + 2),
                    c21,
                );
                vst1q_f64(out_rows.as_mut_ptr().add(output_start + 3 * columns), c30);
                vst1q_f64(
                    out_rows.as_mut_ptr().add(output_start + 3 * columns + 2),
                    c31,
                );
            }
        }
    }
    matmul_float_tails(
        lhs_rows,
        rhs_rows,
        out_rows,
        rows,
        inner,
        columns,
        full_rows,
        full_columns,
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_rows_f64(
    lhs_rows: &[f64],
    rhs_rows: &[f64],
    out_rows: &mut [f64],
    rows: usize,
    inner: usize,
    columns: usize,
) {
    matmul_rows_f64_scalar(lhs_rows, rhs_rows, out_rows, rows, inner, columns);
}

fn matmul_dense_float<T>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    rows: usize,
    inner: usize,
    columns: usize,
    workers: usize,
    kernel: fn(&[T], &[T], &mut [T], usize, usize, usize),
) -> Option<Vec<T>>
where
    T: Clone + Default + Send + Sync,
{
    if !lhs.is_standard_layout() || !rhs.is_standard_layout() {
        return None;
    }
    let lhs_matrix = rows.checked_mul(inner)?;
    let rhs_matrix = inner.checked_mul(columns)?;
    let out_count = checked_allocation_count::<T>(&[rows, columns]).ok()?;

    let lhs_guard;
    let rhs_guard;
    let (lhs_data, rhs_data): (&[T], &[T]) = if Arc::ptr_eq(&lhs.data, &rhs.data) {
        lhs_guard = tensor_data(&lhs.data);
        (&lhs_guard[..], &lhs_guard[..])
    } else {
        lhs_guard = tensor_data(&lhs.data);
        rhs_guard = tensor_data(&rhs.data);
        (&lhs_guard[..], &rhs_guard[..])
    };
    if lhs_data.len() < lhs_matrix || rhs_data.len() < rhs_matrix {
        return None;
    }

    let mut out = vec![T::default(); out_count];
    matmul_parallel_rows_float(
        lhs_data, rhs_data, &mut out, rows, inner, columns, workers, kernel,
    );
    Some(out)
}

macro_rules! impl_float_matmul_methods {
    ($float:ty, $kernel:ident) => {
        impl Tensor<$float> {
            /// Dense matrix multiplication using an ascending-k register tile.
            /// Other shapes and layouts retain the general tensor contraction.
            #[doc(hidden)]
            pub fn matmul_float(&self, other: &Self) -> Result<Self, &'static str> {
                let (rows, inner) = match self.shape.as_slice() {
                    [rows, inner] => (*rows, *inner),
                    _ => return self.matmul(other),
                };
                let (rhs_inner, columns) = match other.shape.as_slice() {
                    [rhs_inner, columns] => (*rhs_inner, *columns),
                    _ => return self.matmul(other),
                };
                if inner != rhs_inner {
                    return self.matmul(other);
                }
                match matmul_dense_float(self, other, rows, inner, columns, 1, $kernel) {
                    Some(result) => Ok(Tensor::from_contiguous(result, vec![rows, columns])),
                    None => self.matmul(other),
                }
            }

            /// Float matrix multiplication with independent row workers for large dense products.
            #[doc(hidden)]
            pub fn matmul_parallel_float(&self, other: &Self) -> Result<Self, &'static str> {
                let (rows, inner) = match self.shape.as_slice() {
                    [rows, inner] => (*rows, *inner),
                    _ => return self.matmul(other),
                };
                let (rhs_inner, columns) = match other.shape.as_slice() {
                    [rhs_inner, columns] => (*rhs_inner, *columns),
                    _ => return self.matmul(other),
                };
                if inner != rhs_inner {
                    return self.matmul(other);
                }
                if !matmul_parallel_product_is_large_enough(rows, inner, columns) {
                    return self.matmul_float(other);
                }

                let workers = matmul_parallel_worker_count(rows);
                if workers == 1 {
                    return self.matmul(other);
                }
                match matmul_dense_float(self, other, rows, inner, columns, workers, $kernel) {
                    Some(result) => Ok(Tensor::from_contiguous(result, vec![rows, columns])),
                    None => self.matmul(other),
                }
            }
        }
    };
}

impl_float_matmul_methods!(f32, matmul_rows_f32);
impl_float_matmul_methods!(f64, matmul_rows_f64);

fn matmul_parallel_rows<T>(
    lhs_rows: &[T],
    rhs_rows: &[T],
    out_rows: &mut [T],
    rows: usize,
    inner: usize,
    columns: usize,
    workers: usize,
) where
    T: MatmulElement + Send + Sync,
{
    if rows == 0 || columns == 0 {
        return;
    }
    let workers = workers.max(1).min(rows);
    if workers == 1 {
        matmul_rows(lhs_rows, rhs_rows, out_rows, rows, inner, columns);
        return;
    }

    let rows_per_chunk = rows.div_ceil(workers);
    let output_chunk_size = rows_per_chunk * columns;
    matmul_float_pool().scope(|scope| {
        for (chunk_index, out_chunk) in out_rows.chunks_mut(output_chunk_size).enumerate() {
            let row_start = chunk_index * rows_per_chunk;
            let chunk_rows = out_chunk.len() / columns;
            let lhs_chunk = &lhs_rows[row_start * inner..][..chunk_rows * inner];
            scope.spawn(move |_| {
                #[cfg(test)]
                if rayon::current_thread_index().is_some() {
                    MATMUL_PARALLEL_ROWS_POOL_CHUNKS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                matmul_rows(lhs_chunk, rhs_rows, out_chunk, chunk_rows, inner, columns);
            });
        }
    });
}

fn matmul_parallel_dense<T>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    rows: usize,
    inner: usize,
    columns: usize,
    workers: usize,
) -> Option<Vec<T>>
where
    T: Clone + MatmulElement + Send + Sync,
{
    if !lhs.is_standard_layout() || !rhs.is_standard_layout() {
        return None;
    }
    let lhs_matrix = rows.checked_mul(inner)?;
    let rhs_matrix = inner.checked_mul(columns)?;
    let out_count = checked_allocation_count::<T>(&[rows, columns]).ok()?;

    let lhs_guard;
    let rhs_guard;
    let (lhs_data, rhs_data): (&[T], &[T]) = if Arc::ptr_eq(&lhs.data, &rhs.data) {
        lhs_guard = tensor_data(&lhs.data);
        (&lhs_guard[..], &lhs_guard[..])
    } else {
        lhs_guard = tensor_data(&lhs.data);
        rhs_guard = tensor_data(&rhs.data);
        (&lhs_guard[..], &rhs_guard[..])
    };
    if lhs_data.len() < lhs_matrix || rhs_data.len() < rhs_matrix {
        return None;
    }

    let mut out = vec![T::default(); out_count];
    matmul_parallel_rows(lhs_data, rhs_data, &mut out, rows, inner, columns, workers);
    Some(out)
}

// Row work runs on pooled workers; the measured dense-float crossover is near
// 16 million scalar products on the reference host.
const PARALLEL_PRODUCT_THRESHOLD: usize = 16_000_000;

fn matmul_parallel_product_is_large_enough(rows: usize, inner: usize, columns: usize) -> bool {
    rows.saturating_mul(inner).saturating_mul(columns) >= PARALLEL_PRODUCT_THRESHOLD
}

fn matmul_parallel_worker_count(rows: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let cap = std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(available);
    available.min(cap).min(rows).max(1)
}

/// `matmul` of two rank-2 operands (or a rank-2 receiver and a rank-1
/// argument, `columns == 1`) that carry strides but no view layers: a
/// transposed or sliced matrix.
///
/// The accumulation is the dense path's i-k-j, so the result is bit-identical
/// to the per-element contraction. Every element is read through a checked
/// offset, and any offset outside the buffer returns `None`, sending the call
/// back to the per-element path, which fails at that element exactly as it
/// always did. Operands with view layers (shifted or custom-edge views) are
/// never handled here.
fn matmul_strided_matrix<T>(
    lhs: &Tensor<T>,
    rhs: &Tensor<T>,
    rows: usize,
    inner: usize,
    columns: usize,
) -> Option<Vec<T>>
where
    T: MatmulElement,
{
    if lhs.logical_view.is_some() || rhs.logical_view.is_some() || lhs.shape.len() != 2 {
        return None;
    }
    // A rank-1 argument is an `inner × 1` matrix: its only stride walks `k`.
    let (rhs_k_stride, rhs_col_stride) = match rhs.strides.as_slice() {
        [k_stride, col_stride] => (*k_stride, *col_stride),
        [k_stride] => (*k_stride, 0),
        _ => return None,
    };
    let (lhs_row_stride, lhs_k_stride) = (lhs.strides[0], lhs.strides[1]);
    let offset_of = |base: usize, i: usize, i_stride: usize, j: usize, j_stride: usize| {
        i.checked_mul(i_stride)?
            .checked_add(j.checked_mul(j_stride)?)?
            .checked_add(base)
    };

    let lhs_guard;
    let rhs_guard;
    let (lhs_data, rhs_data): (&[T], &[T]) = if Arc::ptr_eq(&lhs.data, &rhs.data) {
        lhs_guard = tensor_data(&lhs.data);
        (&lhs_guard[..], &lhs_guard[..])
    } else {
        lhs_guard = tensor_data(&lhs.data);
        rhs_guard = tensor_data(&rhs.data);
        (&lhs_guard[..], &rhs_guard[..])
    };

    let mut out = vec![T::default(); rows * columns];
    let mut accumulators = vec![T::Accumulator::default(); rows * columns];
    for row in 0..rows {
        let accumulator_row = &mut accumulators[row * columns..][..columns];
        for k in 0..inner {
            let a = T::Accumulator::from(*lhs_data.get(offset_of(
                lhs.offset,
                row,
                lhs_row_stride,
                k,
                lhs_k_stride,
            )?)?);
            for (column, slot) in accumulator_row.iter_mut().enumerate() {
                let b = rhs_data.get(offset_of(
                    rhs.offset,
                    k,
                    rhs_k_stride,
                    column,
                    rhs_col_stride,
                )?)?;
                *slot = *slot + a * T::Accumulator::from(*b);
            }
        }
    }
    for (slot, accumulator) in out.iter_mut().zip(accumulators.iter()) {
        *slot = T::round_cell(*accumulator);
    }
    Some(out)
}

// WHY: matmul needs both `Add` and `Mul` trait bounds since the contraction
// sums products. Placing it in its own impl block keeps the `Add` bound
// scoped to matmul without polluting the elementwise `Mul` block.
impl<T> Tensor<T>
where
    T: Clone + MatmulElement,
{
    /// The locked-slice paths of `matmul`: dense operands, or (for a rank-2
    /// pair, `strided_ok`) strides-only views. `None` sends the call to the
    /// per-element contraction, which owns every error and view-layer case.
    fn matmul_fast(
        &self,
        other: &Tensor<T>,
        shape: &MatmulDense,
        strided_ok: bool,
    ) -> Option<Vec<T>> {
        matmul_dense(self, other, shape).or_else(|| {
            strided_ok
                .then(|| matmul_strided_matrix(self, other, shape.rows, shape.inner, shape.columns))
                .flatten()
        })
    }

    /// Matrix multiply `self × other`, including leading batched axes.
    ///
    /// # Errors
    ///
    /// A rank-2 receiver accepts a rank-1 vector or rank-2 matrix argument.
    /// Rank-3 and rank-4 receivers accept a rank-2-or-higher argument whose
    /// leading batch axes exactly match a prefix of the receiver's batch axes.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the receiver or argument rank is unsupported, the
    /// argument's batch prefix or contraction dimension does not match, or the
    /// result element count overflows.
    pub fn matmul(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        let receiver_rank = self.shape.len();
        if !(2..=4).contains(&receiver_rank) {
            return Err(ERR_MATMUL_RECEIVER_RANK);
        }

        let argument_rank = other.shape.len();
        if receiver_rank == 2 && argument_rank == 1 {
            let rows = self.shape[0];
            let inner = self.shape[1];
            if inner != other.shape[0] {
                return Err(ERR_MATMUL_INNER_DIMENSION);
            }
            let result_count = checked_allocation_count::<T>(&[rows])?;
            let dense = MatmulDense {
                batches: 1,
                rows,
                inner,
                columns: 1,
                rhs_batch_divisor: 1,
            };
            if let Some(result) = self.matmul_fast(other, &dense, true) {
                return Ok(Tensor::from_contiguous(result, vec![rows]));
            }
            let mut result = Vec::with_capacity(result_count);
            for row in 0..rows {
                let mut acc = T::Accumulator::default();
                for k in 0..inner {
                    acc = acc
                        + T::Accumulator::from(self.value_at_logical(&[row, k])?)
                            * T::Accumulator::from(other.value_at_logical(&[k])?);
                }
                result.push(T::round_cell(acc));
            }
            return Ok(Tensor::from_contiguous(result, vec![rows]));
        }

        if argument_rank < 2 || argument_rank > receiver_rank {
            return Err(ERR_MATMUL_ARGUMENT_RANK);
        }

        let receiver_batch_rank = receiver_rank - 2;
        let argument_batch_rank = argument_rank - 2;
        for axis in 0..argument_batch_rank {
            if self.shape[axis] != other.shape[axis] {
                return Err(ERR_MATMUL_BATCH_DIMENSION);
            }
        }

        let rows = self.shape[receiver_rank - 2];
        let inner = self.shape[receiver_rank - 1];
        let argument_inner = other.shape[argument_rank - 2];
        let columns = other.shape[argument_rank - 1];
        if inner != argument_inner {
            return Err(ERR_MATMUL_INNER_DIMENSION);
        }

        let mut result_shape = self.shape[..receiver_batch_rank].to_vec();
        result_shape.push(rows);
        result_shape.push(columns);
        let result_count = checked_allocation_count::<T>(&result_shape)?;
        let mut result = Vec::with_capacity(result_count);

        // WHY: explicit O(batch*M*K*N) contraction uses logical indices, so
        // materialized tensors and stride/offset views share one path. RHS
        // batch axes use the matching receiver prefix; any trailing receiver
        // batch axes broadcast the RHS matrix across them.
        if result_count == 0 {
            return Ok(Tensor::from_contiguous(result, result_shape));
        }
        let receiver_batch_shape = &self.shape[..receiver_batch_rank];
        let batch_count =
            checked_element_count_usize(receiver_batch_shape).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        // The argument's batch axes are a prefix of the receiver's; the
        // trailing receiver batch axes share one argument matrix.
        let trailing_batches = element_count_usize(&receiver_batch_shape[argument_batch_rank..]);
        let dense = MatmulDense {
            batches: batch_count,
            rows,
            inner,
            columns,
            rhs_batch_divisor: trailing_batches,
        };
        if let Some(result) =
            self.matmul_fast(other, &dense, receiver_rank == 2 && argument_rank == 2)
        {
            return Ok(Tensor::from_contiguous(result, result_shape));
        }
        for batch_ordinal in 0..batch_count {
            let receiver_batch = unravel_index(batch_ordinal, receiver_batch_shape);
            let mut lhs_index = receiver_batch.clone();
            lhs_index.push(0);
            lhs_index.push(0);
            let mut rhs_index = receiver_batch[..argument_batch_rank].to_vec();
            rhs_index.push(0);
            rhs_index.push(0);
            for row in 0..rows {
                lhs_index[receiver_batch_rank] = row;
                for column in 0..columns {
                    rhs_index[argument_batch_rank] = 0;
                    rhs_index[argument_batch_rank + 1] = column;
                    let mut acc = T::Accumulator::default();
                    for k in 0..inner {
                        lhs_index[receiver_batch_rank + 1] = k;
                        rhs_index[argument_batch_rank] = k;
                        acc = acc
                            + T::Accumulator::from(self.value_at_logical(&lhs_index)?)
                                * T::Accumulator::from(other.value_at_logical(&rhs_index)?);
                    }
                    result.push(T::round_cell(acc));
                }
            }
        }
        Ok(Tensor::from_contiguous(result, result_shape))
    }
}

impl<T> Tensor<T>
where
    T: Clone + MatmulElement + Send + Sync,
{
    /// Matrix multiply with a parallel path for large, standard-layout rank-2
    /// operands. Other shapes and small products use [`Tensor::matmul`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Tensor::matmul`].
    pub fn matmul_parallel(&self, other: &Tensor<T>) -> Result<Tensor<T>, &'static str> {
        let (rows, inner) = match self.shape.as_slice() {
            [rows, inner] => (*rows, *inner),
            _ => return self.matmul(other),
        };
        let (rhs_inner, columns) = match other.shape.as_slice() {
            [inner, columns] => (*inner, *columns),
            _ => return self.matmul(other),
        };
        if inner != rhs_inner || !matmul_parallel_product_is_large_enough(rows, inner, columns) {
            return self.matmul(other);
        }

        let workers = matmul_parallel_worker_count(rows);
        if workers == 1 {
            return self.matmul(other);
        }
        match matmul_parallel_dense(self, other, rows, inner, columns, workers) {
            Some(result) => Ok(Tensor::from_contiguous(result, vec![rows, columns])),
            None => self.matmul(other),
        }
    }
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tensor_loop_access_test.rs"]
mod loop_access_tests;
