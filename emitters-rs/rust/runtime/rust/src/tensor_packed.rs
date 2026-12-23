//! Bit-packed `tensor<uK|iK, …>` runtime carrier for generated Rust code.
//!
//! A non-native fixed-width integer tensor stores its elements contiguously
//! LSB-first in 32-bit words, each inner row padded to a whole number of words
//! (`ceil(inner_cols * K / 32)` words per row, matching
//! `radix_types::packed_tensor_word_count`). Every non-inner axis is row-major
//! over whole rows: a row is the atomic unit of layout, so reshapes that keep
//! the inner extent (of an unviewed tensor) and outer-axis slices are
//! zero-copy word-stream views, while layout-changing reshapes, outer-axis
//! regrouping of a view, transposes and partial inner-axis slices are refused
//! with their own layout fault texts rather than silently repacked.
//!
//! The scalar value surface is the element's native register carrier
//! (`u8`/`i8` … `u64`/`i64`, [`PackedNative`]): pack and unpack mask and
//! sign-extend at the exact K-bit boundary, and the trailing padding bits of
//! every inner row stay zero on construction, on write and on export.

// The word-stream machinery is bit arithmetic by nature: carriers narrow and
// widen between the exact `i128` value domain and their own widths, raw
// patterns move across `u128`/`u32`/`usize`, and every such cast is masked
// (`mask_value_bits`) or range-proved at its call, never trusted.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_ELEMENT_COUNT_OVERFLOW, ERR_FORMA_LAYOUT_NOT_VIEWABLE,
    ERR_FORMA_RESHAPE_COUNT, ERR_INDEX_OUT_OF_BOUNDS, ERR_NEGATIVE_DIM, ERR_PONDE_INVALID_INDEX,
    ERR_SECTIO_INVALID_SLICE_BOUNDS, ERR_TENSOR_EDGE_READ_ONLY,
};
use crate::contract::trap::BYTES_TENSOR_LENGTH_MISMATCH;
use crate::tensor::flat_offset_checked;

/// The bits of one packed word.
const WORD_BITS: u32 = 32;

/// The bits of one packed word, as a `usize`.
const WORD_BITS_USIZE: usize = WORD_BITS as usize;

/// The failure text of a `list<b8>` decode whose byte length is not
/// `4 * word_count` (the shared bytes-tensor text).
pub const PACKED_BYTES_LENGTH_MISMATCH: &str = BYTES_TENSOR_LENGTH_MISMATCH;

/// The failure text of a `list<b32>` decode whose word count does not match
/// the shape's padded layout.
pub const PACKED_WORDS_LENGTH_MISMATCH: &str = "packed tensor word count does not match shape";

/// The failure text of a packed reshape that would cross row-padding boundaries.
pub const PACKED_RESHAPE_LAYOUT_FAULT: &str = "tensor reshape requires a layout-preserving view";

/// The failure text of a packed transpose, where the inner axis would move.
pub const PACKED_TRANSPOSE_LAYOUT_FAULT: &str = "tensor transpose view is invalid";

/// The dense carrier's flat-count mismatch text (`Tensor::structa`'s).
const ERR_TENSOR_COUNT_MISMATCH: &str = "tensor element count does not match shape";

/// The words-lock failure text of a packed access.
const ERR_WORDS_LOCKED: &str = "tensor words are locked by another thread";

/// A native register carrier of one packed width band.
///
/// Implemented by the next native integer of each band (`u8`/`i8` for 1–8
/// bits, up to `u64`/`i64` for 33–63 bits). [`PackedNative::from_exact`]
/// narrows the unpacked exact value — already masked and sign-extended to the
/// width's own range, which every band carrier holds — into the carrier;
/// [`PackedNative::to_exact`] widens a stored carrier value for packing.
pub trait PackedNative: Copy + 'static {
    /// Whether the carrier is a signed integer.
    const SIGNED: bool;

    /// The exact value of a stored carrier element.
    fn to_exact(self) -> i128;

    /// The carrier of an exact value already inside the width's own range.
    fn from_exact(value: i128) -> Self;
}

macro_rules! packed_native_int {
    ($($ty:ty),* $(,)?) => {$(
        impl PackedNative for $ty {
            const SIGNED: bool = <$ty>::MIN != 0;
            #[inline]
            fn to_exact(self) -> i128 {
                i128::from(self)
            }
            #[inline]
            fn from_exact(value: i128) -> Self {
                // The cast is exact: the value is inside the width's own range.
                value as $ty
            }
        }
    )*};
}

packed_native_int!(i8, i16, i32, i64, u8, u16, u32, u64);

/// The zero-copy row view of a packed tensor: a per-kept-outer-axis affine map
/// over the base row space. Each kept axis stores `(row_stride, row_base)` —
/// the base rows one view coordinate advances and the base row of coordinate
/// zero — and axes dropped by a slice contribute their start once to
/// [`PackedView::constant_rows`].
#[derive(Clone, Debug)]
struct PackedView {
    /// One `(row_stride, row_base)` per kept outer axis, outermost first.
    axes: Vec<(usize, usize)>,
    /// The constant row offset of dropped-axis starts.
    constant_rows: usize,
    /// The view's outer extents, row-major.
    outer_dims: Vec<usize>,
}

impl PackedView {
    /// The source row of a view row index: the outer coordinates decompose
    /// row-major and map through their axes.
    fn source_row(&self, mut view_row: usize) -> usize {
        let mut row = self.constant_rows;
        for axis in (0..self.axes.len()).rev() {
            let extent = self.outer_dims[axis];
            let coordinate = view_row % extent;
            view_row /= extent;
            let (stride, base) = self.axes[axis];
            row += base + coordinate * stride;
        }
        row
    }
}

/// Bit-packed numeric tensor with runtime shape metadata.
#[derive(Clone, Debug)]
pub struct TensorPacked {
    words: Arc<Mutex<Vec<u32>>>,
    shape: Vec<usize>,
    bits: u8,
    signed: bool,
    view: Option<PackedView>,
}

/// Words per inner row: `ceil(inner_cols * bits / 32)`.
fn row_word_count(inner_cols: usize, bits: u8) -> usize {
    let inner_bits = inner_cols * usize::from(bits);
    inner_bits.div_ceil(WORD_BITS_USIZE)
}

/// The K-bit mask of a stored element's raw pattern.
fn mask_value_bits(bits: u8) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Validate the dims of a shape request: non-negative.
fn shape_dims(shape: &[i64]) -> Result<Vec<usize>, &'static str> {
    shape
        .iter()
        .map(|&dim| usize::try_from(dim).map_err(|_| ERR_NEGATIVE_DIM))
        .collect()
}

/// Resolve at most one shape hole against a known element count, under the
/// dense carrier's hole rules: one hole, a nonzero known product, and an
/// exact division. A hole on the inner axis is solved like any other.
///
/// # Errors
///
/// Returns `Err(ERR_NEGATIVE_DIM)` for a negative dimension,
/// `Err(ERR_FORMA_RESHAPE_COUNT)` for an ambiguous hole (more than one, or
/// a zero known product), and the caller's mismatch text when the count
/// does not divide the known product.
fn resolve_shape_hole_from_count(
    shape: &[Option<i64>],
    element_count: usize,
    mismatch: &'static str,
) -> Result<Vec<usize>, &'static str> {
    let holes: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, dimension)| dimension.is_none().then_some(axis))
        .collect();
    if shape.iter().flatten().any(|dimension| *dimension < 0) {
        return Err(ERR_NEGATIVE_DIM);
    }
    if holes.len() > 1 {
        return Err(ERR_FORMA_RESHAPE_COUNT);
    }
    let mut dims = Vec::with_capacity(shape.len());
    for dimension in shape.iter().flatten() {
        dims.push(usize::try_from(*dimension).map_err(|_| ERR_NEGATIVE_DIM)?);
    }
    let Some(&hole) = holes.first() else {
        return Ok(dims);
    };
    let known_product: usize = dims.iter().product();
    if known_product == 0 {
        return Err(ERR_FORMA_RESHAPE_COUNT);
    }
    if !element_count.is_multiple_of(known_product) {
        return Err(mismatch);
    }
    dims.insert(hole, element_count / known_product);
    Ok(dims)
}

impl TensorPacked {
    /// The word count of a packed tensor of `shape` at `bits`: every inner
    /// row padded to whole words, matching `packed_tensor_word_count`.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative.
    pub fn word_count(shape: &[i64], bits: u8) -> Result<usize, &'static str> {
        let dims = shape_dims(shape)?;
        Ok(word_count_of_dims(&dims, bits))
    }

    /// The words per inner row of this tensor's layout.
    #[must_use]
    fn row_words(&self) -> usize {
        row_word_count(self.shape_last(), self.bits)
    }

    /// Create a zero-filled packed tensor (zero-init and zero-extent shapes:
    /// a zero extent contributes zero words).
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative.
    pub fn zeros(bits: u8, shape: &[i64]) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        let words = vec![0u32; word_count_of_dims(&dims, bits)];
        Ok(Self {
            words: Arc::new(Mutex::new(words)),
            shape: dims,
            bits,
            signed: false,
            view: None,
        })
    }

    /// Create a packed tensor filled with one carrier value (masked to the
    /// width's own bits at the pack).
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative.
    pub fn crea<T: PackedNative>(bits: u8, shape: &[i64], fill: T) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        let (&inner, outer) = dims.split_last().ok_or(ERR_NEGATIVE_DIM)?;
        let row_words = row_word_count(inner, bits);
        let mut words = vec![0u32; outer.iter().product::<usize>() * row_words];
        let fill_value = value_to_raw(fill.to_exact(), bits);
        let inner_bits = inner * usize::from(bits);
        let used_bits = inner_bits % WORD_BITS_USIZE;
        // A zero inner extent (a zero-extent shape) has no rows to fill.
        for row_words_slice in words.chunks_mut(row_words.max(1)) {
            for column in 0..inner {
                write_raw_bits(row_words_slice, column, bits, fill_value);
            }
            if used_bits != 0 {
                let keep = mask_value_bits(used_bits as u8) as u32;
                if let Some(last) = row_words_slice.last_mut() {
                    *last &= keep;
                }
            }
        }
        Ok(Self {
            words: Arc::new(Mutex::new(words)),
            shape: dims,
            bits,
            signed: T::SIGNED,
            view: None,
        })
    }

    /// Build a packed tensor from flat carrier elements and a shape.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative or the element count does
    /// not match the shape.
    pub fn from_flat<T: PackedNative>(
        bits: u8,
        data: &[T],
        shape: &[i64],
    ) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        let element_count: usize = dims.iter().product();
        if element_count != data.len() {
            return Err(ERR_TENSOR_COUNT_MISMATCH);
        }
        let (&inner, _) = dims.split_last().ok_or(ERR_NEGATIVE_DIM)?;
        let row_words = row_word_count(inner, bits);
        let rows = rows_of_dims(&dims);
        let mut words = vec![0u32; rows * row_words];
        // EDGE: a zero inner extent is a valid zero-extent shape whose rows
        // are zero words wide: the row-indexed walk visits them without
        // `chunks(0)`, which would panic.
        for row in 0..rows {
            pack_row_into(
                &mut words[row * row_words..(row + 1) * row_words],
                data[row * inner..(row + 1) * inner]
                    .iter()
                    .map(|&value| value.to_exact()),
                bits,
            );
        }
        Ok(Self {
            words: Arc::new(Mutex::new(words)),
            shape: dims,
            bits,
            signed: T::SIGNED,
            view: None,
        })
    }

    /// Build a packed tensor from flat carrier elements while resolving at
    /// most one shape hole, under the dense carrier's hole rules.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative, the resolved count does
    /// not match, or the hole is ambiguous.
    pub fn from_flat_with_holes<T: PackedNative>(
        bits: u8,
        data: &[T],
        shape: &[Option<i64>],
    ) -> Result<Self, &'static str> {
        if shape.is_empty() {
            return Err(ERR_NEGATIVE_DIM);
        }
        let element_count = data.len();
        let dims = resolve_shape_hole_from_count(shape, element_count, ERR_TENSOR_COUNT_MISMATCH)?;
        if dims.iter().product::<usize>() != element_count {
            return Err(ERR_TENSOR_COUNT_MISMATCH);
        }
        // SAFETY of the cast: the resolved extents divide a real element count.
        #[allow(clippy::cast_possible_wrap)]
        let dims_i64: Vec<i64> = dims.iter().map(|&dim| dim as i64).collect();
        Self::from_flat(bits, data, &dims_i64)
    }

    /// Build from raw row-padded 32-bit words (the `list<b32>` route). The
    /// word count must match the shape's padded layout; unused trailing
    /// padding bits of every inner row are zeroed so the pad-zero invariant
    /// holds from construction on.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative or the word count does not
    /// match the shape.
    pub fn from_words(
        words: Vec<u32>,
        bits: u8,
        signed: bool,
        shape: &[i64],
    ) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        let expected = word_count_of_dims(&dims, bits);
        if words.len() != expected {
            return Err(PACKED_WORDS_LENGTH_MISMATCH);
        }
        let mut words = words;
        zero_row_padding(&mut words, &dims, bits);
        Ok(Self {
            words: Arc::new(Mutex::new(words)),
            shape: dims,
            bits,
            signed,
            view: None,
        })
    }

    /// The row-padded 32-bit words of this tensor's logical row order, with
    /// every row's trailing padding bits zero (the export invariant).
    ///
    /// # Errors
    ///
    /// Returns `Err` when the words are locked by another thread.
    pub fn to_words(&self) -> Result<Vec<u32>, &'static str> {
        let data = self.lock_words()?;
        let row_words = self.row_words();
        let rows = self.row_count();
        let mut words = Vec::with_capacity(rows * row_words);
        for row in 0..rows {
            let base_row = self.source_row(row);
            words.extend_from_slice(&data[base_row * row_words..(base_row + 1) * row_words]);
        }
        zero_row_padding(&mut words, &self.shape, self.bits);
        Ok(words)
    }

    /// The little- or big-endian byte stream of [`TensorPacked::to_words`]:
    /// `4 * word_count` bytes, each word encoded in the hinted byte order.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the words are locked by another thread.
    pub fn to_b8_bytes(&self, big_endian: bool) -> Result<Vec<u8>, &'static str> {
        let words = self.to_words()?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            let encoded = if big_endian {
                word.to_be_bytes()
            } else {
                word.to_le_bytes()
            };
            bytes.extend_from_slice(&encoded);
        }
        Ok(bytes)
    }

    /// Decode a byte stream (per-word endianness) into a packed tensor. The
    /// byte length must be `4 * word_count` exactly.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a dimension is negative or the byte length does not
    /// match the shape's padded word count.
    pub fn from_b8_bytes(
        bytes: &[u8],
        bits: u8,
        signed: bool,
        shape: &[i64],
        big_endian: bool,
    ) -> Result<Self, &'static str> {
        let expected = Self::word_count(shape, bits)?;
        if bytes.len() != expected * 4 {
            return Err(PACKED_BYTES_LENGTH_MISMATCH);
        }
        let mut words = Vec::with_capacity(expected);
        for chunk in bytes.as_chunks::<4>().0 {
            let word = if big_endian {
                u32::from_be_bytes(*chunk)
            } else {
                u32::from_le_bytes(*chunk)
            };
            words.push(word);
        }
        Self::from_words(words, bits, signed, shape)
    }

    /// Read the element at `indices` as its exact K-bit value in the carrier.
    /// `Ok(None)` keeps the shared accipe shape (a packed view has no gaps,
    /// so a readable index is always `Some`).
    ///
    /// # Errors
    ///
    /// Returns `Err` when an index is negative or out of bounds.
    pub fn accipe<T: PackedNative>(&self, indices: &[i64]) -> Result<Option<T>, &'static str> {
        let offset = self.flat_offset(indices)?;
        let data = self.lock_words()?;
        Ok(Some(self.unpack_at(&data, offset)))
    }

    /// The checked `accipe` form: the element, or the shared invalid-index
    /// fault text when no element is readable.
    ///
    /// # Errors
    ///
    /// Returns `Err(ERR_ACCIPE_INVALID_INDEX)` when no element is readable.
    pub fn accipe_checked<T: PackedNative>(
        &self,
        indices: &[i64],
    ) -> Result<Option<T>, &'static str> {
        match self.accipe(indices) {
            Ok(Some(value)) => Ok(Some(value)),
            _ => Err(ERR_ACCIPE_INVALID_INDEX),
        }
    }

    /// The fatal index-form read: the element, or the invalid-index panic.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_ACCIPE_INVALID_INDEX` when no element is readable.
    pub fn index_get<T: PackedNative>(&self, indices: &[i64]) -> T {
        match self.accipe(indices) {
            Ok(Some(value)) => value,
            _ => panic!("{ERR_ACCIPE_INVALID_INDEX}"),
        }
    }

    /// Write one element (masked to the width's own bits at the pack; the
    /// row's trailing padding bits stay zero).
    ///
    /// # Errors
    ///
    /// Returns `Err` when an index is negative or out of bounds, or when the
    /// tensor is an outer-axis view (read-only, like the dense carrier).
    pub fn ponde<T: PackedNative>(
        &mut self,
        indices: &[i64],
        value: T,
    ) -> Result<(), &'static str> {
        if self.view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        let offset = self.flat_offset(indices)?;
        let inner = self.shape_last();
        let row = offset / inner;
        let column = offset % inner;
        let row_words = self.row_words();
        let bits = self.bits;
        let mut data = match self.words.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let row_slice = &mut data[row * row_words..(row + 1) * row_words];
        let raw = value_to_raw(value.to_exact(), bits);
        write_raw_bits(row_slice, column, bits, raw);
        Ok(())
    }

    /// The fatal index-form store.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_PONDE_INVALID_INDEX` when the store fails.
    pub fn index_set<T: PackedNative>(&mut self, indices: &[i64], value: T) {
        assert!(
            self.ponde(indices, value).is_ok(),
            "{ERR_PONDE_INVALID_INDEX}"
        );
    }

    /// Replace every element in the tensor with one value, through the
    /// existing per-row packing so each inner row's trailing padding bits
    /// stay zero.
    ///
    /// # Errors
    ///
    /// Returns `Err(ERR_TENSOR_EDGE_READ_ONLY)` when the tensor is a view
    /// (read-only, like the dense carrier).
    pub fn reple<T: PackedNative>(&mut self, value: T) -> Result<(), &'static str> {
        if self.view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        let inner = self.shape_last();
        let row_words = self.row_words();
        let bits = self.bits;
        let exact = value.to_exact();
        let mut data = match self.words.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        for row in 0..self.row_count() {
            let row_slice = &mut data[row * row_words..(row + 1) * row_words];
            pack_row_into(row_slice, (0..inner).map(|_| exact), bits);
        }
        Ok(())
    }

    /// Broadcast outer axes while preserving the packed inner row.
    ///
    /// # Errors
    /// Returns an error for invalid shapes or a broadcast that changes the
    /// packed inner row layout.
    pub fn expanded(&self, shape: &[i64]) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        dims.iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        let (source_axes, constant_rows) = self.composed_axes();
        let strides: Vec<usize> = source_axes
            .iter()
            .map(|&(stride, _)| stride)
            .chain(std::iter::once(1))
            .collect();
        let (_, mapping) = crate::tensor::expanded_view_layout(&self.shape, &strides, &dims)?;
        if self.shape.is_empty()
            || dims.is_empty()
            || mapping.last() != Some(&Some(self.shape.len() - 1))
            || dims.last() != self.shape.last()
        {
            return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
        }
        let axes = mapping[..mapping.len() - 1]
            .iter()
            .enumerate()
            .map(|(target, source)| match source {
                Some(axis) => {
                    let (stride, base) = source_axes[*axis];
                    (
                        if self.shape[*axis] == dims[target] {
                            stride
                        } else {
                            0
                        },
                        base,
                    )
                }
                None => (0, 0),
            })
            .collect();
        Ok(Self {
            words: Arc::clone(&self.words),
            shape: dims.clone(),
            bits: self.bits,
            signed: self.signed,
            view: Some(PackedView {
                axes,
                constant_rows,
                outer_dims: dims[..dims.len() - 1].to_vec(),
            }),
        })
    }

    /// Reshape without copying the word stream: admitted only when the inner
    /// extent is unchanged, so every inner row keeps its word-aligned padding
    /// and the outer axes regroup row-major.
    ///
    /// # Errors
    ///
    /// Returns `Err(ERR_FORMA_RESHAPE_COUNT)` when the element count does not
    /// match, `Err(PACKED_RESHAPE_LAYOUT_FAULT)` when the inner extent changes
    /// (the layout would need repacking), and `Err` for a negative dimension.
    pub fn reshape(&self, shape: &[i64]) -> Result<Self, &'static str> {
        let dims = shape_dims(shape)?;
        let element_count: usize = dims.iter().product();
        if element_count != self.element_count() {
            return Err(ERR_FORMA_RESHAPE_COUNT);
        }
        let (&inner, _) = dims.split_last().ok_or(ERR_NEGATIVE_DIM)?;
        let (&base_inner, _) = self.shape.split_last().ok_or(ERR_NEGATIVE_DIM)?;
        if inner != base_inner {
            return Err(PACKED_RESHAPE_LAYOUT_FAULT);
        }
        // WHY: a view's axes track this tensor's own outer axes one-to-one;
        // regrouping them would leave the view mapping rows through axes
        // that no longer exist, so a viewed tensor only takes its own shape
        // back (an unviewed tensor regroups freely, row-major).
        if self.view.is_some() && dims != self.shape {
            return Err(PACKED_RESHAPE_LAYOUT_FAULT);
        }
        Ok(Self {
            words: Arc::clone(&self.words),
            shape: dims,
            bits: self.bits,
            signed: self.signed,
            view: self.view.clone(),
        })
    }

    /// Reshape after inferring a single extent from this tensor's element
    /// count, under the same zero-copy contract as [`TensorPacked::forma`].
    ///
    /// # Errors
    ///
    /// Returns `Err` under [`TensorPacked::forma`]'s contract, plus the
    /// ambiguous-hole failure.
    pub fn reshape_with_holes(&self, shape: &[Option<i64>]) -> Result<Self, &'static str> {
        let resolved =
            resolve_shape_hole_from_count(shape, self.element_count(), ERR_FORMA_RESHAPE_COUNT)?;
        // SAFETY of the cast: the resolved extents divide the element count.
        #[allow(clippy::cast_possible_wrap)]
        let dims: Vec<i64> = resolved.iter().map(|&dim| dim as i64).collect();
        self.reshape(&dims)
    }

    /// View a contiguous axis-0 slice: zero-copy, row-aligned.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the bounds are invalid or out of bounds.
    pub fn sectio(&self, start: i64, end: i64) -> Result<Self, &'static str> {
        self.sectio_strided(start, end, 1)
    }

    /// View an axis-0 slice with a positive step: zero-copy, row-aligned.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the bounds are invalid or out of bounds, and with
    /// the forma layout fault when a rank-1 tensor is sliced anywhere but
    /// its whole axis (axis 0 is the inner axis there, so any partial or
    /// strided slice changes the row layout).
    pub fn sectio_strided(&self, start: i64, end: i64, step: i64) -> Result<Self, &'static str> {
        if step <= 0 {
            return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
        }
        let extent = *self.shape.first().ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
        let start = usize::try_from(start).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
        let end = usize::try_from(end).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
        if end < start || end > extent {
            return Err(ERR_INDEX_OUT_OF_BOUNDS);
        }
        let step = usize::try_from(step).map_err(|_| ERR_SECTIO_INVALID_SLICE_BOUNDS)?;
        // EDGE: rank 1 has no outer axis, so only the whole inner axis with
        // unit step is a row-layout no-op; anything else would need
        // column-granular repacking.
        if self.shape.len() == 1 && (start != 0 || end != extent || step != 1) {
            return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
        }
        let range_len = end - start;
        let first_dim = range_len / step + usize::from(range_len % step != 0);
        let mut shape = self.shape.clone();
        shape[0] = first_dim;
        // Compose with any existing view: this slice's axis 0 maps through
        // the view's own axis 0.
        let (mut axes, constant_rows) = self.composed_axes();
        if let Some(&(stride, base)) = axes.first() {
            axes[0] = (
                stride.checked_mul(step).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                base.checked_add(
                    start
                        .checked_mul(stride)
                        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                )
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
            );
        }
        let outer_dims = shape[..shape.len() - 1].to_vec();
        Ok(Self {
            words: Arc::clone(&self.words),
            shape,
            bits: self.bits,
            signed: self.signed,
            view: Some(PackedView {
                axes,
                constant_rows,
                outer_dims,
            }),
        })
    }

    /// View a slice on every axis at once, dropping the axes asked to go.
    /// Outer-axis slices are zero-copy row views: a kept outer axis maps
    /// through its row stride, and a dropped one (leading or not) fixes its
    /// start as a constant row offset and leaves the result's rank, like
    /// the dense carrier. The inner axis must be kept whole with unit step,
    /// and kept non-leading outer axes on rank > 2 stay refused (a partial
    /// slice of one would reorder rows).
    ///
    /// # Errors
    ///
    /// Returns `Err` when the lists disagree with the rank, a bound is
    /// invalid, the inner axis is dropped, sliced partially or strided, or
    /// a kept non-leading outer axis would need repacking.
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
        let mut resolved: Vec<(usize, usize, usize)> = Vec::with_capacity(rank);
        for axis in 0..rank {
            if steps[axis] <= 0 {
                return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
            }
            let end_eff = ends[axis]
                .checked_add(i64::from(inclusives[axis]))
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            let start = usize::try_from(starts[axis]).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
            let end = usize::try_from(end_eff).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
            let step = usize::try_from(steps[axis]).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW)?;
            if end < start || end > self.shape[axis] {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            let inner = axis + 1 == rank;
            // EDGE: the inner axis must be kept whole with unit step —
            // dropping it, slicing it partially or striding it all change
            // the row layout.
            if inner && (!keeps[axis] || end - start != self.shape[axis] || step != 1) {
                return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
            }
            if !inner && keeps[axis] && axis != 0 {
                return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
            }
            // EDGE: a dropped axis fixes its start, so its start must name
            // a real element (the dense carrier's rule).
            if !keeps[axis] && start >= self.shape[axis] {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            resolved.push((start, end, step));
        }
        // Build the composed view directly: each kept outer axis maps
        // through the current row map with its slice's start and step, and
        // each dropped outer axis adds its fixed start to the constant rows.
        let (source_axes, mut constant_rows) = self.composed_axes();
        let mut axes: Vec<(usize, usize)> = Vec::new();
        let mut shape = Vec::with_capacity(rank);
        for axis in 0..rank {
            let (start, end, step) = resolved[axis];
            let (stride, base) = if axis + 1 == rank {
                // The inner axis is kept whole: it contributes no row axis.
                (0, 0)
            } else {
                source_axes[axis]
            };
            let start_rows = base
                .checked_add(
                    start
                        .checked_mul(stride)
                        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                )
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            if !keeps[axis] {
                constant_rows = constant_rows
                    .checked_add(start_rows)
                    .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
                continue;
            }
            let range_len = end - start;
            let extent = range_len / step + usize::from(range_len % step != 0);
            shape.push(extent);
            if axis + 1 != rank {
                axes.push((
                    stride.checked_mul(step).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                    start_rows,
                ));
            }
        }
        let outer_dims = shape[..shape.len() - 1].to_vec();
        Ok(Self {
            words: Arc::clone(&self.words),
            shape,
            bits: self.bits,
            signed: self.signed,
            view: Some(PackedView {
                axes,
                constant_rows,
                outer_dims,
            }),
        })
    }

    /// Index-form multi-axis slice (`t[a:b, c, …]`): the view, or a FATAL
    /// fault.
    ///
    /// The slice form has no error channel; every target traps instead. A
    /// layout refusal uses the packed slice fault text; the slice-bounds
    /// fault keeps its own text and every other failure is a bad bound.
    ///
    /// # Panics
    ///
    /// Panics with `ERR_SECTIO_INVALID_SLICE_BOUNDS` when a step is not
    /// positive or the lists disagree with the rank, with
    /// `tensor slice view crosses packed row padding` when the slice would need repacking,
    /// and with `ERR_INDEX_OUT_OF_BOUNDS` for every other invalid bound.
    #[must_use]
    pub fn index_slice_nd(
        &self,
        starts: &[i64],
        ends: &[i64],
        steps: &[i64],
        keeps: &[bool],
        inclusives: &[bool],
    ) -> TensorPacked {
        match self.sectio_nd_strided(starts, ends, steps, keeps, inclusives) {
            Ok(view) => view,
            Err(error) => {
                let message = match error {
                    ERR_SECTIO_INVALID_SLICE_BOUNDS => error,
                    ERR_FORMA_LAYOUT_NOT_VIEWABLE => "tensor slice view crosses packed row padding",
                    _ => ERR_INDEX_OUT_OF_BOUNDS,
                };
                crate::trap::fail(message);
            }
        }
    }

    /// Transpose of a rank-2 packed tensor: the inner axis would move, so
    /// the layout cannot be viewed without repacking.
    ///
    /// # Errors
    ///
    /// Always returns `Err(PACKED_TRANSPOSE_LAYOUT_FAULT)`.
    pub fn transpose_rank2(&self) -> Result<Self, &'static str> {
        Err(PACKED_TRANSPOSE_LAYOUT_FAULT)
    }

    /// The flat carrier elements in row-major order.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the words are locked by another thread.
    pub fn planata<T: PackedNative>(&self) -> Result<Vec<T>, &'static str> {
        let data = self.lock_words()?;
        let inner = self.shape_last();
        let row_words = self.row_words();
        let mut values = Vec::with_capacity(self.element_count());
        for row in 0..self.row_count() {
            let base_row = self.source_row(row);
            let words = &data[base_row * row_words..(base_row + 1) * row_words];
            for column in 0..inner {
                values.push(T::from_exact(unpack_at_words(
                    words,
                    column,
                    self.bits,
                    T::SIGNED,
                )));
            }
        }
        Ok(values)
    }

    /// A dense read over a freshly decoded native-carrier copy: the packed
    /// kernel-source form of `Tensor::try_read_dense`. Returns `None` when
    /// the words are locked by another thread.
    #[must_use]
    pub fn dense_read<T: PackedNative>(&self) -> Option<OwnedDenseRead<T>> {
        let values = self.planata::<T>().ok()?;
        Some(OwnedDenseRead {
            data: values,
            shape: self.shape.clone(),
        })
    }

    /// The flat carrier elements in row-major order, or `None` when the
    /// words are locked by another thread: the packed form of the dense
    /// carrier's snapshot read.
    #[must_use]
    pub fn snapshot_flat<T: PackedNative>(&self) -> Option<Vec<T>> {
        self.planata::<T>().ok()
    }

    /// Exact integer sum over the unpacked elements: an `i128` fold through
    /// [`crate::exact::add`], honouring the width's own sign at the unpack,
    /// so partials are checked only against the 64-bit ether and a sum
    /// beyond it traps `integer overflow` at exactly the same partial as the
    /// emitted loop. Read failures are [`TensorPacked::planata`]'s.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the words are locked by another thread.
    ///
    /// # Panics
    ///
    /// Panics through [`crate::exact::add`] when a partial leaves the ether
    /// `[-2^63, 2^64 - 1]`.
    pub fn dense_sum_exact(&self) -> Result<i128, &'static str> {
        let data = self.lock_words()?;
        let inner = self.shape_last();
        let row_words = self.row_words();
        let bits = self.bits;
        let signed = self.signed;
        let mut total: i128 = 0;
        for row in 0..self.row_count() {
            let base_row = self.source_row(row);
            let words = &data[base_row * row_words..(base_row + 1) * row_words];
            for column in 0..inner {
                total = crate::exact::add(total, unpack_at_words(words, column, bits, signed));
            }
        }
        Ok(total)
    }

    /// Exact integer sum: delegates to [`TensorPacked::dense_sum_exact`].
    ///
    /// # Errors
    ///
    /// Returns `Err` when the words are locked by another thread.
    ///
    /// # Panics
    ///
    /// Panics through [`crate::exact::add`] when a partial leaves the ether
    /// `[-2^63, 2^64 - 1]`.
    pub fn summa_exacta(&self) -> Result<i128, &'static str> {
        self.dense_sum_exact()
    }

    /// The element count as `i64` (`longitudo`).
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        // SAFETY: element count fits in i64 for practical use.
        #[allow(clippy::cast_possible_wrap)]
        let count = self.element_count() as i64;
        count
    }

    /// The rank.
    #[must_use]
    pub fn rank(&self) -> i64 {
        // SAFETY: shape length fits in i64 for practical tensor shapes.
        #[allow(clippy::cast_possible_wrap)]
        let rank = self.shape.len() as i64;
        rank
    }

    /// The shape as `i64` extents (`magnitudines`).
    #[must_use]
    pub fn magnitudines(&self) -> Vec<i64> {
        self.shape
            .iter()
            .map(|&d| {
                #[allow(clippy::cast_possible_wrap)]
                let d = d as i64;
                d
            })
            .collect()
    }

    /// The element count (every extent multiplied).
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// The Faber width's own bit count.
    #[must_use]
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Whether the element width is signed.
    #[must_use]
    pub fn signed(&self) -> bool {
        self.signed
    }

    /// Whether two packed tensors share one word stream (the runtime
    /// aliasing guard of a read region, like the dense carrier).
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.words, &other.words)
    }

    // ── internals ──────────────────────────────────────────────────────────

    /// The per-outer-axis row map of this tensor: its view's axes and
    /// constant rows when it is already a view, else the identity
    /// row-major strides of its own shape. WHY: the returned axes always
    /// line up with this tensor's outer axes, so a slice composes by
    /// adjusting the entries of the axes it touches.
    fn composed_axes(&self) -> (Vec<(usize, usize)>, usize) {
        match &self.view {
            Some(view) => (view.axes.clone(), view.constant_rows),
            None => (row_major_row_axes(&self.shape), 0),
        }
    }

    fn shape_last(&self) -> usize {
        *self.shape.last().unwrap_or(&0)
    }

    fn row_count(&self) -> usize {
        rows_of_dims(&self.shape)
    }

    fn lock_words(&self) -> Result<MutexGuard<'_, Vec<u32>>, &'static str> {
        self.words
            .lock()
            .map_err(|PoisonError { .. }| ERR_WORDS_LOCKED)
    }

    fn source_row(&self, row: usize) -> usize {
        match &self.view {
            Some(view) => view.source_row(row),
            None => row,
        }
    }

    /// The flat element offset of `indices`.
    fn flat_offset(&self, indices: &[i64]) -> Result<usize, &'static str> {
        if indices.len() != self.shape.len() {
            return Err(ERR_ACCIPE_INVALID_INDEX);
        }
        let mut offset = 0usize;
        for (axis, &index) in indices.iter().enumerate() {
            let coordinate = usize::try_from(index).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
            if coordinate >= self.shape[axis] {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            offset = offset * self.shape[axis] + coordinate;
        }
        Ok(offset)
    }

    fn unpack_at<T: PackedNative>(&self, data: &[u32], offset: usize) -> T {
        let inner = self.shape_last();
        let row = offset / inner;
        let column = offset % inner;
        let base_row = self.source_row(row);
        let row_words = self.row_words();
        let exact = unpack_at_words(
            &data[base_row * row_words..(base_row + 1) * row_words],
            column,
            self.bits,
            T::SIGNED,
        );
        T::from_exact(exact)
    }
}

/// A dense read over an owned native-carrier copy: the kernel-source surface
/// of [`crate::tensor::DenseRead`] for packed tensors (`shape`, `at`,
/// `at_checked`).
pub struct OwnedDenseRead<T> {
    data: Vec<T>,
    shape: Vec<usize>,
}

impl<T: PackedNative> OwnedDenseRead<T> {
    /// The admitted row-major shape.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Read the element at a proven row-major linear offset.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when `linear` is outside the decoded copy.
    #[must_use]
    #[inline]
    pub fn at(&self, linear: usize) -> T {
        debug_assert!(
            linear < self.data.len(),
            "dense region read outside the admitted shape"
        );
        self.data[linear]
    }

    /// Read the element at `indices` over `dims`, trapping with the fatal
    /// index fault when an unproven axis index is invalid.
    ///
    /// # Panics
    ///
    /// Panics with [`ERR_ACCIPE_INVALID_INDEX`] when a flagged axis index is
    /// negative or not below its dimension, or when the resulting linear
    /// offset is outside the decoded copy.
    #[must_use]
    #[inline]
    pub fn at_checked(&self, indices: &[i64], dims: &[i64], unproven: &[bool]) -> T {
        let offset = flat_offset_checked(indices, dims, unproven);
        let offset = usize::try_from(offset)
            .ok()
            .filter(|offset| *offset < self.data.len());
        match offset {
            Some(offset) => self.at(offset),
            _ => panic!("{ERR_ACCIPE_INVALID_INDEX}"),
        }
    }
}

/// Rows of a shape: every non-inner extent multiplied.
fn rows_of_dims(dims: &[usize]) -> usize {
    dims[..dims.len().saturating_sub(1)].iter().product()
}

/// The identity row map of a shape: one `(row_stride, row_base)` per outer
/// axis, outermost first, where axis i advances the product of the inner
/// outer-axis extents (row-major over whole rows). EDGE: a rank-1 shape has
/// no outer axes, so the map is empty.
fn row_major_row_axes(shape: &[usize]) -> Vec<(usize, usize)> {
    let mut axes = Vec::with_capacity(shape.len().saturating_sub(1));
    let mut stride = 1usize;
    for &extent in shape[..shape.len().saturating_sub(1)].iter().rev() {
        axes.push((stride, 0));
        stride *= extent;
    }
    axes.reverse();
    axes
}

/// The padded word count of validated dims.
fn word_count_of_dims(dims: &[usize], bits: u8) -> usize {
    let (&inner, outer) = dims.split_last().unwrap_or((&0, &[]));
    let row_words = row_word_count(inner, bits);
    let rows = outer.iter().product::<usize>();
    rows * row_words
}

/// Zero the unused trailing padding bits at the end of every inner row.
fn zero_row_padding(words: &mut [u32], dims: &[usize], bits: u8) {
    let (&inner, _) = dims.split_last().unwrap_or((&0, &[]));
    let row_words = row_word_count(inner, bits);
    if row_words == 0 {
        return;
    }
    let inner_bits = inner * usize::from(bits);
    let used_bits = inner_bits % WORD_BITS_USIZE;
    if used_bits == 0 {
        return;
    }
    let keep_mask = (mask_value_bits(used_bits as u8) & u128::from(u32::MAX)) as u32;
    for row in words.chunks_exact_mut(row_words) {
        if let Some(last) = row.last_mut() {
            *last &= keep_mask;
        }
    }
}

/// The raw K-bit pattern of an exact element value (two's complement low
/// bits, so a negative signed value packs its pattern).
fn value_to_raw(value: i128, bits: u8) -> u64 {
    let raw = (value as u128) & mask_value_bits(bits);
    raw as u64
}

/// Write one element's raw K-bit pattern into a row's word stream at
/// `column`, LSB-first across as many word boundaries as the width needs.
/// The element's previous bits are cleared in every spanned word first, so
/// an overwrite replaces the pattern instead of OR-ing onto it (including
/// the upper words of a width above one word).
fn write_raw_bits(row_words: &mut [u32], column: usize, bits: u8, raw: u64) {
    let width = u128::from(bits);
    let start_bit = u128::from(column as u64) * width;
    // EDGE: the element's span stays inside the row: `column < inner` puts
    // `start_bit + width` at or below `inner * bits`, which the row's word
    // count covers, so every spanned word index is in bounds.
    let mut word_index = (start_bit / u128::from(WORD_BITS)) as usize;
    let mut bit_offset = (start_bit % u128::from(WORD_BITS)) as u32;
    let mut remaining = u128::from(raw) & mask_value_bits(bits);
    let mut left = width;
    while left > 0 {
        let take = left.min(u128::from(WORD_BITS) - u128::from(bit_offset));
        // Clear the element's old bits in this word, then OR the new ones.
        let used = (mask_value_bits(take as u8) << bit_offset) & u128::from(u32::MAX);
        let word = &mut row_words[word_index];
        *word &= !(used as u32);
        *word |= ((remaining << bit_offset) & u128::from(u32::MAX)) as u32;
        remaining >>= take;
        left -= take;
        bit_offset = 0;
        word_index += 1;
    }
}

/// Pack one inner row's elements into its word stream, LSB-first, zeroing
/// the whole row first so the trailing padding bits stay zero.
fn pack_row_into(row_words: &mut [u32], values: impl Iterator<Item = i128>, bits: u8) {
    for word in row_words.iter_mut() {
        *word = 0;
    }
    for (column, value) in values.enumerate() {
        write_raw_bits(row_words, column, bits, value_to_raw(value, bits));
    }
}

/// Unpack one element's exact value from a row's word stream: masked, then
/// sign-extended for a signed width. Assembles every word the width spans.
fn unpack_at_words(words: &[u32], column: usize, bits: u8, signed: bool) -> i128 {
    let width = u64::from(bits);
    let start_bit = column as u64 * width;
    let first_word = (start_bit / u64::from(WORD_BITS)) as usize;
    let bit_offset = (start_bit % u64::from(WORD_BITS)) as u32;
    let mut raw = 0u128;
    let mut taken = 0u64;
    let mut word = first_word;
    while taken < width {
        let word_bits = if taken == 0 {
            u64::from(WORD_BITS) - u64::from(bit_offset)
        } else {
            u64::from(WORD_BITS)
        };
        let source = u128::from(words.get(word).copied().unwrap_or(0))
            >> if taken == 0 { bit_offset } else { 0 };
        let keep = word_bits.min(width - taken);
        raw |= (source & mask_value_bits(keep as u8)) << taken;
        taken += keep;
        word += 1;
    }
    if signed && raw & (1u128 << (u64::from(bits) - 1)) != 0 {
        // Sign-extend: subtract the width's modulus once.
        (raw as i128) - (1i128 << bits)
    } else {
        raw as i128
    }
}
