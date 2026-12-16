//! Host tensors for CLIF executables: dense storage, a generational handle
//! registry with root-frame collection, and the tensor ABI entries the object
//! route links.
//!
//! A program names a tensor by a nonzero `i64` handle. The registry behind the
//! handle is the archive-side port of the device bridge's registry: a handle
//! packs a slot index with that slot's generation, so a handle that outlives its
//! tensor fails its lookup loudly instead of naming the tensor that later
//! reuses the slot. A handle stays registered while a generated root frame
//! names it (opened through [`__faber_clif_v1_frame_enter`], closed at
//! [`__faber_clif_v1_frame_leave`]), while it is pinned into an aggregate the
//! collector does not scan, or until a collection frees it.
//!
//! Storage comes in two variants. Dense storage is row-major: one raw 64-bit
//! cell per logical element, interpreted by the tensor's kind (floats keep IEEE
//! bits, booleans exactly 0/1). Packed storage (`tensor<uK|iK>`) keeps LSB-first
//! 32-bit words with each inner row padded to a whole word, served only by the
//! dedicated `packed_tensor` ABI entries: dense operations reject a packed
//! handle and the packed entries reject a dense one, while shape, extent and
//! length metadata serve both. Failure text is the shared tensor contract
//! (`radix-runtime-contract::tensor`), so a run prints what the interpreter
//! prints. Float sums use the exact dyadic accumulator (`float_sum`,
//! path-included from `radix-mir` so the two routes cannot drift), and the
//! matrix product adds every output cell's contracted terms in the
//! interpreter's ascending `k` order, which the checksum oracle observes.

// These paths cast raw cell carriers between signed and unsigned bit forms,
// binary64 cells down to their stored binary32 width, and host sizes to
// indexes. The carrier conversions are the ABI's own reinterpretations, and
// checked shape/index paths reject overflow.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "semantic numeric conversions between raw tensor cell carriers and host indexes"
)]

use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_BROADCAST_SHAPE, ERR_CREA_INVALID_SHAPE,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_FORMA_LAYOUT_NOT_VIEWABLE, ERR_FORMA_RESHAPE_COUNT,
    ERR_INDEX_OUT_OF_BOUNDS, ERR_MATMUL_ARGUMENT_RANK, ERR_MATMUL_BATCH_DIMENSION,
    ERR_MATMUL_INNER_DIMENSION, ERR_MATMUL_RECEIVER_RANK, ERR_NEGATIVE_DIM,
    ERR_PONDE_INVALID_INDEX, ERR_SECTIO_INVALID_SLICE_BOUNDS, ERR_SECTIO_WINDOW_BOUNDS,
    ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, ERR_TENSOR_EDGE_READ_ONLY, tensor_flat_offset,
    tensor_shape_element_count, tensor_window_offset_and_capacity,
};
use radix_runtime_contract::trap::TrapKind;
use radix_runtime_contract::trap::text::{
    self as trap_text, NUMERUS_OVERFLOW, TENSOR_SHAPE_SCALAR_NEGATIVE, size_lift_negative,
};

use crate::arena_region::{
    RegionAllocator, RegionVec, append_copy, clone_copy, collect, from_fn, repeated,
};
use allocator_api2::boxed::Box as RegionBox;
use std::cell::{Ref, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use crate::{Arena, List, exit_trap, list_new_from, list_ref, text_new};

/// Cell tag the generator emits for a tensor handle (see `abi::TAG_TENSOR`).
pub(crate) const TAG_TENSOR: i32 = 19;
/// Cell tag of an integer carrier (see `abi::TAG_INT`).
const TAG_INT: i32 = 0;
const TAG_U64: i32 = crate::TAG_U64;
/// Cell tag of a list carrier (a register vector crosses as one list of lane cells).
const TAG_LIST: i32 = crate::TAG_LIST;
/// Cell tag of a binary64 carrier (see `abi::TAG_FLOAT`).
const TAG_FLOAT: i32 = 1;
/// Cell tag of a boolean carrier (see `abi::TAG_BOOL`).
const TAG_BOOL: i32 = 2;
/// Cell tag of the `f32` float carrier (see `abi::TAG_FLOAT32`).
const TAG_FLOAT32: i32 = 18;

/// The flat-list count mismatch text of the packed import: the Rust carrier's
/// `TensorPacked::from_flat` failure (`Tensor::structa`'s text).
const ERR_TENSOR_COUNT_MISMATCH: &str = "tensor element count does not match shape";

/// The cell tag of a `list<b8>` element (see `words.rs`).
const TAG_B8: i32 = crate::TAG_BITS;
/// The cell tag of a `list<b32>` element (see `words.rs`).
const TAG_B32: i32 = crate::TAG_BITS + 2;

/// Dense element kinds, mirroring the ABI kind codes (`abi::device::DENSE_KIND_*`
/// plus boxed text, optional, and complex carriers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseKind {
    /// IEEE binary32, read as a widened binary64.
    F32,
    /// IEEE binary64.
    F64,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned byte.
    U8,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// Boolean byte, exactly 0 or 1.
    Bool,
    /// Boxed owned text pointer (`TENSOR_KIND_TEXT = 9`).
    Text,
    /// Boxed optional pointer (`TENSOR_KIND_OPT = 13`), `0` for `none`.
    Opt,
    /// Boxed binary32 complex pointer (`TENSOR_KIND_CF32 = 16`).
    Cf32,
    /// Boxed binary64 complex pointer (`TENSOR_KIND_CF64 = 17`).
    Cf64,
}

impl DenseKind {
    /// The kind for an ABI kind code.
    fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::F32),
            1 => Some(Self::F64),
            2 => Some(Self::I32),
            3 => Some(Self::I64),
            4 => Some(Self::U8),
            5 => Some(Self::U32),
            6 => Some(Self::U64),
            7 => Some(Self::Bool),
            9 => Some(Self::Text),
            13 => Some(Self::Opt),
            16 => Some(Self::Cf32),
            17 => Some(Self::Cf64),
            _ => None,
        }
    }

    /// Whether the kind is floating, which selects the arithmetic domain.
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Whether the kind is boxed complex (`cf32` / `cf64`).
    pub(crate) fn is_complex(self) -> bool {
        matches!(self, Self::Cf32 | Self::Cf64)
    }
}

/// Decode a parameterized/narrow float bridge kind code into the packed `i32` format
/// descriptor expected by `crate::param_float`: `(signed << 16) | (exp_bits << 8) | mant_bits`.
fn float_format_from_code(code: i64) -> Option<i32> {
    if code == 8 {
        // TENSOR_KIND_BF16
        return Some((1 << 16) | (8 << 8) | 7);
    }
    if code == 15 {
        // TENSOR_KIND_F16
        return Some((1 << 16) | (5 << 8) | 10);
    }
    if code >= 256 {
        let payload = code - 256;
        if payload < (1 << 11) {
            let s = ((payload >> 10) & 1) as i32;
            let e = ((payload >> 6) & 0xf) as i32;
            let m = (payload & 0x3f) as i32;
            return Some((s << 16) | (e << 8) | m);
        }
    }
    None
}

/// The dense kind and packed float format for a float ABI code: a packed-format
/// code names binary64 storage, otherwise the dense code must be `f32` or `f64`.
fn float_target_kind_and_format(code: i64) -> (DenseKind, i32) {
    if let Some(packed_fmt) = float_format_from_code(code) {
        return (DenseKind::F64, packed_fmt);
    }
    let target_kind = DenseKind::from_code(code)
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic));
    let packed_fmt = match target_kind {
        DenseKind::F32 => (1 << 16) | (8 << 8) | 23,
        DenseKind::F64 => (1 << 16) | (11 << 8) | 52,
        _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
    };
    (target_kind, packed_fmt)
}

/// Checked row-padded layout for a packed tensor allocation.
#[derive(Clone, Copy)]
struct PackedLayout {
    len: usize,
    inner: usize,
    row_words: usize,
    words: usize,
}

impl PackedLayout {
    fn new(shape: &[i64], width: u8, signed: bool) -> Option<Self> {
        if !(1..=64).contains(&width) || (signed && width == 1) {
            return None;
        }
        let (&inner, outer) = shape.split_last()?;
        let len = tensor_shape_element_count(shape)?;
        // The public length and linear-index ABI uses i64, even on wider hosts.
        i64::try_from(len).ok()?;
        let inner = usize::try_from(inner).ok()?;
        // Use wide intermediates, as in the reference word-count calculation.
        let row_words = (inner as u128)
            .checked_mul(u128::from(width))?
            .checked_add(31)?
            / 32;
        let words = outer.iter().try_fold(row_words, |acc, &dim| {
            acc.checked_mul(u128::try_from(dim).ok()?)
        })?;
        let row_words = usize::try_from(row_words).ok()?;
        let words = usize::try_from(words).ok()?;
        let layout = std::alloc::Layout::array::<u32>(words).ok()?;
        if words != 0 {
            let size = crate::arena_region::block_size(layout).ok()?;
            // A new region block needs both alignment slack and the chunk header.
            let capacity = crate::arena::CHUNK_DATA.max(size.checked_add(size)?);
            crate::arena::chunk_layout(capacity)?;
        }
        Some(Self {
            len,
            inner,
            row_words,
            words,
        })
    }
}

/// Row-padded packed cells: the shared backing of the packed ABI's coordinate
/// and linear access.
#[derive(Clone)]
pub(crate) struct PackedStorage {
    layout: PackedLayout,
    width: u8,
    pub(crate) signed: bool,
    words: Rc<RefCell<RegionVec<u32>>>,
}

impl PackedStorage {
    fn new(alloc: RegionAllocator, shape: &[i64], width: u8, signed: bool) -> Option<Self> {
        let layout = PackedLayout::new(shape, width, signed)?;
        let words = repeated(alloc, 0, layout.words);
        Some(Self {
            layout,
            width,
            signed,
            words: Rc::new(RefCell::new(words)),
        })
    }

    /// Row-padded cells over an exact word image: the packed import routes'
    /// backing. The image length must equal the layout's word count; the unused
    /// trailing padding bits of every inner row are zeroed so the pad-zero
    /// invariant holds from construction on.
    fn from_image(
        alloc: RegionAllocator,
        layout: PackedLayout,
        width: u8,
        signed: bool,
        image: &[u32],
    ) -> Self {
        debug_assert_eq!(image.len(), layout.words);
        let mut words = repeated(alloc, 0, layout.words);
        words.copy_from_slice(image);
        zero_row_padding(&mut words, &layout, width);
        Self {
            layout,
            width,
            signed,
            words: Rc::new(RefCell::new(words)),
        }
    }

    /// Returns the word and bit offset for a checked row-major logical index.
    fn position(&self, index: usize) -> Option<(usize, u32)> {
        if index >= self.layout.len {
            return None;
        }
        let row = index / self.layout.inner;
        let bit = (index % self.layout.inner) as u128 * u128::from(self.width);
        let word = row * self.layout.row_words + usize::try_from(bit / 32).ok()?;
        Some((word, (bit % 32) as u32))
    }

    fn get(&self, index: usize) -> Option<i64> {
        let (mut word, mut bit) = self.position(index)?;
        let mut remaining = u32::from(self.width);
        let mut shift = 0;
        let mut value = 0u64;
        let words = self.words.borrow();
        while remaining != 0 {
            let take = remaining.min(32 - bit);
            let mask = (1u64 << take) - 1;
            value |= ((u64::from(words[word]) >> bit) & mask) << shift;
            remaining -= take;
            shift += take;
            word += 1;
            bit = 0;
        }
        if self.signed && self.width < 64 {
            Some(((value << (64 - self.width)) as i64) >> (64 - self.width))
        } else {
            Some(value as i64)
        }
    }

    /// Validate before touching storage, so rejected stores cannot alter neighbors.
    fn set(&mut self, index: usize, tag: i32, bits: i64) -> Result<(), &'static str> {
        let (mut word, mut bit) = self.position(index).ok_or(ERR_INDEX_OUT_OF_BOUNDS)?;
        let value = if self.signed {
            if tag != TAG_INT {
                return Err(trap_text::TENSOR_STORE_ELEMENT_KIND);
            }
            if self.width < 64 {
                let limit = 1i64 << (self.width - 1);
                if bits < -limit || bits >= limit {
                    return Err(NUMERUS_OVERFLOW);
                }
            }
            bits as u64
        } else {
            if tag != TAG_INT && tag != TAG_U64 && !crate::values::is_bits_tag(tag) {
                return Err(trap_text::TENSOR_STORE_ELEMENT_KIND);
            }
            if tag == TAG_INT && bits < 0 {
                return Err(NUMERUS_OVERFLOW);
            }
            let value = bits as u64;
            if self.width < 64 && value >= (1u64 << self.width) {
                return Err(NUMERUS_OVERFLOW);
            }
            value
        };
        let mut remaining = u32::from(self.width);
        let mut shift = 0;
        let mut words = self.words.borrow_mut();
        while remaining != 0 {
            let take = remaining.min(32 - bit);
            let mask = ((1u64 << take) - 1) as u32;
            words[word] =
                (words[word] & !(mask << bit)) | (((value >> shift) as u32 & mask) << bit);
            remaining -= take;
            shift += take;
            word += 1;
            bit = 0;
        }
        Ok(())
    }
}

/// Zero the unused trailing padding bits at the end of every inner row, as the
/// packed word and byte imports must when an image arrives from the program.
/// `width` is the element width the layout counted bits with.
fn zero_row_padding(words: &mut [u32], layout: &PackedLayout, width: u8) {
    if words.is_empty() || layout.row_words == 0 {
        return;
    }
    let inner_bits = layout.inner * usize::from(width);
    let used_bits = inner_bits % 32;
    if used_bits == 0 {
        return;
    }
    let keep_mask = (1u32 << used_bits) - 1;
    for row in words.chunks_exact_mut(layout.row_words) {
        if let Some(last) = row.last_mut() {
            *last &= keep_mask;
        }
    }
}

/// One packed host tensor: a shape over row-padded packed cells, reached only
/// through the packed ABI entries.
#[derive(Clone)]
struct PackedView {
    axes: Vec<(usize, usize)>,
    constant_rows: usize,
    outer_dims: Vec<usize>,
}

impl PackedView {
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

pub(crate) struct PackedTensor {
    shape: RegionVec<i64>,
    pub(crate) storage: PackedStorage,
    view: Option<PackedView>,
}

impl PackedTensor {
    fn logical_len(&self) -> usize {
        tensor_shape_element_count(&self.shape).unwrap_or(0)
    }

    fn map_offset(&self, index: usize) -> Option<usize> {
        if index >= self.logical_len() {
            return None;
        }
        let inner = self.storage.layout.inner;
        if inner == 0 {
            return None;
        }
        let row = index / inner;
        let source_row = self.view.as_ref().map_or(row, |view| view.source_row(row));
        source_row.checked_mul(inner)?.checked_add(index % inner)
    }

    pub(crate) fn get(&self, index: usize) -> Option<i64> {
        self.storage.get(self.map_offset(index)?)
    }

    fn set(&mut self, index: usize, tag: i32, bits: i64) -> Result<(), &'static str> {
        if self.view.is_some() {
            return Err(ERR_TENSOR_EDGE_READ_ONLY);
        }
        self.storage.set(index, tag, bits)
    }

    fn view_with_shape(&self, alloc: RegionAllocator, shape: &[i64], view: PackedView) -> Self {
        Self {
            shape: collect(alloc, shape.iter().copied()),
            storage: self.storage.clone(),
            view: Some(view),
        }
    }

    fn reshape(&self, alloc: RegionAllocator, shape: &[i64]) -> Result<Self, &'static str> {
        let layout = PackedLayout::new(shape, self.storage.width, self.storage.signed)
            .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        if layout.len != self.logical_len() {
            return Err(ERR_FORMA_RESHAPE_COUNT);
        }
        if layout.inner != self.storage.layout.inner {
            return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
        }
        if self.view.is_some() && shape != self.shape.as_slice() {
            return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
        }
        Ok(Self {
            shape: collect(alloc, shape.iter().copied()),
            storage: self.storage.clone(),
            view: self.view.clone(),
        })
    }

    fn composed_axes(&self) -> (Vec<(usize, usize)>, usize) {
        if let Some(view) = &self.view {
            return (view.axes.clone(), view.constant_rows);
        }
        let mut axes = vec![(0, 0); self.shape.len().saturating_sub(1)];
        let mut stride = 1usize;
        for axis in (0..axes.len()).rev() {
            axes[axis] = (stride, 0);
            stride = stride.saturating_mul(self.shape[axis] as usize);
        }
        (axes, 0)
    }

    fn slice_axis0(
        &self,
        alloc: RegionAllocator,
        start: i64,
        end: i64,
        step: i64,
    ) -> Result<Self, &'static str> {
        if step <= 0 {
            return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
        }
        let extent = usize::try_from(*self.shape.first().ok_or(ERR_INDEX_OUT_OF_BOUNDS)?)
            .map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
        let start = usize::try_from(start).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
        let end = usize::try_from(end).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
        let step = usize::try_from(step).map_err(|_| ERR_SECTIO_INVALID_SLICE_BOUNDS)?;
        if end < start || end > extent {
            return Err(ERR_INDEX_OUT_OF_BOUNDS);
        }
        if self.shape.len() == 1 && (start != 0 || end != extent || step != 1) {
            return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
        }
        let range = end - start;
        let mut shape = self.shape.to_vec();
        shape[0] = (range / step + usize::from(range % step != 0)) as i64;
        let (mut axes, constant_rows) = self.composed_axes();
        if let Some((stride, base)) = axes.first_mut() {
            *base = base
                .checked_add(
                    start
                        .checked_mul(*stride)
                        .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                )
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            *stride = stride.checked_mul(step).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
        }
        let outer_dims = shape[..shape.len() - 1]
            .iter()
            .map(|&d| d as usize)
            .collect();
        Ok(self.view_with_shape(
            alloc,
            &shape,
            PackedView {
                axes,
                constant_rows,
                outer_dims,
            },
        ))
    }

    fn slice_nd(
        &self,
        alloc: RegionAllocator,
        starts: &[i64],
        ends: &[i64],
        steps: &[i64],
        keeps: &[bool],
        inclusives: &[bool],
    ) -> Result<Self, &'static str> {
        let rank = self.shape.len();
        if [
            starts.len(),
            ends.len(),
            steps.len(),
            keeps.len(),
            inclusives.len(),
        ]
        .iter()
        .any(|&n| n != rank)
        {
            return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
        }
        let mut ranges = Vec::with_capacity(rank);
        for axis in 0..rank {
            if steps[axis] <= 0 {
                return Err(ERR_SECTIO_INVALID_SLICE_BOUNDS);
            }
            let end = ends[axis]
                .checked_add(i64::from(inclusives[axis]))
                .ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?;
            let start = usize::try_from(starts[axis]).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
            let end = usize::try_from(end).map_err(|_| ERR_INDEX_OUT_OF_BOUNDS)?;
            let step = usize::try_from(steps[axis]).map_err(|_| ERR_ELEMENT_COUNT_OVERFLOW)?;
            let extent = self.shape[axis] as usize;
            if end < start || end > extent {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            if axis + 1 == rank {
                if !keeps[axis] || end - start != extent || step != 1 {
                    return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
                }
            } else if keeps[axis] && axis != 0 {
                return Err(ERR_FORMA_LAYOUT_NOT_VIEWABLE);
            }
            if !keeps[axis] && start >= extent {
                return Err(ERR_INDEX_OUT_OF_BOUNDS);
            }
            ranges.push((start, end, step));
        }
        let (source_axes, mut constant_rows) = self.composed_axes();
        let mut axes = Vec::new();
        let mut shape = Vec::with_capacity(rank);
        for axis in 0..rank {
            let (start, end, step) = ranges[axis];
            if axis + 1 == rank {
                shape.push(self.shape[axis]);
                continue;
            }
            let (stride, base) = source_axes[axis];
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
            let range = end - start;
            shape.push((range / step + usize::from(range % step != 0)) as i64);
            axes.push((
                stride.checked_mul(step).ok_or(ERR_ELEMENT_COUNT_OVERFLOW)?,
                start_rows,
            ));
        }
        let outer_dims = shape[..shape.len() - 1]
            .iter()
            .map(|&d| d as usize)
            .collect();
        Ok(self.view_with_shape(
            alloc,
            &shape,
            PackedView {
                axes,
                constant_rows,
                outer_dims,
            },
        ))
    }

    fn logical_words(&self) -> Vec<u32> {
        let inner = self.storage.layout.inner;
        let row_words = self.storage.layout.row_words;
        if row_words == 0 {
            return Vec::new();
        }
        let rows = self.shape[..self.shape.len().saturating_sub(1)]
            .iter()
            .map(|&d| d as usize)
            .product::<usize>();
        let mut result = Vec::with_capacity(rows.saturating_mul(row_words));
        let words = self.storage.words.borrow();
        for row in 0..rows {
            let base_row = if inner == 0 {
                row
            } else {
                self.view.as_ref().map_or(row, |view| view.source_row(row))
            };
            result.extend_from_slice(&words[base_row * row_words..(base_row + 1) * row_words]);
        }
        result
    }

    /// A zero-initialized packed tensor under a checked shape, or `None` when
    /// no packed buffer can represent the shape.
    fn new(alloc: RegionAllocator, shape: RegionVec<i64>, width: u8, signed: bool) -> Option<Self> {
        let storage = PackedStorage::new(alloc, &shape, width, signed)?;
        Some(Self {
            shape,
            storage,
            view: None,
        })
    }
}

/// One registered tensor: dense (or vector-lane) cells, or packed words under a
/// width and signedness. The registry, roots, pinning and collection treat a
/// slot uniformly; only the data paths pick a variant.
pub(crate) enum TensorSlot {
    /// Dense row-major cells, or vector lanes.
    Dense(Tensor),
    /// Row-padded packed words.
    Packed(PackedTensor),
}

impl TensorSlot {
    /// The shape, whatever the storage variant: the metadata exports read it.
    pub(crate) fn shape(&self) -> &[i64] {
        match self {
            Self::Dense(tensor) => &tensor.shape,
            Self::Packed(packed) => &packed.shape,
        }
    }
}

/// Dense storage in native representations. Sparse high bits preserve raw
/// words copied across unlike kinds.
pub(crate) enum Cells {
    F32(RegionVec<f32>, HashMap<usize, u64>),
    F64(RegionVec<f64>, HashMap<usize, u64>),
    I32(RegionVec<i32>, HashMap<usize, u64>),
    I64(RegionVec<i64>, HashMap<usize, u64>),
    U8(RegionVec<u8>, HashMap<usize, u64>),
    U32(RegionVec<u32>, HashMap<usize, u64>),
    U64(RegionVec<u64>),
    Bool(RegionVec<u8>, HashMap<usize, u64>),
    Raw(DenseKind, RegionVec<u64>),
}
impl Cells {
    fn new(kind: DenseKind, alloc: RegionAllocator, capacity: usize) -> Self {
        macro_rules! vec {
            ($t:ty) => {
                RegionVec::<$t>::with_capacity_in(capacity, alloc)
            };
        }
        match kind {
            DenseKind::F32 => Self::F32(vec![f32], HashMap::new()),
            DenseKind::F64 => Self::F64(vec![f64], HashMap::new()),
            DenseKind::I32 => Self::I32(vec![i32], HashMap::new()),
            DenseKind::I64 => Self::I64(vec![i64], HashMap::new()),
            DenseKind::U8 => Self::U8(vec![u8], HashMap::new()),
            DenseKind::U32 => Self::U32(vec![u32], HashMap::new()),
            DenseKind::U64 => Self::U64(vec![u64]),
            DenseKind::Bool => Self::Bool(vec![u8], HashMap::new()),
            DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
                Self::Raw(kind, vec![u64])
            }
        }
    }
    fn kind(&self) -> DenseKind {
        match self {
            Self::F32(..) => DenseKind::F32,
            Self::F64(..) => DenseKind::F64,
            Self::I32(..) => DenseKind::I32,
            Self::I64(..) => DenseKind::I64,
            Self::U8(..) => DenseKind::U8,
            Self::U32(..) => DenseKind::U32,
            Self::U64(..) => DenseKind::U64,
            Self::Bool(..) => DenseKind::Bool,
            Self::Raw(kind, _) => *kind,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::F32(v, _) => v.len(),
            Self::F64(v, _) => v.len(),
            Self::I32(v, _) => v.len(),
            Self::I64(v, _) => v.len(),
            Self::U8(v, _) => v.len(),
            Self::U32(v, _) => v.len(),
            Self::U64(v) | Self::Raw(_, v) => v.len(),
            Self::Bool(v, _) => v.len(),
        }
    }
    fn raw(&self, i: usize) -> u64 {
        match self {
            Self::F32(v, s) => u64::from(v[i].to_bits()) | s.get(&i).copied().unwrap_or(0),
            Self::F64(v, s) => v[i].to_bits() | s.get(&i).copied().unwrap_or(0),
            Self::I32(v, s) => u64::from(v[i] as u32) | s.get(&i).copied().unwrap_or(0),
            Self::I64(v, s) => v[i] as u64 | s.get(&i).copied().unwrap_or(0),
            Self::U8(v, s) => u64::from(v[i]) | s.get(&i).copied().unwrap_or(0),
            Self::U32(v, s) => u64::from(v[i]) | s.get(&i).copied().unwrap_or(0),
            Self::U64(v) | Self::Raw(_, v) => v[i],
            Self::Bool(v, s) => u64::from(v[i]) | s.get(&i).copied().unwrap_or(0),
        }
    }
    fn set_raw(&mut self, i: usize, raw: u64) {
        macro_rules! extra {
            ($s:expr,$bits:expr) => {
                if $bits == 0 {
                    $s.remove(&i);
                } else {
                    $s.insert(i, $bits);
                }
            };
        }
        match self {
            Self::F32(v, s) => {
                v[i] = f32::from_bits(raw as u32);
                extra!(s, raw & !u64::from(u32::MAX));
            }
            Self::F64(v, s) => {
                v[i] = f64::from_bits(raw);
                extra!(s, 0);
            }
            Self::I32(v, s) => {
                v[i] = raw as u32 as i32;
                extra!(s, raw & !u64::from(u32::MAX));
            }
            Self::I64(v, s) => {
                v[i] = raw as i64;
                extra!(s, 0);
            }
            Self::U8(v, s) => {
                v[i] = raw as u8;
                extra!(s, raw & !0xff);
            }
            Self::U32(v, s) => {
                v[i] = raw as u32;
                extra!(s, raw & !u64::from(u32::MAX));
            }
            Self::U64(v) | Self::Raw(_, v) => v[i] = raw,
            Self::Bool(v, s) => {
                v[i] = raw as u8;
                extra!(s, raw & !0xff);
            }
        }
    }
    /// Write one raw cell at a caller-proven physical index without a slice bounds check.
    ///
    /// # Safety
    ///
    /// `i < self.len()` must hold.
    unsafe fn set_raw_unchecked(&mut self, i: usize, raw: u64) {
        macro_rules! extra {
            ($s:expr,$bits:expr) => {
                if $bits == 0 {
                    if !$s.is_empty() {
                        $s.remove(&i);
                    }
                } else {
                    $s.insert(i, $bits);
                }
            };
        }
        // SAFETY: caller guarantees `i < self.len()`.
        unsafe {
            match self {
                Self::F32(v, s) => {
                    *v.get_unchecked_mut(i) = f32::from_bits(raw as u32);
                    extra!(s, raw & !u64::from(u32::MAX));
                }
                Self::F64(v, s) => {
                    *v.get_unchecked_mut(i) = f64::from_bits(raw);
                    extra!(s, 0);
                }
                Self::I32(v, s) => {
                    *v.get_unchecked_mut(i) = raw as u32 as i32;
                    extra!(s, raw & !u64::from(u32::MAX));
                }
                Self::I64(v, s) => {
                    *v.get_unchecked_mut(i) = raw as i64;
                    extra!(s, 0);
                }
                Self::U8(v, s) => {
                    *v.get_unchecked_mut(i) = raw as u8;
                    extra!(s, raw & !0xff);
                }
                Self::U32(v, s) => {
                    *v.get_unchecked_mut(i) = raw as u32;
                    extra!(s, raw & !u64::from(u32::MAX));
                }
                Self::U64(v) | Self::Raw(_, v) => *v.get_unchecked_mut(i) = raw,
                Self::Bool(v, s) => {
                    *v.get_unchecked_mut(i) = raw as u8;
                    extra!(s, raw & !0xff);
                }
            }
        }
    }
    fn push(&mut self, raw: u64) {
        match self {
            Self::F32(v, _) => v.push(f32::from_bits(raw as u32)),
            Self::F64(v, _) => v.push(f64::from_bits(raw)),
            Self::I32(v, _) => v.push(raw as u32 as i32),
            Self::I64(v, _) => v.push(raw as i64),
            Self::U8(v, _) => v.push(raw as u8),
            Self::U32(v, _) => v.push(raw as u32),
            Self::U64(v) | Self::Raw(_, v) => v.push(raw),
            Self::Bool(v, _) => v.push(raw as u8),
        }
        self.set_raw(self.len() - 1, raw);
    }
    fn allocator(&self) -> &RegionAllocator {
        match self {
            Self::F32(v, _) => v.allocator(),
            Self::F64(v, _) => v.allocator(),
            Self::I32(v, _) => v.allocator(),
            Self::I64(v, _) => v.allocator(),
            Self::U8(v, _) => v.allocator(),
            Self::U32(v, _) => v.allocator(),
            Self::U64(v) | Self::Raw(_, v) => v.allocator(),
            Self::Bool(v, _) => v.allocator(),
        }
    }
    fn raw_vec(&self) -> Vec<u64> {
        (0..self.len()).map(|i| self.raw(i)).collect()
    }
    /// The cells borrowed at the width their kind stores, so a kernel reads the
    /// registry's storage instead of copying it into a widened buffer.
    fn view(&self) -> CellsView<'_> {
        match self {
            Self::F32(values, _) => CellsView::F32(&values[..]),
            Self::F64(values, _) => CellsView::F64(&values[..]),
            Self::I32(values, _) => CellsView::I32(&values[..]),
            Self::I64(values, _) => CellsView::I64(&values[..]),
            Self::U8(values, _) => CellsView::U8(&values[..]),
            Self::U32(values, _) => CellsView::U32(&values[..]),
            Self::U64(values) => CellsView::U64(&values[..]),
            Self::Bool(..) | Self::Raw(..) => CellsView::Bool,
        }
    }
    fn checked_sum_raw(&self) -> Option<u128> {
        let mut total = 0_u128;
        macro_rules! add_narrow {
            ($values:expr, $sidecar:expr, $value:ident => $raw:expr) => {
                for (index, &$value) in $values.iter().enumerate() {
                    let raw: u64 = $raw | $sidecar.get(&index).copied().unwrap_or(0);
                    total = total.checked_add(u128::from(raw))?;
                }
            };
        }
        match self {
            Self::F32(values, sidecar) => {
                add_narrow!(values, sidecar, value => u64::from(value.to_bits()));
            }
            Self::F64(values, sidecar) => {
                add_narrow!(values, sidecar, value => value.to_bits());
            }
            Self::I32(values, sidecar) => {
                add_narrow!(values, sidecar, value => u64::from(value as u32));
            }
            Self::I64(values, sidecar) => {
                add_narrow!(values, sidecar, value => value as u64);
            }
            Self::U8(values, sidecar) => {
                add_narrow!(values, sidecar, value => u64::from(value));
            }
            Self::U32(values, sidecar) => {
                add_narrow!(values, sidecar, value => u64::from(value));
            }
            Self::U64(values) | Self::Raw(_, values) => {
                for &value in values {
                    total = total.checked_add(u128::from(value))?;
                }
            }
            Self::Bool(values, sidecar) => {
                add_narrow!(values, sidecar, value => u64::from(value));
            }
        }
        Some(total)
    }
    fn from_raw(
        kind: DenseKind,
        alloc: RegionAllocator,
        raw: impl IntoIterator<Item = u64>,
    ) -> Self {
        let mut out = Self::new(kind, alloc, 0);
        for x in raw {
            out.push(x)
        }
        out
    }
    fn copy_sidecar(destination: &mut HashMap<usize, u64>, source: &HashMap<usize, u64>) {
        destination.clear();
        destination.extend(source.iter().map(|(&index, &bits)| (index, bits)));
    }
    fn fill_sidecar(sidecar: &mut HashMap<usize, u64>, len: usize, extra: u64) {
        sidecar.clear();
        if extra != 0 {
            sidecar.extend((0..len).map(|index| (index, extra)));
        }
    }
    fn filled(kind: DenseKind, alloc: RegionAllocator, len: usize, raw: u64) -> Self {
        let mut cells = Self::new(kind, alloc, len);
        match &mut cells {
            Self::F32(values, sidecar) => {
                values.resize(len, f32::from_bits(raw as u32));
                Self::fill_sidecar(sidecar, len, raw & !u64::from(u32::MAX));
            }
            Self::F64(values, sidecar) => {
                values.resize(len, f64::from_bits(raw));
                Self::fill_sidecar(sidecar, len, 0);
            }
            Self::I32(values, sidecar) => {
                values.resize(len, raw as u32 as i32);
                Self::fill_sidecar(sidecar, len, raw & !u64::from(u32::MAX));
            }
            Self::I64(values, sidecar) => {
                values.resize(len, raw as i64);
                Self::fill_sidecar(sidecar, len, 0);
            }
            Self::U8(values, sidecar) => {
                values.resize(len, raw as u8);
                Self::fill_sidecar(sidecar, len, raw & !0xff);
            }
            Self::U32(values, sidecar) => {
                values.resize(len, raw as u32);
                Self::fill_sidecar(sidecar, len, raw & !u64::from(u32::MAX));
            }
            Self::U64(values) | Self::Raw(_, values) => values.resize(len, raw),
            Self::Bool(values, sidecar) => {
                values.resize(len, raw as u8);
                Self::fill_sidecar(sidecar, len, raw & !0xff);
            }
        }
        cells
    }
    fn copy_from(&mut self, source: &Self) {
        debug_assert_eq!(self.len(), source.len());
        match (self, source) {
            (Self::F32(dst, ds), Self::F32(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::F64(dst, ds), Self::F64(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::I32(dst, ds), Self::I32(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::I64(dst, ds), Self::I64(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::U8(dst, ds), Self::U8(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::U32(dst, ds), Self::U32(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::U64(dst), Self::U64(src)) => dst.copy_from_slice(src),
            (Self::Raw(_, dst), Self::Raw(_, src)) => dst.copy_from_slice(src),
            (Self::Bool(dst, ds), Self::Bool(src, ss)) => {
                dst.copy_from_slice(src);
                Self::copy_sidecar(ds, ss);
            }
            (Self::F32(dst, ds), Self::F64(src, _)) => {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s as f32;
                }
                ds.clear();
            }
            (Self::F64(dst, ds), Self::F32(src, _)) => {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(s);
                }
                ds.clear();
            }
            (destination, source) => {
                for index in 0..source.len() {
                    destination.set_raw(index, source.raw(index));
                }
            }
        }
    }
    fn repeat_sidecar(sidecar: &HashMap<usize, u64>, repeats: usize) -> HashMap<usize, u64> {
        let mut repeated = HashMap::with_capacity(sidecar.len().saturating_mul(repeats));
        for (&index, &bits) in sidecar {
            for repeat in 0..repeats {
                repeated.insert(index * repeats + repeat, bits);
            }
        }
        repeated
    }
    fn repeat_each(&self, repeats: usize, alloc: RegionAllocator) -> Self {
        macro_rules! repeat_values {
            ($values:expr) => {{
                let mut output =
                    RegionVec::with_capacity_in($values.len().saturating_mul(repeats), alloc);
                for &value in $values.iter() {
                    output.resize(output.len() + repeats, value);
                }
                output
            }};
        }
        match self {
            Self::F32(values, sidecar) => Self::F32(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::F64(values, sidecar) => Self::F64(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::I32(values, sidecar) => Self::I32(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::I64(values, sidecar) => Self::I64(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::U8(values, sidecar) => Self::U8(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::U32(values, sidecar) => Self::U32(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
            Self::U64(values) => Self::U64(repeat_values!(values)),
            Self::Raw(kind, values) => Self::Raw(*kind, repeat_values!(values)),
            Self::Bool(values, sidecar) => Self::Bool(
                repeat_values!(values),
                Self::repeat_sidecar(sidecar, repeats),
            ),
        }
    }
    fn clone_in(&self, alloc: RegionAllocator) -> Self {
        macro_rules! clone_cells {
            ($values:expr) => {{
                let mut copy = RegionVec::with_capacity_in($values.len(), alloc);
                append_copy(&mut copy, $values);
                copy
            }};
        }
        match self {
            Self::F32(values, sidecar) => Self::F32(clone_cells!(values), sidecar.clone()),
            Self::F64(values, sidecar) => Self::F64(clone_cells!(values), sidecar.clone()),
            Self::I32(values, sidecar) => Self::I32(clone_cells!(values), sidecar.clone()),
            Self::I64(values, sidecar) => Self::I64(clone_cells!(values), sidecar.clone()),
            Self::U8(values, sidecar) => Self::U8(clone_cells!(values), sidecar.clone()),
            Self::U32(values, sidecar) => Self::U32(clone_cells!(values), sidecar.clone()),
            Self::U64(values) => Self::U64(clone_cells!(values)),
            Self::Raw(kind, values) => Self::Raw(*kind, clone_cells!(values)),
            Self::Bool(values, sidecar) => Self::Bool(clone_cells!(values), sidecar.clone()),
        }
    }
    fn fill(&mut self, raw: u64) {
        match self {
            Self::F32(values, sidecar) => {
                values.fill(f32::from_bits(raw as u32));
                Self::fill_sidecar(sidecar, values.len(), raw & !u64::from(u32::MAX));
            }
            Self::F64(values, sidecar) => {
                values.fill(f64::from_bits(raw));
                Self::fill_sidecar(sidecar, values.len(), 0);
            }
            Self::I32(values, sidecar) => {
                values.fill(raw as u32 as i32);
                Self::fill_sidecar(sidecar, values.len(), raw & !u64::from(u32::MAX));
            }
            Self::I64(values, sidecar) => {
                values.fill(raw as i64);
                Self::fill_sidecar(sidecar, values.len(), 0);
            }
            Self::U8(values, sidecar) => {
                values.fill(raw as u8);
                Self::fill_sidecar(sidecar, values.len(), raw & !0xff);
            }
            Self::U32(values, sidecar) => {
                values.fill(raw as u32);
                Self::fill_sidecar(sidecar, values.len(), raw & !u64::from(u32::MAX));
            }
            Self::U64(values) | Self::Raw(_, values) => values.fill(raw),
            Self::Bool(values, sidecar) => {
                values.fill(raw as u8);
                Self::fill_sidecar(sidecar, values.len(), raw & !0xff);
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    fn row_numbers(&self) -> Vec<f64> {
        match self {
            Self::F32(values, _) => values.iter().map(|&value| f64::from(value)).collect(),
            Self::F64(values, _) => values.to_vec(),
            Self::I32(values, _) => values.iter().map(|&value| f64::from(value)).collect(),
            Self::I64(values, _) => values.iter().map(|&value| value as f64).collect(),
            Self::U8(values, _) => values.iter().map(|&value| f64::from(value)).collect(),
            Self::U32(values, _) => values.iter().map(|&value| f64::from(value)).collect(),
            Self::U64(values) => values.iter().map(|&value| value as f64).collect(),
            Self::Bool(..) | Self::Raw(..) => {
                exit_trap("tensor row element type mismatch", TrapKind::ProgramLogic)
            }
        }
    }
}

/// Failure text when transposing a tensor layout that cannot be viewed (packed storage).
const ERR_TENSOR_TRANSPOSE_INVALID: &str = "tensor transpose view is invalid";

/// Built-in edge resolution policy for a shifted tensor view (`0` clamp, `1` reflect, `2` wrap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuiltinEdgePolicy {
    Clamp,
    Reflect,
    Wrap,
}

/// One lazy shift layer recorded on a tensor view, resolved optionally (`None`) or under a
/// built-in policy (`Some`).
#[derive(Clone, Debug)]
pub(crate) struct EdgeShift {
    pub(crate) shift: Vec<i128>,
    pub(crate) policy: Option<BuiltinEdgePolicy>,
}

/// One dense host tensor backed by shared typed cells and an affine strided layout.
pub(crate) struct Tensor {
    pub(crate) shape: RegionVec<i64>,
    pub(crate) strides: RegionVec<isize>,
    pub(crate) offset: isize,
    pub(crate) cells: Rc<RefCell<Cells>>,
    /// Vector-lane storage (a tensor of vector elements); `None` for dense
    /// scalars. Lane tensors are kernel-adjacent: only creation, shape, the
    /// coordinate read/write of one lane vector and flatten are served.
    pub(crate) lanes: Option<Rc<RefCell<RegionVec<RegionVec<(i32, i64)>>>>>,
    /// Optional stack of lazy coordinate shifts pushed by `tensor_shift` / resolved by
    /// `tensor_limes_builtin`. `None` for ordinary views (zero allocation).
    pub(crate) edges: Option<Vec<EdgeShift>>,
}

impl Tensor {
    /// Standard row-major strides for `shape`, last axis fastest.
    fn contiguous_strides(alloc: RegionAllocator, shape: &[i64]) -> RegionVec<isize> {
        let mut strides = repeated(alloc, 0_isize, shape.len());
        let mut stride = 1_isize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = stride;
            let extent = isize::try_from(shape[axis]).unwrap_or(0);
            stride = stride.saturating_mul(extent);
        }
        strides
    }

    /// Wrap freshly allocated contiguous storage with standard row-major strides.
    pub(crate) fn contiguous(
        alloc: RegionAllocator,
        shape: RegionVec<i64>,
        cells: Cells,
        lanes: Option<RegionVec<RegionVec<(i32, i64)>>>,
    ) -> Self {
        let strides = Self::contiguous_strides(alloc, &shape);
        Self {
            shape,
            strides,
            offset: 0,
            cells: Rc::new(RefCell::new(cells)),
            lanes: lanes.map(|storage| Rc::new(RefCell::new(storage))),
            edges: None,
        }
    }

    /// Swap the last two axes as a zero-copy shared-storage view.
    fn transposed_view(&self, alloc: RegionAllocator) -> Self {
        let mut shape = collect(alloc, self.shape.iter().copied());
        let mut strides = collect(alloc, self.strides.iter().copied());
        if shape.len() >= 2 {
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
            strides.swap(rank - 2, rank - 1);
        }
        Self {
            shape,
            strides,
            offset: self.offset,
            cells: Rc::clone(&self.cells),
            lanes: self.lanes.as_ref().map(Rc::clone),
            edges: self.edges.clone(),
        }
    }

    /// Whether any lazy shift layer on this view remains unresolved.
    pub(crate) fn has_unresolved_edge_shift(&self) -> bool {
        self.edges
            .as_ref()
            .is_some_and(|edges| edges.iter().any(|edge| edge.policy.is_none()))
    }

    /// Resolve a logical coordinate tuple through any lazy edge-shift layers.
    /// Returns `Some(mapped)` if in-bounds or mapped by a policy, `None` for an absent
    /// unresolved shift hole.
    fn resolve_edge_coords(&self, coords: &[i64]) -> Option<Vec<i64>> {
        let Some(edges) = self.edges.as_ref() else {
            return Some(coords.to_vec());
        };
        let mut current: Vec<i128> = coords.iter().map(|&c| i128::from(c)).collect();
        for edge in edges.iter().rev() {
            if edge.shift.len() != self.shape.len() {
                return None;
            }
            for axis in 0..self.shape.len() {
                let extent = i128::from(self.shape[axis]);
                if extent <= 0 {
                    return None;
                }
                let displaced = current[axis].checked_add(edge.shift[axis])?;
                current[axis] = if displaced >= 0 && displaced < extent {
                    displaced
                } else {
                    match edge.policy? {
                        BuiltinEdgePolicy::Clamp => displaced.clamp(0, extent - 1),
                        BuiltinEdgePolicy::Wrap => displaced.rem_euclid(extent),
                        BuiltinEdgePolicy::Reflect => {
                            if extent == 1 {
                                0
                            } else {
                                let period = (extent - 1).checked_mul(2)?;
                                let folded = displaced.rem_euclid(period);
                                if folded < extent {
                                    folded
                                } else {
                                    period - folded
                                }
                            }
                        }
                    }
                };
            }
        }
        current.into_iter().map(|c| i64::try_from(c).ok()).collect()
    }

    pub(crate) fn kind(&self) -> DenseKind {
        self.cells.borrow().kind()
    }

    pub(crate) fn allocator(&self) -> RegionAllocator {
        *self.cells.borrow().allocator()
    }

    fn backing_len(&self) -> usize {
        match &self.lanes {
            Some(lanes) => lanes.borrow().len(),
            None => self.cells.borrow().len(),
        }
    }

    /// Whether logical row-major indices map identically to `0..self.backing_len()`.
    fn is_contiguous(&self) -> bool {
        if self.offset != 0 || self.edges.is_some() {
            return false;
        }
        let logical = self.logical_len();
        if logical != self.backing_len() {
            return false;
        }
        if logical <= 1 {
            return true;
        }
        let mut expected = 1_isize;
        for axis in (0..self.shape.len()).rev() {
            let dim = self.shape[axis];
            if dim > 1 && self.strides[axis] != expected {
                return false;
            }
            let Ok(extent) = isize::try_from(dim) else {
                return false;
            };
            let Some(next) = expected.checked_mul(extent) else {
                return false;
            };
            expected = next;
        }
        true
    }

    /// Map checked coordinates to a physical offset in the backing allocation.
    fn physical_offset_for_coords(&self, coords: &[i64]) -> Option<usize> {
        if coords.len() != self.shape.len() || self.shape.len() != self.strides.len() {
            return None;
        }
        for (&coord, &dim) in coords.iter().zip(&self.shape) {
            if coord < 0 || coord >= dim {
                return None;
            }
        }
        if self.edges.is_some() {
            let mapped = self.resolve_edge_coords(coords)?;
            return self.raw_physical_offset_for_coords(&mapped);
        }
        self.raw_physical_offset_for_coords(coords)
    }

    fn raw_physical_offset_for_coords(&self, coords: &[i64]) -> Option<usize> {
        let mut physical = self.offset;
        for ((&coord, &dim), &stride) in coords.iter().zip(&self.shape).zip(&self.strides) {
            if coord < 0 || coord >= dim {
                return None;
            }
            let coord = isize::try_from(coord).ok()?;
            physical = physical.checked_add(coord.checked_mul(stride)?)?;
        }
        let offset = usize::try_from(physical).ok()?;
        (offset < self.backing_len()).then_some(offset)
    }

    /// Map a row-major logical ordinal to a physical offset against a known `backing_len`,
    /// without borrowing `self.cells` or `self.lanes` (safe while a mutable borrow is live).
    fn physical_offset_in_backing(
        &self,
        logical_index: usize,
        backing_len: usize,
    ) -> Option<usize> {
        let count = tensor_shape_element_count(&self.shape)?;
        let logical_len = if backing_len == 0 { 0 } else { count };
        if logical_index >= logical_len {
            return None;
        }
        if self.edges.is_some() {
            let mut remaining = logical_index;
            let mut coords = vec![0_i64; self.shape.len()];
            for axis in (0..self.shape.len()).rev() {
                let dim = usize::try_from(self.shape[axis]).ok()?;
                if dim == 0 {
                    return None;
                }
                coords[axis] = (remaining % dim) as i64;
                remaining /= dim;
            }
            let mapped = self.resolve_edge_coords(&coords)?;
            let mut physical = self.offset;
            for (&coord, &stride) in mapped.iter().zip(&self.strides) {
                let coord = isize::try_from(coord).ok()?;
                physical = physical.checked_add(coord.checked_mul(stride)?)?;
            }
            let offset = usize::try_from(physical).ok()?;
            return (offset < backing_len).then_some(offset);
        }
        let mut remaining = logical_index;
        let mut physical = self.offset;
        for axis in (0..self.shape.len()).rev() {
            let dim = usize::try_from(self.shape[axis]).ok()?;
            if dim == 0 {
                return None;
            }
            let coord = isize::try_from(remaining % dim).ok()?;
            remaining /= dim;
            physical = physical.checked_add(coord.checked_mul(self.strides[axis])?)?;
        }
        let offset = usize::try_from(physical).ok()?;
        (offset < backing_len).then_some(offset)
    }

    /// Map a row-major logical ordinal to a physical offset in the backing allocation.
    fn physical_offset(&self, logical_index: usize) -> Option<usize> {
        if self.is_contiguous() {
            return (logical_index < self.logical_len()).then_some(logical_index);
        }
        self.physical_offset_in_backing(logical_index, self.backing_len())
    }

    /// Materialize dense cells into fresh contiguous storage in logical row-major order.
    fn materialize_cells(&self, alloc: RegionAllocator) -> Cells {
        let cells = self.cells.borrow();
        if self.is_contiguous() {
            return cells.clone_in(alloc);
        }
        let len = self.logical_len();
        let mut out = Cells::new(cells.kind(), alloc, len);
        for logical in 0..len {
            let physical = self
                .physical_offset(logical)
                .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
            out.push(cells.raw(physical));
        }
        out
    }

    /// Read all dense raw words in logical row-major order.
    pub(crate) fn logical_raw_vec(&self) -> Vec<u64> {
        let cells = self.cells.borrow();
        if self.is_contiguous() {
            return cells.raw_vec();
        }
        let len = self.logical_len();
        (0..len)
            .map(|logical| {
                let physical = self
                    .physical_offset(logical)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                cells.raw(physical)
            })
            .collect()
    }

    /// Read all dense numeric elements as `f64` in logical row-major order.
    fn logical_row_numbers(&self) -> Vec<f64> {
        if self.is_contiguous() {
            return self.cells.borrow().row_numbers();
        }
        let raw = self.logical_raw_vec();
        row_numbers_from_raw(self.kind(), &raw)
    }

    /// A tensor of `kind` filled with one cell, under a checked shape.
    fn filled(
        alloc: RegionAllocator,
        kind: DenseKind,
        fill: (i32, i64),
        shape: RegionVec<i64>,
    ) -> Result<Self, String> {
        let count = tensor_shape_element_count(&shape)
            .ok_or_else(|| ERR_ELEMENT_COUNT_OVERFLOW.to_owned())?;
        let cell = Self::store_cell(kind, fill)?;
        Ok(Self::contiguous(
            alloc,
            shape,
            Cells::filled(kind, alloc, count, cell),
            None,
        ))
    }

    /// The empty tensor: rank zero, one cell, the interpreter's only vacua form.
    fn empty(alloc: RegionAllocator) -> Self {
        let mut cells = Cells::new(DenseKind::F64, alloc, 1);
        cells.push(0);
        Self::contiguous(alloc, RegionVec::new_in(alloc), cells, None)
    }

    /// Validate and narrow one carrier cell to a kind's raw bits.
    ///
    /// Floats round from the binary64 carrier exactly once at the store; integers
    /// range-check; booleans must be 0 or 1. The store is the one place the
    /// numeric model applies a width (bare floats keep IEEE values unclamped).
    fn store_cell(kind: DenseKind, (tag, bits): (i32, i64)) -> Result<u64, String> {
        let float = u64::from_ne_bytes(bits.to_ne_bytes());
        match kind {
            DenseKind::F64 if tag == TAG_FLOAT || tag == TAG_FLOAT32 => Ok(float),
            DenseKind::F32 if tag == TAG_FLOAT || tag == TAG_FLOAT32 => {
                let value = f64::from_bits(float);
                Ok(u64::from((value as f32).to_bits()))
            }
            DenseKind::I32 if tag == TAG_INT => i32::try_from(bits)
                .map(|narrow| u64::from(narrow as u32))
                .map_err(|_| NUMERUS_OVERFLOW.to_owned()),
            DenseKind::I64 if tag == TAG_INT || crate::values::is_bits_tag(tag) => Ok(bits as u64),
            DenseKind::U64
                if tag == TAG_U64 || tag == TAG_INT || crate::values::is_bits_tag(tag) =>
            {
                Ok(bits as u64)
            }
            DenseKind::U8 if tag == TAG_INT || crate::values::is_bits_tag(tag) => {
                u8::try_from(bits)
                    .map(u64::from)
                    .map_err(|_| NUMERUS_OVERFLOW.to_owned())
            }
            DenseKind::U32 if tag == TAG_INT || crate::values::is_bits_tag(tag) => {
                u32::try_from(bits)
                    .map(u64::from)
                    .map_err(|_| NUMERUS_OVERFLOW.to_owned())
            }
            DenseKind::Bool if tag == TAG_BOOL => match bits {
                0 | 1 => Ok(bits as u64),
                _ => Err(trap_text::TENSOR_STORE_ELEMENT_RANGE.to_owned()),
            },
            DenseKind::Text if tag == crate::TAG_TEXT => Ok(bits as u64),
            DenseKind::Opt if tag == crate::TAG_OPT => Ok(bits as u64),
            DenseKind::Cf32 | DenseKind::Cf64 if tag == crate::TAG_COMPLEX => Ok(bits as u64),
            _ => Err(trap_text::TENSOR_STORE_ELEMENT_KIND.to_owned()),
        }
    }

    /// Narrow one statically-typed carrier cell to a kind's raw bits without a runtime
    /// value-tag check, preserving float narrowing and narrow integer/bool domain checks.
    fn store_cell_untagged(kind: DenseKind, bits: i64) -> Result<u64, String> {
        let raw = u64::from_ne_bytes(bits.to_ne_bytes());
        match kind {
            DenseKind::F64
            | DenseKind::I64
            | DenseKind::U64
            | DenseKind::Text
            | DenseKind::Opt
            | DenseKind::Cf32
            | DenseKind::Cf64 => Ok(raw),
            DenseKind::F32 => {
                let value = f64::from_bits(raw);
                Ok(u64::from((value as f32).to_bits()))
            }
            DenseKind::I32 => i32::try_from(bits)
                .map(|narrow| u64::from(narrow as u32))
                .map_err(|_| NUMERUS_OVERFLOW.to_owned()),
            DenseKind::U8 => u8::try_from(bits)
                .map(u64::from)
                .map_err(|_| NUMERUS_OVERFLOW.to_owned()),
            DenseKind::U32 => u32::try_from(bits)
                .map(u64::from)
                .map_err(|_| NUMERUS_OVERFLOW.to_owned()),
            DenseKind::Bool => match bits {
                0 | 1 => Ok(raw),
                _ => Err(trap_text::TENSOR_STORE_ELEMENT_RANGE.to_owned()),
            },
        }
    }

    /// One cell's carrier at a physical offset: floats widen to the binary64 carrier,
    /// integers carry widened `i64` bits (a `u64` keeps its bit pattern), booleans carry 0/1.
    fn load_physical(&self, physical: usize) -> i64 {
        let cells = self.cells.borrow();
        match &*cells {
            Cells::F32(values, _) => f64::from(values[physical]).to_bits() as i64,
            Cells::F64(values, _) => values[physical].to_bits() as i64,
            Cells::I32(values, _) => i64::from(values[physical]),
            Cells::I64(values, _) => values[physical],
            Cells::U8(..) | Cells::U32(..) | Cells::Bool(..) => cells.raw(physical) as i64,
            Cells::U64(values) | Cells::Raw(_, values) => values[physical] as i64,
        }
    }

    /// Unchecked physical cell read for a MIR-proven index into contiguous storage.
    ///
    /// # Safety
    ///
    /// `physical < self.cells.borrow().len()` must hold.
    unsafe fn load_physical_unchecked(&self, physical: usize) -> i64 {
        let cells = self.cells.borrow();
        // SAFETY: caller guarantees `physical < cells.len()`.
        unsafe {
            match &*cells {
                Cells::F32(values, _) => {
                    f64::from(*values.get_unchecked(physical)).to_bits() as i64
                }
                Cells::F64(values, _) => values.get_unchecked(physical).to_bits() as i64,
                Cells::I32(values, _) => i64::from(*values.get_unchecked(physical)),
                Cells::I64(values, _) => *values.get_unchecked(physical),
                Cells::U8(values, sparse) => {
                    let base = u64::from(*values.get_unchecked(physical));
                    let extra = if sparse.is_empty() {
                        0
                    } else {
                        sparse.get(&physical).copied().unwrap_or(0)
                    };
                    (base | extra) as i64
                }
                Cells::U32(values, sparse) => {
                    let base = u64::from(*values.get_unchecked(physical));
                    let extra = if sparse.is_empty() {
                        0
                    } else {
                        sparse.get(&physical).copied().unwrap_or(0)
                    };
                    (base | extra) as i64
                }
                Cells::U64(values) | Cells::Raw(_, values) => {
                    *values.get_unchecked(physical) as i64
                }
                Cells::Bool(values, sparse) => {
                    let base = u64::from(*values.get_unchecked(physical));
                    let extra = if sparse.is_empty() {
                        0
                    } else {
                        sparse.get(&physical).copied().unwrap_or(0)
                    };
                    (base | extra) as i64
                }
            }
        }
    }

    /// One cell's carrier at a row-major logical offset.
    fn load_cell(&self, logical_offset: usize) -> i64 {
        let physical = self
            .physical_offset(logical_offset)
            .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
        self.load_physical(physical)
    }

    /// Narrow one op-104 carrier cell to the target's raw bits, or the message the conversion
    /// traps with. The checked bridge entry records the same message instead of trapping.
    fn narrow_integer_cell(
        &self,
        raw: i64,
        target_kind: DenseKind,
        low: i128,
        high: i128,
        is_u64: bool,
    ) -> Result<u64, String> {
        let (exact, source_kind) = match self.kind() {
            DenseKind::F32 | DenseKind::F64 => {
                let rounded = f64::from_bits(raw as u64).trunc();
                let out_of_range = || trap_text::conversion_out_of_range("fractus", "numerus");
                if !rounded.is_finite() {
                    return Err(out_of_range());
                }
                let exact = if is_u64 {
                    if !(0.0..18_446_744_073_709_551_616.0).contains(&rounded) {
                        return Err(out_of_range());
                    }
                    i128::from(rounded as u64)
                } else {
                    if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                        .contains(&rounded)
                    {
                        return Err(out_of_range());
                    }
                    i128::from(rounded as i64)
                };
                (exact, "fractus")
            }
            DenseKind::U64 => (i128::from(raw as u64), "numerus"),
            DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                (i128::from(raw), "numerus")
            }
            DenseKind::Bool
            | DenseKind::Text
            | DenseKind::Opt
            | DenseKind::Cf32
            | DenseKind::Cf64 => return Err(trap_text::TENSOR_STORE_ELEMENT_KIND.to_owned()),
        };
        if !(low..=high).contains(&exact) {
            return Err(trap_text::conversion_out_of_range(source_kind, "numerus"));
        }
        Ok(match target_kind {
            DenseKind::I32 => u64::from((exact as i32) as u32),
            DenseKind::I64 => (exact as i64) as u64,
            DenseKind::U8 | DenseKind::U32 | DenseKind::U64 => exact as u64,
            _ => unreachable!(),
        })
    }

    /// The number of logical cells: dense cells, or the lane-vector count.
    fn logical_len(&self) -> usize {
        let Some(count) = tensor_shape_element_count(&self.shape) else {
            return 0;
        };
        if self.backing_len() == 0 { 0 } else { count }
    }

    /// The carrier tag one element crosses the optional box under, as the
    /// bridge's value cell does: floats widen to the binary64 carrier.
    fn value_tag(&self) -> i32 {
        match self.kind() {
            DenseKind::F32 | DenseKind::F64 => TAG_FLOAT,
            DenseKind::Bool => TAG_BOOL,
            DenseKind::U64 => TAG_U64,
            DenseKind::Text => crate::TAG_TEXT,
            DenseKind::Opt => crate::TAG_OPT,
            DenseKind::Cf32 | DenseKind::Cf64 => crate::TAG_COMPLEX,
            _ => TAG_INT,
        }
    }

    /// One element as a signed 128-bit integer (unsigned kinds zero-extend), or
    /// `None` for float and boolean kinds.
    #[cfg(test)]
    fn int_at(&self, offset: usize) -> Option<i128> {
        let physical = self.physical_offset(offset)?;
        let cells = self.cells.borrow();
        match &*cells {
            Cells::I32(values, _) => Some(i128::from(values[physical])),
            Cells::I64(values, _) => Some(i128::from(values[physical])),
            Cells::U8(values, _) => Some(i128::from(values[physical])),
            Cells::U32(values, _) => Some(i128::from(values[physical])),
            Cells::U64(values) => Some(i128::from(values[physical])),
            Cells::F32(..) | Cells::F64(..) | Cells::Bool(..) | Cells::Raw(..) => None,
        }
    }
}

/// Registrations that must pass between collections, however few tensors are live.
const COLLECT_FLOOR: usize = 64;

/// Highest generation whose signed high word stays nonnegative and can be decoded.
const MAX_HANDLE_GENERATION: u32 = i32::MAX as u32;

/// Words on the root stack: eight megabytes of address space, committed as frames use it.
const ROOT_WORDS: usize = 1 << 20;

/// One registry slot.
struct Entry {
    /// The registered tensor, dense or packed; `None` once freed.
    tensor: Option<RegionBox<TensorSlot, RegionAllocator>>,
    /// Bumped each time the slot is freed, so an old handle to it stops resolving.
    generation: u32,
    /// Live for the rest of the run.
    pinned: bool,
    /// Reached from a root during the collection in progress.
    marked: bool,
}

/// The tensor state one arena owns: the handle registry and the root stack.
pub(crate) struct TensorHost {
    alloc: RegionAllocator,
    entries: RegionVec<Entry>,
    /// Indexes of freed entries, reused before the table grows.
    free: RegionVec<usize>,
    /// Tensors registered after the last collection.
    registered_since_collection: usize,
    /// Tensors that survived the last collection.
    survivors: usize,
    /// The latest flat-list count mismatch, for the conversion's failure text.
    flat_failure: Option<(usize, usize)>,
    /// The latest checked integer narrowing's out-of-range message, for its failure text.
    narrow_failure: Option<String>,
    /// The root frames generated code publishes handles in.
    roots: RootStack,
}

impl TensorHost {
    fn new(alloc: RegionAllocator) -> Self {
        Self {
            alloc,
            entries: RegionVec::new_in(alloc),
            free: RegionVec::new_in(alloc),
            registered_since_collection: 0,
            survivors: 0,
            flat_failure: None,
            narrow_failure: None,
            roots: RootStack::new(alloc),
        }
    }

    /// Register a tensor slot and return its handle.
    fn register(&mut self, slot: TensorSlot) -> i64 {
        let index = if let Some(index) = self.free.pop() {
            self.entries[index].tensor = Some(RegionBox::new_in(slot, self.alloc));
            self.entries[index].pinned = false;
            index
        } else {
            self.entries.push(Entry {
                tensor: Some(RegionBox::new_in(slot, self.alloc)),
                generation: 1,
                pinned: false,
                marked: false,
            });
            self.entries.len() - 1
        };
        self.registered_since_collection += 1;
        pack(index, self.entries[index].generation)
    }

    /// Whether a handle names a live slot with its current generation.
    fn live(&self, handle: i64) -> Option<usize> {
        let (index, generation) = unpack(handle)?;
        self.entries
            .get(index)
            .filter(|entry| entry.generation == generation && entry.tensor.is_some())
            .map(|_| index)
    }

    /// The tensor slot a handle names, or the run ends by name: a freed or forged
    /// handle must not compute on the wrong data.
    pub(crate) fn slot(&self, handle: i64) -> &TensorSlot {
        let index = self
            .live(handle)
            .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic));
        let Some(slot) = self.entries[index].tensor.as_ref() else {
            exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic)
        };
        slot
    }

    /// The tensor slot a handle names, mutably; same failure contract as
    /// [`Self::slot`].
    fn slot_mut(&mut self, handle: i64) -> &mut TensorSlot {
        let index = self
            .live(handle)
            .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic));
        let Some(slot) = self.entries[index].tensor.as_mut() else {
            exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic)
        };
        slot
    }

    /// The dense tensor a handle names; a packed handle names no dense cells, so
    /// it ends the run with the element-kind failure instead of computing on
    /// words as cells.
    pub(crate) fn get(&self, handle: i64) -> &Tensor {
        match self.slot(handle) {
            TensorSlot::Dense(tensor) => tensor,
            TensorSlot::Packed(_) => {
                exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
            }
        }
    }

    /// The packed tensor a handle names; a dense or lane handle is rejected with
    /// the same element-kind failure.
    fn get_packed(&self, handle: i64) -> &PackedTensor {
        match self.slot(handle) {
            TensorSlot::Packed(packed) => packed,
            TensorSlot::Dense(_) => {
                exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
            }
        }
    }

    /// The packed tensor a handle names, mutably; same failure contract as
    /// [`Self::get_packed`].
    fn get_packed_mut(&mut self, handle: i64) -> &mut PackedTensor {
        match self.slot_mut(handle) {
            TensorSlot::Packed(packed) => packed,
            TensorSlot::Dense(_) => {
                exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
            }
        }
    }

    /// Keep a tensor for the rest of the run; the zero handle is accepted and ignored.
    pub(crate) fn pin(&mut self, handle: i64) -> bool {
        if handle == 0 {
            return true;
        }
        match self.live(handle) {
            Some(index) => {
                self.entries[index].pinned = true;
                true
            }
            None => false,
        }
    }

    /// Free every unpinned tensor that no root names, when enough were
    /// registered since the last collection to pay for one. The handles the
    /// call in progress holds are extra roots: a tensor that is only an
    /// argument of that call is named nowhere else.
    fn collect_if_due(&mut self, extra_roots: &[i64]) {
        if self.registered_since_collection < COLLECT_FLOOR.max(self.survivors) {
            return;
        }
        for root in self.roots.words().chain(extra_roots.iter().copied()) {
            if let Some(index) = self.live(root) {
                self.entries[index].marked = true;
            }
        }
        for (index, entry) in self.entries.iter_mut().enumerate() {
            let reachable = std::mem::take(&mut entry.marked);
            if entry.tensor.is_none() || reachable || entry.pinned {
                continue;
            }
            entry.tensor = None;
            if let Some(generation) = entry
                .generation
                .checked_add(1)
                .filter(|generation| *generation <= MAX_HANDLE_GENERATION)
            {
                entry.generation = generation;
                self.free.push(index);
            }
        }
        self.registered_since_collection = 0;
        self.survivors = self
            .entries
            .iter()
            .filter(|entry| entry.tensor.is_some())
            .count();
    }
}

/// A handle: the slot's generation above, its one-based index below, so zero is never issued.
fn pack(index: usize, generation: u32) -> i64 {
    (i64::from(generation) << 32) | (index as i64 + 1)
}

fn unpack(handle: i64) -> Option<(usize, u32)> {
    let index = usize::try_from(handle & 0xFFFF_FFFF).ok()?.checked_sub(1)?;
    let generation = u32::try_from(handle >> 32).ok()?;
    Some((index, generation))
}

/// The words generated code publishes its tensor handles in, one frame per live function.
struct RootStack {
    base: *mut i64,
    top: usize,
    frames: RegionVec<usize>,
    _storage: RegionVec<i64>,
}

impl RootStack {
    fn new(alloc: RegionAllocator) -> Self {
        // Only open frames are read; enter initializes their words before publication.
        let mut words = RegionVec::with_capacity_in(ROOT_WORDS, alloc);
        Self {
            base: words.as_mut_ptr(),
            top: 0,
            frames: RegionVec::new_in(alloc),
            _storage: words,
        }
    }

    /// Open a zeroed frame of `count` words and return its address, or `None` when
    /// the stack is exhausted.
    fn enter(&mut self, count: usize) -> Option<*mut i64> {
        let end = self
            .top
            .checked_add(count)
            .filter(|end| *end <= ROOT_WORDS)?;
        // SAFETY: `top..end` is inside the allocation, checked above.
        let frame_start = self.top;
        let frame = unsafe {
            let frame = self.base.add(frame_start);
            std::ptr::write_bytes(frame, 0, count);
            frame
        };
        self.top = end;
        self.frames.push(frame_start);
        Some(frame)
    }

    /// Close the frame returned at `base` and every frame above it. An address
    /// that is not an open frame base closes nothing.
    fn leave(&mut self, base: *mut i64) {
        let start = self.base as usize;
        let address = base as usize;
        let Some(offset) = address
            .checked_sub(start)
            .filter(|offset| offset % size_of::<i64>() == 0)
            .map(|offset| offset / size_of::<i64>())
        else {
            return;
        };
        let Some(frame) = self.frames.iter().rposition(|&frame| frame == offset) else {
            return;
        };
        self.top = offset;
        self.frames.truncate(frame);
    }

    /// Every published word.
    fn words(&self) -> impl Iterator<Item = i64> + '_ {
        // SAFETY: `index < top <= ROOT_WORDS`, inside the allocation; the volatile read
        // keeps the compiler from assuming no generated code wrote the word since.
        (0..self.top).map(|index| unsafe { self.base.add(index).read_volatile() })
    }
}

/// The tensor host one arena owns, created on first use.
///
/// # Safety
///
/// The pointer is the run's live root arena, and programs on this target are
/// single-threaded, so the returned borrow is exclusive in practice.
pub(crate) unsafe fn host(arena: *const Arena) -> &'static mut TensorHost {
    // SAFETY: the field lives as long as the arena; the borrow is unchecked and
    // exclusive by the single-threaded run contract.
    let slot = unsafe { &*std::ptr::addr_of!((*arena).tensors) };
    let current = unsafe { &mut *slot.get() };
    if current.is_null() {
        // SAFETY: the host and its region allocations are destroyed by this
        // stationary arena before its bump chunks are released.
        let alloc = unsafe { RegionAllocator::new(arena) };
        *current = unsafe { &*arena }.put_drop(TensorHost::new(alloc));
    }
    unsafe { &mut **current }
}

/// The explicit recyclable-region capability for this run.
///
/// # Safety
/// The root arena stays live and stationary until every returned allocation drops.
pub(crate) unsafe fn allocator(arena: *const Arena) -> RegionAllocator {
    unsafe { RegionAllocator::new(arena) }
}

/// The kind for an ABI code, or the run ends by name. The narrow bridge codes
/// (`TENSOR_KIND_I8/I16/U16`) name no dense kind of their own: they travel
/// under widened `i64` backing, and their finished stores check the declared
/// width through [`narrow_store`].
fn kind_from_code(code: i64) -> DenseKind {
    match code {
        // `abi::device::TENSOR_KIND_BF16 / TENSOR_KIND_F16`
        8 | 15 => DenseKind::F64,
        // `abi::device::TENSOR_KIND_I8 / I16 / U16`
        10..=12 => DenseKind::I64,
        _ => {
            if let Some((_, signed, _, _)) = packed_narrowing_of(code) {
                return if signed {
                    DenseKind::I64
                } else {
                    DenseKind::U64
                };
            }
            DenseKind::from_code(code).unwrap_or_else(|| {
                exit_trap(trap_text::clif::TENSOR_ELEMENT_KIND, TrapKind::ProgramLogic)
            })
        }
    }
}

/// Decode a packed element-kind code into `(bits, signed, low, high)`, or `None` for a
/// dense/boxed kind. Mirrors `abi::device::packed_kind_code`: the code is
/// `PACKED_KIND_BASE (18) + 2 * bits + signed`, admitting unsigned 1..=63 and signed 2..=63.
fn packed_narrowing_of(code: i64) -> Option<(u8, bool, i128, i128)> {
    let offset = code - 18;
    if !(2..=127).contains(&offset) {
        return None;
    }
    let bits = (offset / 2) as u8;
    let signed = offset % 2 == 1;
    if bits == 0 || bits > 63 || (signed && bits < 2) {
        return None;
    }
    let (low, high) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    Some((bits, signed, low, high))
}

/// One dense cell's exact integer value for checked narrowing, or the message the conversion
/// reports. Floats truncate and must stay inside the unsigned/signed 64-bit interval.
fn exact_integer_cell(tensor: &Tensor, raw: i64) -> Result<i128, String> {
    match tensor.kind() {
        DenseKind::F32 | DenseKind::F64 => {
            let rounded = f64::from_bits(raw as u64).trunc();
            if !rounded.is_finite()
                || !(-9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0).contains(&rounded)
            {
                return Err(trap_text::conversion_out_of_range("fractus", "numerus"));
            }
            if rounded < 0.0 {
                Ok(i128::from(rounded as i64))
            } else {
                Ok(i128::from(rounded as u64))
            }
        }
        DenseKind::U64 => Ok(i128::from(raw as u64)),
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => Ok(i128::from(raw)),
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            Err(trap_text::TENSOR_STORE_ELEMENT_KIND.to_owned())
        }
    }
}

/// A newly built packed tensor holding `values` at `(bits, signed)`, or `None` when the shape
/// cannot carry them. Every value was already range-checked against the destination width.
fn packed_tensor_from_cells(
    alloc: RegionAllocator,
    shape: &[i64],
    bits: u8,
    signed: bool,
    values: &[i64],
) -> Option<PackedTensor> {
    let mut packed = PackedTensor::new(alloc, collect(alloc, shape.iter().copied()), bits, signed)?;
    for (index, value) in values.iter().enumerate() {
        packed.set(index, TAG_INT, *value).ok()?;
    }
    Some(packed)
}

/// The op-104 integer target as its backing kind, inclusive range, and whether the target is the
/// exact `u64` whose float source range differs.
fn integer_narrowing_target(code: i64) -> (DenseKind, i128, i128, bool) {
    match code {
        10 => (
            DenseKind::I64,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            false,
        ),
        11 => (
            DenseKind::I64,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            false,
        ),
        12 => (DenseKind::I64, 0, i128::from(u16::MAX), false),
        2 => (
            DenseKind::I32,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            false,
        ),
        3 => (
            DenseKind::I64,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            false,
        ),
        4 => (DenseKind::U8, 0, i128::from(u8::MAX), false),
        5 => (DenseKind::U32, 0, i128::from(u32::MAX), false),
        6 => (DenseKind::U64, 0, i128::from(u64::MAX), true),
        _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
    }
}

/// One narrow element width's inclusive store range and display name.
struct NarrowStore {
    /// The smallest finished cell the declared width admits.
    low: i128,
    /// The largest finished cell the declared width admits.
    high: i128,
    /// The width's display name, as the store trap spells it.
    name: &'static str,
}

/// The narrow store policy for an ABI kind code, or `None` for the dense kinds
/// whose stores `store_int_cell` already narrows. The codes mirror
/// `abi::device::TENSOR_KIND_I8/I16/U16`: signed narrow elements keep the
/// sign-extended `i64` carrier so reductions widen every term, and the width
/// applies once where the finished cell lands (ruling 17).
fn narrow_store(code: i64) -> Option<NarrowStore> {
    match code {
        // `abi::device::TENSOR_KIND_I8`
        10 => Some(NarrowStore {
            low: i128::from(i8::MIN),
            high: i128::from(i8::MAX),
            name: "i8",
        }),
        // `abi::device::TENSOR_KIND_I16`
        11 => Some(NarrowStore {
            low: i128::from(i16::MIN),
            high: i128::from(i16::MAX),
            name: "i16",
        }),
        // `abi::device::TENSOR_KIND_U16`
        12 => Some(NarrowStore {
            low: 0,
            high: i128::from(u16::MAX),
            name: "u16",
        }),
        _ => None,
    }
}

/// Read a runtime list of cells as one coordinate vector of nonnegative integers.
///
/// `invalid_error` names the trap for a cell that is not a nonnegative integer. The
/// caller owns that identity so a store reports the store's text and a read the read's.
///
/// # Safety
///
/// `list` is a live runtime list handle for the call.
unsafe fn index_list(list: *mut List, invalid_error: &'static str) -> Vec<i64> {
    // SAFETY: live list handle for the call.
    unsafe { list_ref(list).items.as_slice() }
        .iter()
        .map(|&(tag, bits)| {
            if tag == TAG_INT && bits >= 0 {
                bits
            } else {
                exit_trap(invalid_error, TrapKind::ProgramLogic)
            }
        })
        .collect()
}

/// Read a runtime list's cells.
///
/// # Safety
///
/// `list` is a live runtime list handle for the call.
unsafe fn cells_of(list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: live list handle for the call.
    unsafe { list_ref(list).items.as_slice() }.to_vec()
}

/// Register a dense tensor, collecting first when enough registrations have
/// piled up. The call's own handles are extra roots, as the bridge's
/// registration does.
pub(crate) unsafe fn register(arena: *const Arena, tensor: Tensor, extra_roots: &[i64]) -> i64 {
    // SAFETY: live arena; the borrow ends before the registration mutates.
    unsafe { host(arena) }.collect_if_due(extra_roots);
    unsafe { host(arena) }.register(TensorSlot::Dense(tensor))
}

/// Register a packed tensor, with the same collection contract as [`register`].
unsafe fn register_packed(arena: *const Arena, packed: PackedTensor, extra_roots: &[i64]) -> i64 {
    // SAFETY: live arena; the borrow ends before the registration mutates.
    unsafe { host(arena) }.collect_if_due(extra_roots);
    unsafe { host(arena) }.register(TensorSlot::Packed(packed))
}

/// Create one tensor of the given element kind, filled from one tagged cell.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_create(
    arena: *const Arena,
    fill_tag: i32,
    fill_bits: i64,
    shape: *mut List,
    kind: i64,
) -> i64 {
    let (kind, fill_bits) = if let Some(packed_fmt) = float_format_from_code(kind) {
        let rounded = if fill_tag == TAG_FLOAT {
            crate::param_float::round(f64::from_bits(fill_bits as u64), packed_fmt).to_bits() as i64
        } else {
            fill_bits
        };
        (DenseKind::F64, rounded)
    } else {
        (kind_from_code(kind), fill_bits)
    };
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    if shape.iter().any(|&extent| extent < 0) {
        exit_trap(ERR_CREA_INVALID_SHAPE, TrapKind::ProgramLogic);
    }
    match Tensor::filled(
        unsafe { allocator(arena) },
        kind,
        (fill_tag, fill_bits),
        collect(unsafe { allocator(arena) }, shape),
    ) {
        Ok(tensor) => unsafe { register(arena, tensor, &[]) },
        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
    }
}

/// The empty tensor: register one rank-zero tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_empty(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    unsafe { register(arena, Tensor::empty(allocator(arena)), &[]) }
}

/// The object runtime's empty aggregate has a backed default cell, not an unbacked seed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_unbacked_seed(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    // SAFETY: the live arena owns the tensor registry; validate the handle.
    unsafe { host(arena) }.slot(handle);
    0
}

/// Checked read: the element bits carry the value form of the call site's type.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = tensor.physical_offset_for_coords(&index);
    match (tensor.lanes.as_ref(), offset) {
        // A lane cell crosses as one fresh list of its lane cells.
        (Some(lanes), Some(offset)) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        (None, Some(offset)) => tensor.load_physical(offset),
        _ => exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Checked linear logical read, sharing the coordinate read's scalar carrier contract.
/// No index list or shape decoding is needed for a scalar MIR projection.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: the live arena owns the registry and tensor handle.
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    match tensor.lanes.as_ref() {
        Some(lanes) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        None => tensor.load_physical(offset),
    }
}

/// Unchecked linear logical read for a MIR-proven index into a statically known dense scalar
/// tensor. Contiguous tensors skip bounds checks completely; strided views retain affine offset
/// resolution.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered dense tensor, and `0 <= index < logical_len`
/// was proved by MIR for this access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: the live arena owns the registry and tensor handle.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        // SAFETY: MIR proved `0 <= index < logical_len == backing_len`.
        return unsafe { tensor.load_physical_unchecked(index as usize) };
    }
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    match tensor.lanes.as_ref() {
        Some(lanes) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        None => tensor.load_physical(offset),
    }
}

/// Optional read: a wrong-rank or out-of-range coordinate returns null.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_get_opt(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_some() {
        return 0;
    }
    match tensor.physical_offset_for_coords(&index) {
        Some(offset) => {
            let (tag, bits) = (tensor.value_tag(), tensor.load_physical(offset));
            crate::__faber_clif_v1_opt_some(arena, tag, bits) as i64
        }
        None => 0,
    }
}

/// Write one element by coordinate list.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live index list handle and arena for the call. A negative coordinate is a
    // store failure, so it traps with the store's text rather than the read's.
    let index = unsafe { index_list(index, ERR_PONDE_INVALID_INDEX) };
    // A lane tensor stores one whole lane vector per element, by copy: the value
    // is a list of lane cells, and the stored cells never share its buffer.
    // SAFETY: live arena; the handle names a registry tensor.
    if unsafe { host(arena) }.get(handle).lanes.is_some() {
        // SAFETY: a list-tagged value cell carries a live list handle.
        unsafe { store_lane_vector(arena, handle, &index, value_tag, value_bits) };
        return;
    }
    // SAFETY: live arena; the handle names a registry tensor.
    let (cell, offset) = {
        let tensor = unsafe { host(arena) }.get(handle);
        let cell = Tensor::store_cell(tensor.kind(), (value_tag, value_bits))
            .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
        let offset = tensor.physical_offset_for_coords(&index);
        (cell, offset)
    };
    match offset {
        Some(offset) => {
            // SAFETY: live arena; the handle names the same registry tensor.
            unsafe { host(arena) }
                .get(handle)
                .cells
                .borrow_mut()
                .set_raw(offset, cell);
        }
        None => exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Unchecked linear logical write for a MIR-proven index into a statically known dense scalar
/// tensor. Skips coordinate-list construction, contiguous bounds checks, and runtime tag checks,
/// while preserving view strides and narrow element-width validation.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered dense tensor, and `0 <= index < logical_len`
/// was proved by MIR for this access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_set_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_bits: i64,
) {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let cell = Tensor::store_cell_untagged(tensor.kind(), value_bits)
        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        // SAFETY: MIR proved `0 <= index < logical_len == backing_len`.
        unsafe {
            tensor
                .cells
                .borrow_mut()
                .set_raw_unchecked(index as usize, cell)
        };
        return;
    }
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    tensor.cells.borrow_mut().set_raw(offset, cell);
}

/// Store one lane vector into a lane tensor's element, copying its cells.
///
/// The value must be a list of exactly the element's lane count; a scalar or a
/// list of another width is a kind mismatch, never a partial write.
unsafe fn store_lane_vector(
    arena: *const Arena,
    handle: i64,
    index: &[i64],
    value_tag: i32,
    value_bits: i64,
) {
    if value_tag != TAG_LIST {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    }
    // SAFETY: a list-tagged cell carries a live list handle for the call.
    let incoming = unsafe { cells_of(value_bits as *mut List) };
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = tensor
        .physical_offset_for_coords(index)
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    let Some(lanes) = tensor.lanes.as_ref() else {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    };
    let mut lanes = lanes.borrow_mut();
    let slot = &mut lanes[offset];
    if slot.len() != incoming.len() {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    }
    slot.copy_from_slice(&incoming);
}

/// Swap the last two axes of a dense tensor as a zero-copy shared-storage view.
/// Packed tensors cross row-padding boundaries on transpose and fail closed.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_transpose(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena for the call.
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }.slot(handle) {
        TensorSlot::Dense(tensor) => tensor.transposed_view(alloc),
        TensorSlot::Packed(_) => exit_trap(ERR_TENSOR_TRANSPOSE_INVALID, TrapKind::ProgramLogic),
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Decode a packed creation shape: a live list of nonnegative integer extents,
/// rank at least one (the last axis is the packed inner row). A non-integer or
/// negative cell is a read failure, an empty list an invalid shape.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
unsafe fn packed_shape(shape: *mut List) -> Vec<i64> {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    if shape.is_empty() {
        exit_trap(ERR_CREA_INVALID_SHAPE, TrapKind::ProgramLogic);
    }
    shape
}

/// Decode a packed element width and signedness: unsigned widths 1..=64 and
/// signed widths 2..=64, the packed creation contract.
fn packed_width(signed: i32, width: i64) -> (bool, u8) {
    let signed = match signed {
        0 => false,
        1 => true,
        _ => exit_trap(trap_text::clif::TENSOR_ELEMENT_KIND, TrapKind::ProgramLogic),
    };
    let width = u8::try_from(width)
        .ok()
        .filter(|width| (1..=64).contains(width))
        .filter(|width| !signed || *width > 1)
        .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_ELEMENT_KIND, TrapKind::ProgramLogic));
    (signed, width)
}

/// The checked packed layout of a decoded shape: the run ends with the
/// element-count overflow trap when no packed buffer can represent it.
fn packed_layout(shape: &[i64], width: u8, signed: bool) -> PackedLayout {
    PackedLayout::new(shape, width, signed)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic))
}

/// Create one zero-initialized packed tensor: (shape list, element width, signed
/// flag) -> handle. Rank must be at least one (the last axis is the packed inner
/// row), extents nonnegative, unsigned widths 1..=64 and signed widths 2..=64. A
/// shape no packed buffer can represent ends the run with the element-count
/// overflow trap, before any allocation is requested.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_create(
    arena: *const Arena,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    match PackedTensor::new(
        unsafe { allocator(arena) },
        collect(unsafe { allocator(arena) }, shape),
        width,
        signed,
    ) {
        Some(packed) => unsafe { register_packed(arena, packed, &[]) },
        None => exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic),
    }
}

/// Create a shared-backing packed reshape. The inner row extent must stay fixed;
/// viewed tensors may only retain their current grouping of outer axes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_reshape(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    let shape = unsafe { index_list(shape, ERR_NEGATIVE_DIM) };
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }
        .get_packed(handle)
        .reshape(alloc, &shape)
    {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Create an affine axis-0 packed slice (start, end, positive step).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }
        .get_packed(handle)
        .slice_axis0(alloc, start, end, step)
    {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Create an affine multi-axis row view. The inner axis is kept whole; each
/// list has one entry per axis and flags cross as TAG_BOOL cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut List,
    ends: *mut List,
    steps: *mut List,
    keeps: *mut List,
    inclusives: *mut List,
) -> i64 {
    let starts = unsafe { index_list(starts, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let ends = unsafe { index_list(ends, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let steps = unsafe { index_list(steps, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let flags = |list: *mut List| -> Vec<bool> {
        unsafe { cells_of(list) }
            .into_iter()
            .map(|(tag, value)| {
                if tag == crate::TAG_BOOL && matches!(value, 0 | 1) {
                    value != 0
                } else {
                    exit_trap(ERR_SECTIO_INVALID_SLICE_BOUNDS, TrapKind::ProgramLogic)
                }
            })
            .collect()
    };
    let keeps = flags(keeps);
    let inclusives = flags(inclusives);
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }.get_packed(handle).slice_nd(
        alloc,
        &starts,
        &ends,
        &steps,
        &keeps,
        &inclusives,
    ) {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Transposition moves the packed inner row and always requires repacking.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_transpose(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    unsafe { host(arena) }.get_packed(handle);
    exit_trap(ERR_FORMA_LAYOUT_NOT_VIEWABLE, TrapKind::ProgramLogic)
}

/// Checked packed read by coordinate list: the element's bits in the carrier
/// form of its width, signed values sign-extended and unsigned values
/// zero-extended. The failure contract matches the dense coordinate read.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let offset =
        tensor_flat_offset(&packed.shape, &index).filter(|&offset| offset < packed.logical_len());
    match offset.and_then(|offset| packed.get(offset)) {
        Some(bits) => bits,
        None => exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Checked packed linear read: one row-major logical index at any rank, sharing
/// the coordinate read's storage and carrier contract. The failure contract
/// matches the dense linear read.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let offset = usize::try_from(index)
        .ok()
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    packed
        .get(offset)
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic))
}

/// Checked packed store by coordinate list: (handle, index list, value tag, value
/// bits). The whole element is validated before any word is touched, so a
/// rejected value leaves every neighbor untouched. The failure contract matches
/// the dense coordinate store.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live index list handle and arena for the call. A negative coordinate is a
    // store failure, so it traps with the store's text rather than the read's.
    let index = unsafe { index_list(index, ERR_PONDE_INVALID_INDEX) };
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed_mut(handle);
    let offset = tensor_flat_offset(&packed.shape, &index)
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    if let Err(message) = packed.set(offset, value_tag, value_bits) {
        exit_trap(message, TrapKind::ProgramLogic);
    }
}

/// Checked packed linear store: one row-major logical index at any rank, sharing
/// the coordinate store's storage and validation contract.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_set_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed_mut(handle);
    let offset = usize::try_from(index)
        .ok()
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    if let Err(message) = packed.set(offset, value_tag, value_bits) {
        exit_trap(message, TrapKind::ProgramLogic);
    }
}

/// Build a packed tensor from a flat list of element cells: (flat list, shape
/// list, element width, signed flag) -> handle. The list must fill the shape
/// exactly (a mismatch ends the run with the Rust carrier's count text) and
/// every cell must carry an in-range element in the width's own carrier form
/// (`TAG_INT` for signed widths, nonnegative `TAG_INT` or `TAG_U64` for
/// unsigned ones), the packed store's contract.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    // SAFETY: live flat list handle for the call.
    let cells = unsafe { cells_of(flat) };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if cells.len() != count {
        exit_trap(ERR_TENSOR_COUNT_MISMATCH, TrapKind::ProgramLogic);
    }
    let mut packed = match PackedTensor::new(
        unsafe { allocator(arena) },
        collect(unsafe { allocator(arena) }, shape),
        width,
        signed,
    ) {
        Some(packed) => packed,
        None => exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic),
    };
    for (offset, &(tag, bits)) in cells.iter().enumerate() {
        if let Err(message) = packed.set(offset, tag, bits) {
            exit_trap(message, TrapKind::ProgramLogic);
        }
    }
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's logical elements into a fresh list tagged as the call
/// names, row-major over every axis: the flat-list export.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let cells: Vec<(i32, i64)> = (0..packed.logical_len())
        .map(|offset| {
            (
                tag,
                packed
                    .get(offset)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)),
            )
        })
        .collect();
    list_new_from(arena, &cells)
}

/// Build a packed tensor from a row-padded `list<b32>` word stream: (word list,
/// shape list, element width, signed flag) -> handle. The word count must match
/// the shape's padded layout exactly, every cell must carry a 32-bit pattern,
/// and the unused trailing padding bits of every inner row are zeroed so the
/// pad-zero invariant holds from construction on.
///
/// # Safety
///
/// `words` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_words(
    arena: *const Arena,
    words: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    let layout = packed_layout(&shape, width, signed);
    // SAFETY: live word list handle for the call.
    let cells = unsafe { cells_of(words) };
    for &(tag, bits) in &cells {
        if tag != TAG_B32 || u32::try_from(bits).is_err() {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            );
        }
    }
    if cells.len() != layout.words {
        return 0;
    }
    let mut image = Vec::with_capacity(layout.words);
    for &(_, bits) in &cells {
        let word = u32::try_from(bits).unwrap_or_else(|_| {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            )
        });
        image.push(word);
    }
    let packed = PackedTensor {
        shape: collect(unsafe { allocator(arena) }, shape),
        storage: PackedStorage::from_image(
            unsafe { allocator(arena) },
            layout,
            width,
            signed,
            &image,
        ),
        view: None,
    };
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's row-padded 32-bit words into a fresh `list<b32>`, in
/// logical row order, with every row's trailing padding bits zero: the word
/// export invariant.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_to_words(
    arena: *const Arena,
    handle: i64,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let cells: Vec<(i32, i64)> = packed
        .logical_words()
        .into_iter()
        .map(|word| (TAG_B32, i64::from(word)))
        .collect();
    list_new_from(arena, &cells)
}

/// Build a packed tensor from a byte stream: (byte list, shape list, element
/// width, signed flag, big-endian flag) -> handle. The byte count must be
/// `4 * word_count` exactly, every cell must carry a byte, and each word is
/// decoded in the hinted byte order before the row padding is zeroed. Returns zero
/// on a count mismatch; malformed cells and invalid or overflowing layouts trap.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
    big_endian: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    let layout = packed_layout(&shape, width, signed);
    // SAFETY: live byte list handle for the call.
    let cells = unsafe { cells_of(bytes) };
    for &(tag, bits) in &cells {
        if tag != TAG_B8 || u8::try_from(bits).is_err() {
            exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic);
        }
    }
    let expected_bytes = layout
        .words
        .checked_mul(4)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if expected_bytes != cells.len() {
        return 0;
    }
    let big_endian = big_endian != 0;
    let mut image = Vec::with_capacity(layout.words);
    let (chunks, remainder) = cells.as_chunks::<4>();
    if !remainder.is_empty() {
        return 0;
    }
    for chunk in chunks {
        let mut encoded = [0u8; 4];
        for (slot, &(_, bits)) in encoded.iter_mut().zip(chunk) {
            *slot = u8::try_from(bits).unwrap_or_else(|_| {
                exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic)
            });
        }
        let word = if big_endian {
            u32::from_be_bytes(encoded)
        } else {
            u32::from_le_bytes(encoded)
        };
        image.push(word);
    }
    let packed = PackedTensor {
        shape: collect(unsafe { allocator(arena) }, shape),
        storage: PackedStorage::from_image(
            unsafe { allocator(arena) },
            layout,
            width,
            signed,
            &image,
        ),
        view: None,
    };
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's row-padded words into a fresh `list<b8>`, each word
/// encoded in the hinted byte order: the endian-byte export.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    big_endian: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let big_endian = big_endian != 0;
    let mut cells = Vec::new();
    for word in packed.logical_words() {
        let encoded = if big_endian {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        for byte in encoded {
            cells.push((TAG_B8, i64::from(byte)));
        }
    }
    list_new_from(arena, &cells)
}

/// Copy a tensor's cells into another's existing storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_copy_into(
    arena: *const Arena,
    destination: i64,
    source: i64,
) {
    let (source_shape, source_cells, source_lanes) = {
        // SAFETY: live arena; both handles name registry tensors.
        let host = unsafe { host(arena) };
        let source = host.get(source);
        let alloc = source.allocator();
        let lanes = source.lanes.as_ref().map(|lanes| {
            let lanes = lanes.borrow();
            let len = source.logical_len();
            (0..len)
                .map(|logical| {
                    let physical = source.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    lanes[physical].to_vec()
                })
                .collect::<Vec<_>>()
        });
        (
            clone_copy(&source.shape),
            if lanes.is_some() {
                Cells::new(DenseKind::F64, alloc, 0)
            } else {
                source.materialize_cells(alloc)
            },
            lanes,
        )
    };
    // SAFETY: live arena; destination names a registry tensor.
    let destination = unsafe { host(arena) }.get(destination);
    if destination.shape != source_shape {
        exit_trap(ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, TrapKind::ProgramLogic);
    }
    let dst_contiguous = destination.is_contiguous();
    let dst_backing_len = destination.backing_len();
    match (destination.lanes.as_ref(), source_lanes) {
        (Some(slots), Some(source)) => {
            let mut slots = slots.borrow_mut();
            if dst_contiguous {
                for (slot, lane) in slots.iter_mut().zip(&source) {
                    if slot.len() != lane.len() {
                        exit_trap(
                            trap_text::TENSOR_COPY_INTO_LANE_COUNT,
                            TrapKind::ProgramLogic,
                        );
                    }
                    slot.copy_from_slice(lane);
                }
            } else {
                for (logical, lane) in source.iter().enumerate() {
                    let physical = destination
                        .physical_offset_in_backing(logical, dst_backing_len)
                        .unwrap_or_else(|| {
                            exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                        });
                    let slot = &mut slots[physical];
                    if slot.len() != lane.len() {
                        exit_trap(
                            trap_text::TENSOR_COPY_INTO_LANE_COUNT,
                            TrapKind::ProgramLogic,
                        );
                    }
                    slot.copy_from_slice(lane);
                }
            }
        }
        (None, None) => {
            if dst_contiguous {
                destination.cells.borrow_mut().copy_from(&source_cells);
            } else {
                let len = source_cells.len();
                let mut cells = destination.cells.borrow_mut();
                let dst_kind = cells.kind();
                let src_kind = source_cells.kind();
                for logical in 0..len {
                    let physical = destination
                        .physical_offset_in_backing(logical, dst_backing_len)
                        .unwrap_or_else(|| {
                            exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                        });
                    let raw = match (dst_kind, src_kind) {
                        (DenseKind::F32, DenseKind::F64) => {
                            let val = f64::from_bits(source_cells.raw(logical));
                            u64::from((val as f32).to_bits())
                        }
                        (DenseKind::F64, DenseKind::F32) => {
                            let val = f32::from_bits(source_cells.raw(logical) as u32);
                            f64::from(val).to_bits()
                        }
                        _ => source_cells.raw(logical),
                    };
                    cells.set_raw(physical, raw);
                }
            }
        }
        _ => exit_trap(
            trap_text::TENSOR_COPY_INTO_ELEMENT_KIND,
            TrapKind::ProgramLogic,
        ),
    }
}

#[path = "tensor_window.rs"]
mod window;
pub use window::__faber_clif_v1_tensor_slice_view_copy_into;

#[path = "tensor_views.rs"]
mod views;
pub use views::{
    __faber_clif_v1_sparse_nonzero_count, __faber_clif_v1_tensor_expand,
    __faber_clif_v1_tensor_limes_builtin, __faber_clif_v1_tensor_materialize,
    __faber_clif_v1_tensor_rank, __faber_clif_v1_tensor_reshape, __faber_clif_v1_tensor_select,
    __faber_clif_v1_tensor_shift, __faber_clif_v1_tensor_slice, __faber_clif_v1_tensor_slice_nd,
    __faber_clif_v1_tensor_whole_eq,
};

#[path = "tensor_ops.rs"]
mod ops;
pub use ops::{__faber_clif_v1_tensor_arithmetic, __faber_clif_v1_tensor_method};

/// Read one axis extent: dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_extent(
    arena: *const Arena,
    handle: i64,
    axis: i32,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    usize::try_from(axis)
        .ok()
        .and_then(|axis| shape.get(axis).copied())
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_AXIS_OUT_OF_RANGE, TrapKind::ProgramLogic))
}

/// The element count of a tensor: the product of its extents, rank zero counting one.
/// Dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_length(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    tensor_shape_element_count(shape)
        .and_then(|count| i64::try_from(count).ok())
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic))
}

/// Read a tensor's extents as a fresh list of integer cells in axis order.
/// Dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape(
    arena: *const Arena,
    handle: i64,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    let cells: Vec<(i32, i64)> = shape.iter().map(|&extent| (TAG_INT, extent)).collect();
    list_new_from(arena, &cells)
}

/// Average a dense tensor's logical cells in binary64; empty input yields NaN.
#[allow(clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_mean(arena: *const Arena, handle: i64) -> f64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_some() {
        exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        );
    }
    let len = tensor.logical_len();
    if len == 0 {
        return 0.0_f64 / 0.0_f64;
    }
    let cells = tensor.cells.borrow();
    let contiguous = tensor.is_contiguous();
    let mut sum = 0.0_f64;
    macro_rules! sum_mean {
        ($values:expr, $convert:expr) => {
            if contiguous {
                for &value in $values {
                    sum += $convert(value);
                }
            } else {
                for logical in 0..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    sum += $convert($values[physical]);
                }
            }
        };
    }
    match &*cells {
        Cells::F32(values, _) => sum_mean!(values, f64::from),
        Cells::F64(values, _) => sum_mean!(values, |x: f64| x),
        Cells::I32(values, _) => sum_mean!(values, f64::from),
        Cells::I64(values, _) => sum_mean!(values, |x: i64| x as f64),
        Cells::U8(values, _) => sum_mean!(values, f64::from),
        Cells::U32(values, _) => sum_mean!(values, f64::from),
        Cells::U64(values) => sum_mean!(values, |x: u64| x as f64),
        Cells::Bool(_, _) | Cells::Raw(_, _) => exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        ),
    }
    sum / len as f64
}

/// Sum a dense tensor's logical cells using the scalar carrier of its element kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_sum(
    arena: *const Arena,
    handle: i64,
    kind: i64,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    let contiguous = tensor.is_contiguous();
    let cells = tensor.cells.borrow();
    match kind {
        DenseKind::F32 | DenseKind::F64 => {
            let mut total = crate::float_sum::ExactF64Sum::default();
            macro_rules! add_float {
                ($values:expr,$convert:expr) => {
                    if contiguous {
                        for &value in $values {
                            if total.add($convert(value)).is_none() {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
                            }
                        }
                    } else {
                        for logical in 0..len {
                            let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                                exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                            });
                            if total.add($convert($values[physical])).is_none() {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
                            }
                        }
                    }
                };
            }
            match &*cells {
                Cells::F32(values, _) => add_float!(values, f64::from),
                Cells::F64(values, _) => add_float!(values, |x: f64| x),
                _ if len == 0 => {}
                _ => exit_trap(
                    trap_text::TENSOR_SUM_ELEMENT_TYPE_MISMATCH,
                    TrapKind::ProgramLogic,
                ),
            }
            let total = total
                .total()
                .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
            i64::from_ne_bytes(total.to_bits().to_ne_bytes())
        }
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
            let mut total: i128 = 0;
            macro_rules! add_int {
                ($values:expr,$convert:expr) => {
                    if contiguous {
                        for &value in $values {
                            total = total.checked_add($convert(value)).unwrap_or_else(|| {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                            });
                        }
                    } else {
                        for logical in 0..len {
                            let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                                exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                            });
                            total = total
                                .checked_add($convert($values[physical]))
                                .unwrap_or_else(|| {
                                    exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                });
                        }
                    }
                };
            }
            match &*cells {
                Cells::I32(values, _) => add_int!(values, |x: i32| i128::from(x)),
                Cells::I64(values, _) => add_int!(values, |x: i64| i128::from(x)),
                Cells::U8(values, _) => add_int!(values, |x: u8| i128::from(x)),
                Cells::U32(values, _) => add_int!(values, |x: u32| i128::from(x)),
                Cells::U64(values) => add_int!(values, |x: u64| i128::from(x)),
                _ if len == 0 => {}
                _ => exit_trap(
                    trap_text::TENSOR_SUM_ELEMENT_TYPE_MISMATCH,
                    TrapKind::ProgramLogic,
                ),
            }
            i64::try_from(total)
                .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
        }
        DenseKind::U64 => {
            let total = if contiguous {
                cells
                    .checked_sum_raw()
                    .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
            } else {
                let mut acc = 0_u128;
                for logical in 0..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    acc = acc
                        .checked_add(u128::from(cells.raw(physical)))
                        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
                }
                acc
            };
            let total = u64::try_from(total)
                .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
            i64::from_ne_bytes(total.to_ne_bytes())
        }
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap(
                trap_text::TENSOR_SUM_REQUIRES_NUMERIC_ELEMENTS,
                TrapKind::ProgramLogic,
            )
        }
    }
}

/// Fold max/min in row-major order, using the optional identity only for empty tensors.
///
/// # Safety
///
/// `handle` names a live tensor; `identity` is null or a live optional float cell.
#[allow(
    clippy::cast_precision_loss,
    reason = "integer extrema are widened to binary64 as before"
)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_extremum(
    arena: *const Arena,
    handle: i64,
    maximum: i32,
    identity: *const crate::Present,
) -> *const crate::Present {
    // SAFETY: live arena and tensor handle for the call.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    if len == 0 {
        return identity;
    }
    let contiguous = tensor.is_contiguous();
    let cells = tensor.cells.borrow();
    macro_rules! fold_extremum {
        ($values:expr, $convert:expr) => {{
            if contiguous {
                let mut result = $convert($values[0]);
                for &value in &$values[1..] {
                    result = if maximum != 0 {
                        result.max($convert(value))
                    } else {
                        result.min($convert(value))
                    };
                }
                result
            } else {
                let first = tensor
                    .physical_offset(0)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                let mut result = $convert($values[first]);
                for logical in 1..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    result = if maximum != 0 {
                        result.max($convert($values[physical]))
                    } else {
                        result.min($convert($values[physical]))
                    };
                }
                result
            }
        }};
    }
    let result = match &*cells {
        Cells::F32(values, _) => fold_extremum!(values, f64::from),
        Cells::F64(values, _) => fold_extremum!(values, |x: f64| x),
        Cells::I32(values, _) => fold_extremum!(values, |x: i32| f64::from(x)),
        Cells::I64(values, _) => fold_extremum!(values, |x: i64| x as f64),
        Cells::U8(values, _) => fold_extremum!(values, |x: u8| f64::from(x)),
        Cells::U32(values, _) => fold_extremum!(values, |x: u32| f64::from(x)),
        Cells::U64(values) => fold_extremum!(values, |x: u64| x as f64),
        Cells::Bool(_, _) | Cells::Raw(_, _) => exit_trap(
            trap_text::TENSOR_EXTREMUM_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    };
    crate::__faber_clif_v1_opt_some(arena, TAG_FLOAT, result.to_bits() as i64)
}

/// Copy a tensor's logical cells into a fresh list tagged for its element type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    // A lane tensor flattens into one fresh list per element, each a list cell.
    if let Some(lanes) = tensor.lanes.as_ref() {
        let lanes = lanes.borrow();
        let cells: Vec<(i32, i64)> = (0..len)
            .map(|logical| {
                let physical = tensor
                    .physical_offset(logical)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                (TAG_LIST, list_new_from(arena, &lanes[physical]) as i64)
            })
            .collect();
        return list_new_from(arena, &cells);
    }
    let cells: Vec<(i32, i64)> = (0..len)
        .map(|logical| (tag, tensor.load_cell(logical)))
        .collect();
    list_new_from(arena, &cells)
}

/// Build a tensor from a flat list of cells. The exact form needs the list to
/// fill the shape; the padded form (flag bit 0) fills a shorter list out with
/// the given cell and ends the run on a longer one.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    let packed_float_fmt = float_format_from_code(kind);
    let kind = if packed_float_fmt.is_some() {
        DenseKind::F64
    } else {
        kind_from_code(kind)
    };
    // Conversion extents have their own negative-size trap, not a coordinate-read failure.
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { list_ref(shape).items.as_slice() }
        .iter()
        .map(|&(tag, extent)| match (tag, extent) {
            (TAG_INT, extent) if extent >= 0 => extent,
            (TAG_INT, extent) => exit_trap(&size_lift_negative(extent), TrapKind::ProgramLogic),
            _ => exit_trap(
                trap_text::TENSOR_SHAPE_ELEMENT_NOT_NUMERUS,
                TrapKind::ProgramLogic,
            ),
        })
        .collect::<Vec<_>>();
    // SAFETY: live flat list handle for the call.
    let mut cells = unsafe { cells_of(flat) };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if flags & 1 != 0 {
        if cells.len() > count {
            exit_trap(trap_text::TENSOR_CONVERSION_COUNT, TrapKind::ProgramLogic);
        }
        cells.resize(count, (fill_tag, fill_bits));
    } else if cells.len() != count {
        // SAFETY: live arena; the failure word is read before the next run.
        unsafe { host(arena) }.flat_failure = Some((count, cells.len()));
        return 0;
    }
    let alloc = unsafe { allocator(arena) };
    let mut stored = Cells::new(kind, alloc, count);
    for cell in cells {
        match Tensor::store_cell(kind, cell) {
            Ok(bits) => {
                let bits = if let Some(packed_fmt) = packed_float_fmt {
                    crate::param_float::round(f64::from_bits(bits), packed_fmt).to_bits()
                } else {
                    bits
                };
                stored.push(bits);
            }
            Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
        }
    }
    let tensor = Tensor::contiguous(alloc, collect(alloc, shape), stored, None);
    // SAFETY: live arena; the flat list's handle, when it is a tensor cell, is kept.
    unsafe { register(arena, tensor, &[]) }
}

/// The message of the latest flat-list count mismatch, as the interpreter words it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_flat_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let (expected, actual) = unsafe { host(arena) }.flat_failure.unwrap_or_default();
    let text = trap_text::tensor_conversion_element_count(expected, actual);
    text_new(arena, text.as_bytes()) as i64
}

/// Decode a byte list into a dense tensor. A byte count that is not the
/// shape's element count times the element width returns the zero handle,
/// which generated code routes as the conversion's recoverable failure.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live list handles for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let cells = unsafe { cells_of(bytes) };
    let mut image = Vec::with_capacity(cells.len());
    for (_, bits) in cells {
        match u8::try_from(bits) {
            Ok(byte) => image.push(byte),
            Err(_) => exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic),
        }
    }
    // SAFETY: live arena for the call.
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| image[index],
            shape,
            kind,
            None,
            flags,
        )
    }
}

/// Decode a checked byte-view window into a dense tensor; the view-source twin
/// of [`__faber_clif_v1_tensor_from_bytes`]. `size` is the view type's static
/// length, so the decode reads the declared window and never an owned list.
///
/// # Safety
///
/// `view` must be live, `size` its static length, and `shape` a live runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_tensor(
    arena: *const Arena,
    view: *const crate::list::ByteView,
    size: i64,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    let Ok(size) = usize::try_from(size) else {
        return 0;
    };
    // The view's declared window must be exactly the tensor image: a longer window must not
    // silently drop its trailing bytes, which is what the Rust path's equality check refuses.
    if count.checked_mul(dense_element_width(kind)) != Some(size) {
        return 0;
    }
    let image = unsafe { &*view }.view();
    if image.len() != size {
        return 0;
    }
    // SAFETY: live arena for the call.
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| {
                image
                    .get(index as i64)
                    .unwrap_or_else(|| crate::exact_trap("invalid byte view index"))
                    as u8
            },
            shape,
            kind,
            None,
            flags,
        )
    }
}

/// Decode the visible image of an immutable byte-list carrier without copying it.
///
/// # Safety
/// `kind` and `handle` identify a live immutable byte-list backing; `shape` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_tensor(
    arena: *const Arena,
    carrier_kind: i64,
    handle: *const u8,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let carrier = crate::list::ByteListCarrier {
        kind: carrier_kind,
        handle,
    };
    let Some(image) = (unsafe { carrier.view() }) else {
        crate::exact_trap("invalid byte-list carrier");
    };
    let encoded_kind = kind;
    let kind = kind_from_code(kind);
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    if count.checked_mul(encoded_element_width(Some(encoded_kind), kind)) != Some(image.len()) {
        return 0;
    }
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| {
                image
                    .get(index as i64)
                    .unwrap_or_else(|| crate::exact_trap("invalid byte-list index"))
                    as u8
            },
            shape,
            kind,
            Some(encoded_kind),
            flags,
        )
    }
}

/// The storage width in bytes of one dense element kind.
fn dense_element_width(kind: DenseKind) -> usize {
    match kind {
        DenseKind::F32 | DenseKind::I32 | DenseKind::U32 => 4,
        DenseKind::F64
        | DenseKind::I64
        | DenseKind::U64
        | DenseKind::Text
        | DenseKind::Opt
        | DenseKind::Cf32
        | DenseKind::Cf64 => 8,
        DenseKind::U8 | DenseKind::Bool => 1,
    }
}

/// The encoded width can be narrower than the tensor's dense backing.
fn encoded_element_width(code: Option<i64>, kind: DenseKind) -> usize {
    match code {
        Some(10) => 1,
        Some(8 | 11 | 12 | 15) => 2,
        _ => dense_element_width(kind),
    }
}

/// Decode one byte image into a dense tensor of one shape; the shared core of
/// the byte-list and byte-view entries.
///
/// # Safety
///
/// `arena` is a live arena for the call.
unsafe fn tensor_from_image(
    arena: *const Arena,
    image_len: usize,
    image_at: impl Fn(usize) -> u8,
    shape: Vec<i64>,
    kind: DenseKind,
    encoded_kind: Option<i64>,
    flags: i32,
) -> i64 {
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    let width = encoded_element_width(encoded_kind, kind);
    if count > image_len / width {
        return 0;
    }
    let big_endian = flags & 1 != 0;
    let mut typed = Cells::new(kind, unsafe { allocator(arena) }, count);
    for index in 0..count {
        let start = index * width;
        let mut word: u64 = 0;
        for byte in 0..width {
            let position = if big_endian { width - 1 - byte } else { byte };
            word |= u64::from(image_at(start + position)) << (8 * byte);
        }
        if kind == DenseKind::Bool && word > 1 {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            );
        }
        let word = match encoded_kind {
            Some(8) => crate::numeric::bf16_pattern_to_carrier_bits(word as u16),
            Some(15) => crate::numeric::f16_pattern_to_carrier_bits(word as u16),
            Some(10) => (word as u8 as i8 as i64) as u64,
            Some(11) => (word as u16 as i16 as i64) as u64,
            _ => word,
        };
        typed.push(word);
    }
    // SAFETY: live arena for the call.
    let alloc = unsafe { allocator(arena) };
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, collect(alloc, shape), typed, None),
            &[],
        )
    }
}

/// Lift op codes: elementwise add, subtract, multiply.
const LIFT_ADD: i64 = 0;
const LIFT_SUB: i64 = 1;
const LIFT_MUL: i64 = 2;
const LIFT_DIV: i64 = 3;

/// One lift operand as the run sees it: a scalar in a domain, or a live tensor's
/// cells borrowed in place.
enum Series<'a> {
    /// A binary64 scalar, repeated across the result shape.
    Float(f64),
    /// An integer scalar, repeated; it converts by value in the float domain.
    Int(i128),
    /// A registered tensor, borrowed for the operation.
    Tensor(&'a Tensor, Ref<'a, Cells>),
    /// A registered packed integer tensor, borrowed for the operation.
    Packed(&'a PackedTensor),
}

impl Series<'_> {
    /// Whether the operand carries float values, which selects the domain.
    fn is_float(&self) -> bool {
        match self {
            Self::Float(_) => true,
            Self::Int(_) | Self::Packed(_) => false,
            Self::Tensor(_, cells) => DenseKind::is_float(cells.kind()),
        }
    }

    fn shape(&self) -> Option<&[i64]> {
        match self {
            Self::Float(_) | Self::Int(_) => None,
            Self::Tensor(tensor, _) => Some(&tensor.shape[..]),
            Self::Packed(tensor) => Some(&tensor.shape[..]),
        }
    }
}

impl Read<f64> for &PackedTensor {
    #[inline]
    fn read(&self, index: usize) -> f64 {
        let value = self
            .get(index)
            .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
        value as f64
    }
}

impl Read<i128> for &PackedTensor {
    #[inline]
    fn read(&self, index: usize) -> i128 {
        let value = self
            .get(index)
            .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
        i128::from(value)
    }
}

/// Strided logical reader over a borrowed typed slice.
#[derive(Clone, Copy)]
struct StridedSlice<'a, T> {
    data: &'a [T],
    shape: &'a [i64],
    strides: &'a [isize],
    offset: isize,
}

impl<T> StridedSlice<'_, T> {
    #[inline]
    fn physical(&self, mut logical: usize) -> usize {
        let mut physical = self.offset;
        for axis in (0..self.shape.len()).rev() {
            let dim = self.shape[axis] as usize;
            let coord = (logical % dim) as isize;
            logical /= dim;
            physical += coord * self.strides[axis];
        }
        physical as usize
    }
}

/// Contiguous or strided reader over a typed backing slice.
#[derive(Clone, Copy)]
enum SliceRead<'a, T> {
    Contiguous(&'a [T]),
    Strided(StridedSlice<'a, T>),
}

impl<'a, T> SliceRead<'a, T> {
    fn from_tensor(tensor: &'a Tensor, data: &'a [T]) -> Self {
        if tensor.is_contiguous() {
            Self::Contiguous(data)
        } else {
            Self::Strided(StridedSlice {
                data,
                shape: &tensor.shape,
                strides: &tensor.strides,
                offset: tensor.offset,
            })
        }
    }
}

impl<T> Read<f64> for SliceRead<'_, T>
where
    [T]: Read<f64>,
{
    #[inline]
    fn read(&self, index: usize) -> f64 {
        match self {
            Self::Contiguous(data) => data.read(index),
            Self::Strided(strided) => strided.data.read(strided.physical(index)),
        }
    }
}

impl<T> Read<i128> for SliceRead<'_, T>
where
    [T]: Read<i128>,
{
    #[inline]
    fn read(&self, index: usize) -> i128 {
        match self {
            Self::Contiguous(data) => data.read(index),
            Self::Strided(strided) => strided.data.read(strided.physical(index)),
        }
    }
}

/// Read one operand cell in a domain. A broadcast scalar ignores the index; a
/// typed slice reads its stored width and widens by value, so no operand copy
/// stands between the registry's storage and the loop.
trait Read<T> {
    fn read(&self, index: usize) -> T;
}

/// A broadcast scalar, repeated at every index.
#[derive(Clone, Copy)]
struct Repeated<T>(T);

impl Read<f64> for Repeated<f64> {
    fn read(&self, _index: usize) -> f64 {
        self.0
    }
}

impl Read<f64> for Repeated<i128> {
    fn read(&self, _index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self.0 as f64;
        widened
    }
}

impl Read<i128> for Repeated<i128> {
    fn read(&self, _index: usize) -> i128 {
        self.0
    }
}

impl Read<f64> for [f32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [f64] {
    fn read(&self, index: usize) -> f64 {
        self[index]
    }
}

impl Read<f64> for [i32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [i64] {
    fn read(&self, index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self[index] as f64;
        widened
    }
}

impl Read<f64> for [u8] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [u32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [u64] {
    fn read(&self, index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self[index] as f64;
        widened
    }
}

impl Read<i128> for [i32] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [i64] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u8] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u32] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u64] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<u128> for [u64] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

impl Read<u128> for [i64] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index] as u64)
    }
}

impl Read<u128> for [i32] {
    fn read(&self, index: usize) -> u128 {
        u128::from(u64::from(self[index] as u32))
    }
}

impl Read<u128> for [u32] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

impl Read<u128> for [u8] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

/// Store one lifted float under a result kind's width; binary32 rounds once here.
trait StoreFloat {
    fn store_float(&mut self, value: f64);
}

impl StoreFloat for f32 {
    fn store_float(&mut self, value: f64) {
        *self = value as f32;
    }
}

impl StoreFloat for f64 {
    fn store_float(&mut self, value: f64) {
        *self = value;
    }
}

/// Round a lift operand to its binary32 element width and widen it back to the
/// binary64 carrier, so the operation sees the interpreter's operand value.
fn round_binary32_operand(value: f64) -> f64 {
    f64::from(value as f32)
}

/// Store one exact integer under a result kind's width; the store is where a
/// width applies, as the replaced cell store narrowed a finished element.
trait StoreInt {
    fn store_int(&mut self, value: i128);
}

impl StoreInt for i64 {
    fn store_int(&mut self, value: i128) {
        *self = value as i64;
    }
}

impl StoreInt for u64 {
    fn store_int(&mut self, value: i128) {
        *self = u64::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for i32 {
    fn store_int(&mut self, value: i128) {
        *self = i32::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for u32 {
    fn store_int(&mut self, value: i128) {
        *self = u32::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for u8 {
    fn store_int(&mut self, value: i128) {
        *self = u8::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

/// Read one lift operand cell of a scalar or tensor operand.
///
/// # Safety
///
/// A tensor tag names a live registry tensor for the call.
unsafe fn series(host: &TensorHost, tag: i32, bits: i64) -> Series<'_> {
    match tag {
        TAG_TENSOR => match host.slot(bits) {
            TensorSlot::Dense(tensor) => Series::Tensor(tensor, tensor.cells.borrow()),
            TensorSlot::Packed(tensor) => Series::Packed(tensor),
        },
        TAG_FLOAT | TAG_FLOAT32 => Series::Float(f64::from_bits(bits as u64)),
        TAG_INT => Series::Int(i128::from(bits)),
        TAG_U64 => Series::Int(i128::from(bits.cast_unsigned())),
        _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
    }
}

/// Lift two float-domain operand series into the output cells in one loop.
fn lift_into<L, R, O>(left: &L, right: &R, out: &mut [O], operator: fn(f64, f64) -> f64)
where
    L: Read<f64> + ?Sized,
    R: Read<f64> + ?Sized,
    O: StoreFloat,
{
    for (index, cell) in out.iter_mut().enumerate() {
        cell.store_float(operator(left.read(index), right.read(index)));
    }
}

/// Lift two integer-domain operand series into the output cells in one loop.
fn lift_into_ints<L, R, O>(
    left: &L,
    right: &R,
    out: &mut [O],
    operator: fn(i128, i128) -> Option<i128>,
) where
    L: Read<i128> + ?Sized,
    R: Read<i128> + ?Sized,
    O: StoreInt,
{
    for (index, cell) in out.iter_mut().enumerate() {
        let product = operator(left.read(index), right.read(index));
        let value = product.unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
        cell.store_int(value);
    }
}

/// Apply one operator over a float-domain operand pair, choosing each operand's
/// typed slice once per call.
fn lift_float_series<O: StoreFloat>(
    left: &Series<'_>,
    right: &Series<'_>,
    out: &mut [O],
    operator: fn(f64, f64) -> f64,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                Series::Float(value) => lift_into($left, &Repeated(*value), out, operator),
                Series::Int(value) => lift_into($left, &Repeated(*value), out, operator),
                Series::Packed(tensor) => lift_into($left, tensor, out, operator),
                Series::Tensor(tensor, cells) => match cells.view() {
                    CellsView::F32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::F64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U8(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::Bool => {
                        exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                    }
                },
            }
        };
    }
    match left {
        Series::Float(value) => against_right!(&Repeated(*value)),
        Series::Int(value) => against_right!(&Repeated(*value)),
        Series::Packed(tensor) => against_right!(tensor),
        Series::Tensor(tensor, cells) => match cells.view() {
            CellsView::F32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::Bool => {
                exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
            }
        },
    }
}

/// Apply one of the exact integer operators over an integer-domain pair; a float
/// operand ends the run, as the integer domain was chosen and a float arrived.
fn lift_int_series<O: StoreInt>(
    left: &Series<'_>,
    right: &Series<'_>,
    out: &mut [O],
    operator: fn(i128, i128) -> Option<i128>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                Series::Float(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
                Series::Int(value) => lift_into_ints($left, &Repeated(*value), out, operator),
                Series::Packed(tensor) => lift_into_ints($left, tensor, out, operator),
                Series::Tensor(tensor, cells) => match cells.view() {
                    CellsView::I32(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I64(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U8(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U32(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U64(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => {
                        exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                    }
                },
            }
        };
    }
    match left {
        Series::Float(_) => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        Series::Int(value) => against_right!(&Repeated(*value)),
        Series::Packed(tensor) => against_right!(tensor),
        Series::Tensor(tensor, cells) => match cells.view() {
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => {
                exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
            }
        },
    }
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar.
///
/// Two tensors must share one shape, as the interpreter's lift requires; a
/// scalar broadcasts over the tensor's shape. Each element follows the scalar
/// operator in the wider domain (float when the result is float or either
/// operand is). A binary32 result rounds every operand to binary32 before the
/// operator, as the interpreter's numeric law does, then stores under the
/// result kind, where the width applies again.
///
/// # Safety
///
/// Operand cells carrying tensor handles name live registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_lift(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    let kind = kind_from_code(kind);
    if !matches!(op, LIFT_ADD | LIFT_SUB | LIFT_MUL | LIFT_DIV)
        || (op == LIFT_DIV && !DenseKind::is_float(kind))
    {
        exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic);
    }
    let alloc = unsafe { allocator(arena) };
    let (shape, cells, roots) = {
        // SAFETY: live arena; operand cells name live tensors for the call.
        let host = unsafe { host(arena) };
        // SAFETY: operand cells name live tensors for the call.
        let left = unsafe { series(host, left_tag, left_bits) };
        let right = unsafe { series(host, right_tag, right_bits) };
        let (shape, roots) = match (left.shape(), right.shape()) {
            (Some(left_shape), Some(right_shape)) => {
                if left_shape != right_shape {
                    exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
                }
                (left_shape, vec![left_bits, right_bits])
            }
            (Some(shape), None) => (shape, vec![left_bits]),
            (None, Some(shape)) => (shape, vec![right_bits]),
            (None, None) => exit_trap(trap_text::TENSOR_LIFT_OPERANDS, TrapKind::ProgramLogic),
        };
        let count = tensor_shape_element_count(shape)
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let shape = collect(alloc, shape.iter().copied());
        let float_domain = DenseKind::is_float(kind) || left.is_float() || right.is_float();
        let mut cells = Cells::filled(kind, alloc, count, 0);
        if float_domain {
            let operator: fn(f64, f64) -> f64 = match op {
                LIFT_ADD => |a, b| a + b,
                LIFT_SUB => |a, b| a - b,
                LIFT_MUL => |a, b| a * b,
                _ => |a, b| a / b,
            };
            // WHY: a binary32 result rounds each operand before the operation,
            // not only the stored result, so a wider scalar cannot carry extra
            // precision into arithmetic the interpreter performs at element width.
            let operator: fn(f64, f64) -> f64 = if kind == DenseKind::F32 {
                match op {
                    LIFT_ADD => |a, b| round_binary32_operand(a) + round_binary32_operand(b),
                    LIFT_SUB => |a, b| round_binary32_operand(a) - round_binary32_operand(b),
                    LIFT_MUL => |a, b| round_binary32_operand(a) * round_binary32_operand(b),
                    _ => |a, b| round_binary32_operand(a) / round_binary32_operand(b),
                }
            } else {
                operator
            };
            match &mut cells {
                Cells::F32(values, _) => {
                    lift_float_series(&left, &right, &mut values[..], operator);
                }
                Cells::F64(values, _) => {
                    lift_float_series(&left, &right, &mut values[..], operator);
                }
                _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
            }
        } else {
            let operator: fn(i128, i128) -> Option<i128> = match op {
                LIFT_ADD => i128::checked_add,
                LIFT_SUB => i128::checked_sub,
                _ => i128::checked_mul,
            };
            match &mut cells {
                Cells::I64(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U64(values) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::I32(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U32(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U8(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
            }
        }
        (shape, cells, roots)
    };
    // SAFETY: live arena; the operand handles are extra roots for the collection.
    unsafe { register(arena, Tensor::contiguous(alloc, shape, cells, None), &roots) }
}

/// Decoded operand for fused whole-tensor comparison reduction.
enum CompareOperand<'a> {
    Tensor(&'a Tensor, Ref<'a, Cells>),
    Float(f64),
    Int(i128),
}

/// Decode one operand cell for fused shaped comparison, preserving unsigned 64-bit values.
///
/// # Safety
///
/// A `TAG_TENSOR` cell must name a live registry tensor in `host`.
unsafe fn compare_operand(host: &TensorHost, tag: i32, bits: i64) -> CompareOperand<'_> {
    match tag {
        TAG_TENSOR => {
            let tensor = host.get(bits);
            CompareOperand::Tensor(tensor, tensor.cells.borrow())
        }
        TAG_FLOAT | TAG_FLOAT32 => CompareOperand::Float(f64::from_bits(bits.cast_unsigned())),
        TAG_INT => CompareOperand::Int(i128::from(bits)),
        TAG_U64 => CompareOperand::Int(i128::from(bits.cast_unsigned())),
        _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
    }
}

fn compare_ordered<T: PartialOrd>(op: i64, a: T, b: T) -> bool {
    match op {
        0 => a < b,
        1 => a <= b,
        2 => a > b,
        3 => a >= b,
        _ => exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic),
    }
}

fn compare_float_all<L: Read<f64> + ?Sized, R: Read<f64> + ?Sized>(
    op: i64,
    left: &L,
    right: &R,
    count: usize,
) -> bool {
    for index in 0..count {
        if !compare_ordered(op, left.read(index), right.read(index)) {
            return false;
        }
    }
    true
}

fn compare_int_all<L: Read<i128> + ?Sized, R: Read<i128> + ?Sized>(
    op: i64,
    left: &L,
    right: &R,
    count: usize,
) -> bool {
    for index in 0..count {
        if !compare_ordered(op, left.read(index), right.read(index)) {
            return false;
        }
    }
    true
}

fn compare_float_operands(
    op: i64,
    left: &CompareOperand<'_>,
    right: &CompareOperand<'_>,
    count: usize,
) -> bool {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CompareOperand::Float(value) => {
                    compare_float_all(op, $left, &Repeated(*value), count)
                }
                CompareOperand::Tensor(tensor, cells) => match cells.view() {
                    CellsView::F32(values) => {
                        compare_float_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::F64(values) => {
                        compare_float_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                },
                CompareOperand::Int(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
            }
        };
    }
    match left {
        CompareOperand::Float(value) => against_right!(&Repeated(*value)),
        CompareOperand::Tensor(tensor, cells) => match cells.view() {
            CellsView::F32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        },
        CompareOperand::Int(_) => {
            exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
        }
    }
}

fn compare_int_operands(
    op: i64,
    left: &CompareOperand<'_>,
    right: &CompareOperand<'_>,
    count: usize,
) -> bool {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CompareOperand::Int(value) => compare_int_all(op, $left, &Repeated(*value), count),
                CompareOperand::Tensor(tensor, cells) => match cells.view() {
                    CellsView::I32(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::I64(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U8(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U32(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U64(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                },
                CompareOperand::Float(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
            }
        };
    }
    match left {
        CompareOperand::Int(value) => against_right!(&Repeated(*value)),
        CompareOperand::Tensor(tensor, cells) => match cells.view() {
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        },
        CompareOperand::Float(_) => {
            exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
        }
    }
}

/// Fused whole-tensor comparison reduction returning `1` when every element satisfies
/// `op_code` (`0`: `<`, `1`: `<=`, `2`: `>`, `3`: `>=`), or `0` otherwise.
///
/// Short-circuits on the first failing element without allocating any mask buffer.
/// Empty shapes evaluate vacuously to `1`; any float `NaN` evaluates to `0`.
///
/// # Safety
///
/// `arena` is the run's live root arena; any `TAG_TENSOR` cell names a live tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shaped_compare(
    arena: *const Arena,
    op_code: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
) -> i8 {
    if !(0..=3).contains(&op_code) {
        exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic);
    }
    // SAFETY: live arena; operand cells name live tensors for the call.
    let host = unsafe { host(arena) };
    // SAFETY: operand cells name live tensors for the call.
    let left = unsafe { compare_operand(host, left_tag, left_bits) };
    // SAFETY: operand cells name live tensors for the call.
    let right = unsafe { compare_operand(host, right_tag, right_bits) };
    let (shape, is_float) = match (&left, &right) {
        (CompareOperand::Tensor(l, lc), CompareOperand::Tensor(r, _)) => {
            if l.shape != r.shape {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            let float = matches!(lc.view(), CellsView::F32(_) | CellsView::F64(_));
            (&l.shape[..], float)
        }
        (CompareOperand::Tensor(t, tc), other) | (other, CompareOperand::Tensor(t, tc)) => {
            let float = matches!(tc.view(), CellsView::F32(_) | CellsView::F64(_))
                || matches!(other, CompareOperand::Float(_));
            (&t.shape[..], float)
        }
        _ => exit_trap(trap_text::TENSOR_LIFT_OPERANDS, TrapKind::ProgramLogic),
    };
    let count = tensor_shape_element_count(shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    let verdict = if is_float {
        compare_float_operands(op_code, &left, &right, count)
    } else {
        compare_int_operands(op_code, &left, &right, count)
    };
    i8::from(verdict)
}

/// Multiply a rank-two tensor by a rank-two tensor or a vector, in the
/// interpreter's accumulation order: for every output cell its contracted terms
/// are added ascending in `k`.
///
/// # Safety
///
/// Both handles name live registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_matmul(
    arena: *const Arena,
    left: i64,
    right: i64,
    kind: i64,
) -> i64 {
    // WHY: the narrow widths arrive under their own checked bridge codes with
    // widened `i64` backing; the backing kind computes, the declared width
    // stores, so each finished cell is checked where it lands.
    let narrow = narrow_store(kind);
    let kind = if narrow.is_some() {
        DenseKind::I64
    } else {
        kind_from_code(kind)
    };
    let alloc = unsafe { allocator(arena) };
    let (shape, cells) = {
        // SAFETY: live arena; both handles name registry tensors.
        let host = unsafe { host(arena) };
        let left_tensor = host.get(left);
        let right_tensor = host.get(right);
        let left_shape = &left_tensor.shape[..];
        let right_shape = &right_tensor.shape[..];
        // The interpreter's batched rules: rank-two-to-four operands whose batch
        // axes share the shorter prefix (a vector only beside rank two), and
        // agreeing contracted extents.
        if !(2..=4).contains(&left_shape.len()) {
            exit_trap(ERR_MATMUL_RECEIVER_RANK, TrapKind::ProgramLogic);
        }
        let vector_rhs = right_shape.len() == 1 && left_shape.len() == 2;
        if !vector_rhs && !(2..=4).contains(&right_shape.len()) {
            exit_trap(ERR_MATMUL_ARGUMENT_RANK, TrapKind::ProgramLogic);
        }
        let left_batch = &left_shape[..left_shape.len() - 2];
        let right_batch: &[i64] = if vector_rhs {
            &[]
        } else {
            &right_shape[..right_shape.len() - 2]
        };
        let shared = left_batch.len().min(right_batch.len());
        if left_batch[..shared] != right_batch[..shared] {
            exit_trap(ERR_MATMUL_BATCH_DIMENSION, TrapKind::ProgramLogic);
        }
        let rows = left_shape[left_shape.len() - 2];
        let inner = left_shape[left_shape.len() - 1];
        let inner_right = if vector_rhs {
            right_shape[0]
        } else {
            right_shape[right_shape.len() - 2]
        };
        if inner != inner_right {
            exit_trap(ERR_MATMUL_INNER_DIMENSION, TrapKind::ProgramLogic);
        }
        let columns = if vector_rhs {
            1
        } else {
            right_shape[right_shape.len() - 1]
        };
        let matrices = if left_batch.len() >= right_batch.len() {
            left_batch
        } else {
            right_batch
        }
        .iter()
        .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        // The shorter batch prefix is shared and its matrices broadcast across the
        // longer operand's remaining trailing axes: one right matrix serves a block of
        // `trailing_repeat` left batches, and one left matrix serves a block of
        // `leading_repeat` right batches.
        let trailing_repeat = left_batch[shared..]
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let leading_repeat = right_batch[shared..]
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let (rows, inner, columns) = (rows.max(0), inner.max(0), columns.max(0));
        let plan = BatchPlan {
            trailing_repeat,
            leading_repeat,
            rows,
            inner,
            columns,
            vector_rhs,
            left: MatrixLayout::for_matrix(left_tensor),
            right: if vector_rhs {
                MatrixLayout::for_vector(right_tensor)
            } else {
                MatrixLayout::for_matrix(right_tensor)
            },
        };
        let total = rows
            .checked_mul(columns)
            .and_then(|cells| cells.checked_mul(matrices))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let mut cells = Cells::filled(kind, alloc, total as usize, 0);
        let left_cells = left_tensor.cells.borrow();
        let right_cells = right_tensor.cells.borrow();
        let left_kind = left_cells.kind();
        let right_kind = right_cells.kind();
        if DenseKind::is_float(kind) {
            match &mut cells {
                Cells::F32(values, _) => matmul_float_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::F64(values, _) => matmul_float_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        } else if kind == DenseKind::U64
            || (left_kind == DenseKind::U64 && right_kind == DenseKind::U64)
        {
            match &mut cells {
                Cells::U64(values) => matmul_unsigned_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        } else if left_kind.is_float()
            || right_kind.is_float()
            || left_kind == DenseKind::U64
            || right_kind == DenseKind::U64
        {
            // A float operand beside an integer one, or one unsigned operand
            // beside a signed one, has no single domain to multiply in.
            exit_trap(
                trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                TrapKind::ProgramLogic,
            )
        } else {
            match &mut cells {
                Cells::I64(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::I32(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::U32(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::U8(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        }
        let result_batch = if left_batch.len() >= right_batch.len() {
            left_batch
        } else {
            right_batch
        };
        let mut shape = collect(alloc, result_batch.iter().copied());
        if vector_rhs {
            shape.push(rows);
        } else {
            shape.push(rows);
            shape.push(columns);
        }
        (shape, cells)
    };
    if let Some(narrow) = narrow {
        // EDGE: the exact dot is checked only at its store, never per partial, so
        // an intermediate past the width stays exact until the finished cell lands.
        let Cells::I64(values, _) = &cells else {
            exit_trap(
                trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                TrapKind::ProgramLogic,
            );
        };
        for &cell in values.iter() {
            let value = i128::from(cell);
            if !(narrow.low..=narrow.high).contains(&value) {
                exit_trap(
                    &trap_text::tensor_element_does_not_fit(value, narrow.name),
                    TrapKind::ProgramLogic,
                );
            }
        }
    }
    // SAFETY: live arena; the operand handles are extra roots for the collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, shape, cells, None),
            &[left, right],
        )
    }
}

/// One dense tensor's cells borrowed at the width its kind stores.
enum CellsView<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    Bool,
}

/// Strided layout of one matmul operand: batch axes plus the trailing matrix/vector strides.
struct MatrixLayout<'a> {
    batch_shape: &'a [i64],
    batch_strides: &'a [isize],
    offset: isize,
    row_stride: isize,
    col_stride: isize,
}

impl<'a> MatrixLayout<'a> {
    fn for_matrix(tensor: &'a Tensor) -> Self {
        let rank = tensor.shape.len();
        Self {
            batch_shape: &tensor.shape[..rank - 2],
            batch_strides: &tensor.strides[..rank - 2],
            offset: tensor.offset,
            row_stride: tensor.strides[rank - 2],
            col_stride: tensor.strides[rank - 1],
        }
    }

    fn for_vector(tensor: &'a Tensor) -> Self {
        Self {
            batch_shape: &[],
            batch_strides: &[],
            offset: tensor.offset,
            row_stride: tensor.strides[0],
            col_stride: 0,
        }
    }

    fn slice<'b, T>(
        &self,
        data: &'b [T],
        mut batch_index: usize,
        rows: usize,
        cols: usize,
    ) -> MatrixSlice<'b, T> {
        let mut base = self.offset;
        for axis in (0..self.batch_shape.len()).rev() {
            let extent = self.batch_shape[axis] as usize;
            let coord = (batch_index % extent) as isize;
            batch_index /= extent;
            base += coord * self.batch_strides[axis];
        }
        if !matrix_bounds_fit(
            data.len(),
            base,
            rows,
            self.row_stride,
            cols,
            self.col_stride,
        ) {
            exit_trap(ERR_MATMUL_INNER_DIMENSION, TrapKind::ProgramLogic);
        }
        MatrixSlice {
            data,
            base,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }
}

/// One strided 2D matrix (or 1D vector) slice into a backing typed buffer.
struct MatrixSlice<'a, T> {
    data: &'a [T],
    base: isize,
    row_stride: isize,
    col_stride: isize,
}

impl<'a, T> MatrixSlice<'a, T> {
    #[cfg(test)]
    fn contiguous(data: &'a [T], cols: usize) -> Self {
        Self {
            data,
            base: 0,
            row_stride: cols as isize,
            col_stride: 1,
        }
    }

    #[inline]
    fn at(&self, row: usize, col: usize) -> usize {
        (self.base + row as isize * self.row_stride + col as isize * self.col_stride) as usize
    }

    #[inline]
    fn at_vec(&self, step: usize) -> usize {
        (self.base + step as isize * self.row_stride) as usize
    }
}

fn matrix_bounds_fit(
    data_len: usize,
    base: isize,
    rows: usize,
    row_stride: isize,
    cols: usize,
    col_stride: isize,
) -> bool {
    if rows == 0 || cols == 0 {
        return true;
    }
    let Some(row_span) = (rows as isize - 1).checked_mul(row_stride) else {
        return false;
    };
    let Some(col_span) = (cols as isize - 1).checked_mul(col_stride) else {
        return false;
    };
    let mut low = base;
    let mut high = base;
    for span in [row_span, col_span] {
        if span < 0 {
            let Some(next) = low.checked_add(span) else {
                return false;
            };
            low = next;
        } else {
            let Some(next) = high.checked_add(span) else {
                return false;
            };
            high = next;
        }
    }
    low >= 0 && usize::try_from(high).is_ok_and(|high| high < data_len)
}

/// The batch geometry one product runs over: the matrix count, how the right
/// operand's matrices broadcast across the left's trailing batch axes, the
/// matrix extents, and each operand's strided layout.
struct BatchPlan<'a> {
    /// Left batches served by one right matrix.
    trailing_repeat: i64,
    /// Right batches served by one left matrix.
    leading_repeat: i64,
    /// Receiver rows.
    rows: i64,
    /// Contracted extent.
    inner: i64,
    /// Argument columns.
    columns: i64,
    /// A vector argument contributes one column.
    vector_rhs: bool,
    /// Strided left operand layout.
    left: MatrixLayout<'a>,
    /// Strided right operand layout.
    right: MatrixLayout<'a>,
}

/// Both operands' borrowed strided slices for one batch matrix, with per-matrix bound checks.
fn batch_slices<'a, L, R>(
    left: &'a [L],
    right: &'a [R],
    plan: &BatchPlan<'_>,
    matrix: usize,
) -> (MatrixSlice<'a, L>, MatrixSlice<'a, R>) {
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let right_matrix = matrix / plan.trailing_repeat.max(1) as usize;
    let left_matrix = matrix / plan.leading_repeat.max(1) as usize;
    let left_slice = plan.left.slice(left, left_matrix, rows, inner);
    let right_slice = if plan.vector_rhs {
        plan.right.slice(right, right_matrix, inner, 1)
    } else {
        plan.right.slice(right, right_matrix, inner, columns)
    };
    (left_slice, right_slice)
}

/// Run one float product over each batch, writing that batch's chunk of the
/// single output buffer.
fn batched_float<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_float_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_float_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run one signed product over each batch, writing that batch's chunk.
fn batched_signed<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_signed_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_signed_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run one unsigned product over each batch, writing that batch's chunk.
fn batched_unsigned<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_unsigned_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_unsigned_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run a float product over the operands' stored widths and the output kind,
/// choosing each typed slice once per call.
fn matmul_float_series<O: StoreFloat>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::F32(values) => batched_float($left, values, out, plan),
                CellsView::F64(values) => batched_float($left, values, out, plan),
                CellsView::I32(values) => batched_float($left, values, out, plan),
                CellsView::I64(values) => batched_float($left, values, out, plan),
                CellsView::U8(values) => batched_float($left, values, out, plan),
                CellsView::U32(values) => batched_float($left, values, out, plan),
                CellsView::U64(values) => batched_float($left, values, out, plan),
                CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::F32(values) => against_right!(values),
        CellsView::F64(values) => against_right!(values),
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Run a signed product over the operands' stored widths.
fn matmul_signed_series<O: StoreInt>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::I32(values) => batched_signed($left, values, out, plan),
                CellsView::I64(values) => batched_signed($left, values, out, plan),
                CellsView::U8(values) => batched_signed($left, values, out, plan),
                CellsView::U32(values) => batched_signed($left, values, out, plan),
                CellsView::U64(values) => batched_signed($left, values, out, plan),
                CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Run an unsigned product over the operands' stored widths.
fn matmul_unsigned_series<O: StoreInt>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::I32(values) => batched_unsigned($left, values, out, plan),
                CellsView::I64(values) => batched_unsigned($left, values, out, plan),
                CellsView::U8(values) => batched_unsigned($left, values, out, plan),
                CellsView::U32(values) => batched_unsigned($left, values, out, plan),
                CellsView::U64(values) => batched_unsigned($left, values, out, plan),
                CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Row and column block width: one block of finished output cells at a time
/// while its rows' and columns' terms stream past.
const MATMUL_TILE: usize = 64;

/// Float matrix product: for every output cell its terms are added ascending in
/// `k` as `acc += a * b` (no fused multiply-add, no reassociation), and a
/// binary32 result rounds once at its store.
fn matmul_float_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_f64; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        acc[slot] += a * right.data.read(right.at(step, column));
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    out[row * columns + column].store_float(acc[slot]);
                }
            }
        }
    }
}

/// Float matrix-vector product, ascending in `k` with no column loop.
fn matmul_float_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    for row in 0..rows {
        let mut acc = 0.0_f64;
        for step in 0..inner {
            acc += left.data.read(left.at(row, step)) * right.data.read(right.at_vec(step));
        }
        out[row].store_float(acc);
    }
}

/// Check one signed partial against the 64-bit intermediate range (ruling 17).
fn checked_signed_partial(acc: i128, product: i128) -> i128 {
    let next = acc
        .checked_add(product)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    if !(i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&next) {
        exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
    }
    next
}

/// One exact signed product term, checked in the 128-bit intermediate.
fn checked_signed_product(a: i128, b: i128) -> i128 {
    a.checked_mul(b)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
}

/// Check one unsigned partial against the `u64` range.
fn checked_unsigned_partial(acc: u128, product: u128) -> u128 {
    let next = acc
        .checked_add(product)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    if next > u128::from(u64::MAX) {
        exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
    }
    next
}

/// One exact unsigned product term, checked in the 128-bit intermediate.
fn checked_unsigned_product(a: u128, b: u128) -> u128 {
    a.checked_mul(b)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
}

/// Signed exact matrix product; every partial checks the 64-bit intermediate
/// range before the finished cell's store applies the result width.
fn matmul_signed_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_i128; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        let product =
                            checked_signed_product(a, right.data.read(right.at(step, column)));
                        acc[slot] = checked_signed_partial(acc[slot], product);
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    out[row * columns + column].store_int(acc[slot]);
                }
            }
        }
    }
}

/// Signed exact matrix-vector product with no column loop.
fn matmul_signed_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    for row in 0..rows {
        let mut acc = 0_i128;
        for step in 0..inner {
            let product = checked_signed_product(
                left.data.read(left.at(row, step)),
                right.data.read(right.at_vec(step)),
            );
            acc = checked_signed_partial(acc, product);
        }
        out[row].store_int(acc);
    }
}

/// Unsigned exact matrix product over the `u64` range.
fn matmul_unsigned_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_u128; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        let product =
                            checked_unsigned_product(a, right.data.read(right.at(step, column)));
                        acc[slot] = checked_unsigned_partial(acc[slot], product);
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    store_unsigned(out, row * columns + column, acc[slot]);
                }
            }
        }
    }
}

/// Unsigned exact matrix-vector product with no column loop.
fn matmul_unsigned_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    for row in 0..rows {
        let mut acc = 0_u128;
        for step in 0..inner {
            let product = checked_unsigned_product(
                left.data.read(left.at(row, step)),
                right.data.read(right.at_vec(step)),
            );
            acc = checked_unsigned_partial(acc, product);
        }
        store_unsigned(out, row, acc);
    }
}

/// Store one finished unsigned cell, which the `u64` bound keeps inside `i128`.
fn store_unsigned<O: StoreInt>(out: &mut [O], index: usize, value: u128) {
    let value = i128::try_from(value)
        .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    out[index].store_int(value);
}

/// Create a vector-element tensor by repeating one fill vector: every logical
/// cell is an independent copy of the fill lane cells, as the interpreter's
/// boxed construction does. Lane tensors serve creation, shape, the coordinate
/// read/write of one lane vector and flatten; the dense arithmetic traps by name.
///
/// # Safety
///
/// `fill` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_create_lanes(
    arena: *const Arena,
    fill: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    let _ = kind_from_code(lane_kind);
    let Ok(lanes) = usize::try_from(lanes) else {
        exit_trap(
            trap_text::clif::TENSOR_LANES_UNDERFLOW,
            TrapKind::ProgramLogic,
        )
    };
    // SAFETY: live list handles for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    // SAFETY: live list handle for the call.
    let lane_cells = unsafe { cells_of(fill) };
    if lane_cells.len() != lanes {
        exit_trap(
            trap_text::clif::TENSOR_CREATE_LANE_COUNT,
            TrapKind::ProgramLogic,
        );
    }
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    let alloc = unsafe { allocator(arena) };
    let lane_cells = collect(alloc, lane_cells);
    let mut lane_storage = RegionVec::with_capacity_in(count, alloc);
    lane_storage.resize_with(count, || clone_copy(&lane_cells));
    let tensor = Tensor::contiguous(
        alloc,
        collect(alloc, shape),
        Cells::new(DenseKind::F64, alloc, 0),
        Some(lane_storage),
    );
    // SAFETY: live arena for the call.
    unsafe { register(arena, tensor, &[]) }
}

/// One decoded shape expression, the descriptor subset the encoder emits.
enum ShapeExpr {
    Literal(u64),
    ScalarArgument(u32),
    TensorAxis {
        argument: u32,
        axis: u32,
    },
    Product(Vec<ShapeExpr>),
    Affine {
        base: Box<ShapeExpr>,
        offset: i128,
    },
    Divide {
        numerator: Box<ShapeExpr>,
        divisor: u64,
    },
}

/// Read four little-endian bytes, or end the run on a short descriptor.
fn u32_at(bytes: &[u8], at: &mut usize) -> u32 {
    let Some(word) = bytes.get(*at..*at + 4) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 4;
    u32::from_le_bytes(word.try_into().expect("four bytes"))
}

/// Read eight little-endian bytes, or end the run on a short descriptor.
fn u64_at(bytes: &[u8], at: &mut usize) -> u64 {
    let Some(word) = bytes.get(*at..*at + 8) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 8;
    u64::from_le_bytes(word.try_into().expect("eight bytes"))
}

/// Decode one shape expression from the descriptor encoding of
/// `encode_shape_check`; field-axis expressions have no opcode and never cross.
fn shape_expr(bytes: &[u8], at: &mut usize) -> ShapeExpr {
    let Some(&opcode) = bytes.get(*at) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 1;
    match opcode {
        0 => ShapeExpr::Literal(u64_at(bytes, at)),
        1 => ShapeExpr::ScalarArgument(u32_at(bytes, at)),
        2 => {
            let argument = u32_at(bytes, at);
            let axis = u32_at(bytes, at);
            ShapeExpr::TensorAxis { argument, axis }
        }
        3 => {
            let count = u32_at(bytes, at) as usize;
            let mut factors = Vec::with_capacity(count);
            for _ in 0..count {
                factors.push(shape_expr(bytes, at));
            }
            ShapeExpr::Product(factors)
        }
        4 => {
            let base = shape_expr(bytes, at);
            let mut word = [0u8; 16];
            for byte in &mut word {
                let Some(&next) = bytes.get(*at) else {
                    exit_trap(
                        trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
                        TrapKind::ProgramLogic,
                    )
                };
                *byte = next;
                *at += 1;
            }
            ShapeExpr::Affine {
                base: Box::new(base),
                offset: i128::from_le_bytes(word),
            }
        }
        5 => {
            let numerator = shape_expr(bytes, at);
            ShapeExpr::Divide {
                numerator: Box::new(numerator),
                divisor: u64_at(bytes, at),
            }
        }
        _ => exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        ),
    }
}

/// One shape argument: a scalar cell, a registry tensor handle, an absent optional (`none`),
/// or an unreadable cell whose reads fail by name.
enum ShapeArgument {
    Scalar(i64),
    Tensor(i64),
    None,
    Unreadable,
}

/// Decode one tagged shape argument cell, unwrapping a present optional wrapper when needed.
///
/// # Safety
///
/// A non-null `TAG_OPT` cell points to a live `Present` box for the duration of the call.
unsafe fn decode_shape_argument(tag: i32, bits: i64) -> ShapeArgument {
    match tag {
        TAG_INT => ShapeArgument::Scalar(bits),
        TAG_TENSOR => ShapeArgument::Tensor(bits),
        crate::TAG_OPT => {
            if bits == 0 {
                ShapeArgument::None
            } else {
                // SAFETY: non-null optional cell points to a live `Present` payload.
                let present = unsafe { &*(bits as *const crate::Present) };
                unsafe { decode_shape_argument(present.tag, present.bits) }
            }
        }
        _ => ShapeArgument::Unreadable,
    }
}

/// The shape-check argument list from a runtime list of tagged cells.
///
/// # Safety
///
/// `list` is a live runtime list handle for the call.
unsafe fn shape_arguments(list: *mut List) -> Vec<ShapeArgument> {
    // SAFETY: live list handle for the call.
    unsafe { cells_of(list) }
        .into_iter()
        .map(|(tag, bits)| unsafe { decode_shape_argument(tag, bits) })
        .collect()
}

/// Whether `expression` references an absent (`none`) optional argument.
fn shape_expr_uses_none(expression: &ShapeExpr, arguments: &[ShapeArgument]) -> bool {
    match expression {
        ShapeExpr::Literal(_) => false,
        ShapeExpr::ScalarArgument(argument) | ShapeExpr::TensorAxis { argument, .. } => {
            matches!(arguments.get(*argument as usize), Some(ShapeArgument::None))
        }
        ShapeExpr::Product(factors) => factors
            .iter()
            .any(|factor| shape_expr_uses_none(factor, arguments)),
        ShapeExpr::Affine { base, .. } => shape_expr_uses_none(base, arguments),
        ShapeExpr::Divide { numerator, .. } => shape_expr_uses_none(numerator, arguments),
    }
}

/// Evaluate one shape expression to an extent, with the interpreter's failure
/// text for an inevaluable expression.
fn shape_value(
    arena: *const Arena,
    expression: &ShapeExpr,
    arguments: &[ShapeArgument],
) -> Result<u64, String> {
    match expression {
        ShapeExpr::Literal(value) => Ok(*value),
        ShapeExpr::ScalarArgument(argument) => match arguments.get(*argument as usize) {
            Some(ShapeArgument::Scalar(value)) => {
                u64::try_from(*value).map_err(|_| TENSOR_SHAPE_SCALAR_NEGATIVE.to_owned())
            }
            Some(_) => Err(trap_text::TENSOR_SHAPE_SCALAR_NOT_INTEGER.to_owned()),
            None => Err(trap_text::TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE.to_owned()),
        },
        ShapeExpr::TensorAxis { argument, axis } => {
            let Some(ShapeArgument::Tensor(handle)) = arguments.get(*argument as usize) else {
                return Err(trap_text::TENSOR_SHAPE_AXIS_NOT_TENSOR.to_owned());
            };
            // SAFETY: live arena for the evaluation; the handle names a registry tensor.
            let tensor = unsafe { host(arena) }.get(*handle);
            let Some(dimension) = usize::try_from(*axis)
                .ok()
                .and_then(|axis| tensor.shape.get(axis).copied())
            else {
                return Err(trap_text::TENSOR_SHAPE_AXIS_OUT_OF_RANGE.to_owned());
            };
            u64::try_from(dimension).map_err(|_| trap_text::TENSOR_SHAPE_EXTENT_NEGATIVE.to_owned())
        }
        ShapeExpr::Product(factors) => factors.iter().try_fold(1_u64, |product, factor| {
            product
                .checked_mul(shape_value(arena, factor, arguments)?)
                .ok_or_else(|| trap_text::TENSOR_SHAPE_PRODUCT_OVERFLOW.to_owned())
        }),
        ShapeExpr::Affine { base, offset } => {
            let base = i128::from(shape_value(arena, base, arguments)?);
            let affine = base
                .checked_add(*offset)
                .ok_or_else(|| trap_text::TENSOR_SHAPE_AFFINE_OVERFLOW.to_owned())?;
            u64::try_from(affine).map_err(|_| trap_text::TENSOR_SHAPE_AFFINE_NEGATIVE.to_owned())
        }
        ShapeExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Err(trap_text::TENSOR_SHAPE_DIVISOR_ZERO.to_owned());
            }
            let numerator = shape_value(arena, numerator, arguments)?;
            if numerator % divisor != 0 {
                return Err(trap_text::TENSOR_SHAPE_DIVISION_INEXACT.to_owned());
            }
            Ok(numerator / divisor)
        }
    }
}

/// Evaluate serialized shape-check obligations against tagged call arguments:
/// null when every relation holds, or a text handle carrying the mismatch.
///
/// # Safety
///
/// `descriptor` is readable for `length` bytes, and `arguments` is a live
/// runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape_check(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> i64 {
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data, readable for
    // the run.
    let bytes: &[u8] = if descriptor.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    // SAFETY: live argument list handle for the call.
    let arguments = unsafe { shape_arguments(arguments) };
    // The encoder writes the relations' expressions first, then the bindings;
    // evaluation covers the bindings first, as the bridge does.
    let mut at = 0;
    let relations = u32_at(bytes, &mut at);
    let bindings = u32_at(bytes, &mut at);
    let mut relation_exprs = Vec::with_capacity(relations as usize);
    for _ in 0..relations {
        let left = shape_expr(bytes, &mut at);
        let right = shape_expr(bytes, &mut at);
        relation_exprs.push((left, right));
    }
    let mut binding_exprs = Vec::with_capacity(bindings as usize);
    for _ in 0..bindings {
        let _parameter = u32_at(bytes, &mut at);
        binding_exprs.push(shape_expr(bytes, &mut at));
    }
    for witness in &binding_exprs {
        if shape_expr_uses_none(witness, &arguments) {
            continue;
        }
        if let Err(message) = shape_value(arena, witness, &arguments) {
            return text_new(arena, message.as_bytes()) as i64;
        }
    }
    for (left, right) in &relation_exprs {
        if shape_expr_uses_none(left, &arguments) || shape_expr_uses_none(right, &arguments) {
            continue;
        }
        let left = match shape_value(arena, left, &arguments) {
            Ok(value) => value,
            Err(message) => return text_new(arena, message.as_bytes()) as i64,
        };
        let right = match shape_value(arena, right, &arguments) {
            Ok(value) => value,
            Err(message) => return text_new(arena, message.as_bytes()) as i64,
        };
        if left != right {
            let message = trap_text::tensor_runtime_shape_mismatch(left, right);
            return text_new(arena, message.as_bytes()) as i64;
        }
    }
    0
}

/// Evaluate one serialized shape extent against tagged call arguments, returning the exact
/// `u64` extent. An invalid extent terminates the run with its failure text.
///
/// # Safety
///
/// `descriptor` is readable for `length` bytes, and `arguments` is a live
/// runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape_size(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> u64 {
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: module data, readable for the run.
    let bytes: &[u8] = if descriptor.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    // SAFETY: live argument list handle for the call.
    let arguments = unsafe { shape_arguments(arguments) };
    let mut at = 0;
    let relations = u32_at(bytes, &mut at);
    let bindings = u32_at(bytes, &mut at);
    if relations != 0 || bindings == 0 {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        );
    }
    let _parameter = u32_at(bytes, &mut at);
    match shape_value(arena, &shape_expr(bytes, &mut at), &arguments) {
        Ok(extent) => extent,
        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
    }
}

/// Scalar fill: (handle, value tag, value bits, copy flag) -> handle. A bound
/// result (flag set) is a fresh tensor of the receiver's shape; a dropped
/// result writes the receiver's existing storage and returns its handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fill(
    arena: *const Arena,
    handle: i64,
    value_tag: i32,
    value_bits: i64,
    copy: i32,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let (kind, shape, length) = {
        let tensor = unsafe { host(arena) }.get(handle);
        (
            tensor.kind(),
            clone_copy(&tensor.shape),
            tensor.logical_len(),
        )
    };
    let cell = Tensor::store_cell(kind, (value_tag, value_bits))
        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
    if copy != 0 {
        let alloc = unsafe { allocator(arena) };
        // SAFETY: live arena for the call.
        unsafe {
            register(
                arena,
                Tensor::contiguous(alloc, shape, Cells::filled(kind, alloc, length, cell), None),
                &[handle],
            )
        }
    } else {
        // SAFETY: live arena; the handle names the same registry tensor.
        let tensor = unsafe { host(arena) }.get(handle);
        let contiguous = tensor.is_contiguous();
        let backing_len = tensor.backing_len();
        if contiguous {
            tensor.cells.borrow_mut().fill(cell);
        } else {
            let mut cells = tensor.cells.borrow_mut();
            for logical in 0..length {
                let physical = tensor
                    .physical_offset_in_backing(logical, backing_len)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                cells.set_raw(physical, cell);
            }
        }
        handle
    }
}

/// Row broadcast fill: (handle, fill handle, copy flag) -> handle. The fill tensor's shape
/// must equal the receiver's shape without its last axis, the shape rule AIR `Fill` gives
/// the expansion of a last-axis reduction; each fill cell fills one row of the receiver's
/// last axis (`receiver[r, j] = fill[r]`). A bound result (flag set) is a fresh tensor; a
/// dropped result writes the receiver's existing storage and returns its handle. An
/// incompatible fill shape traps like any broadcast mismatch.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handles name registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fill_row(
    arena: *const Arena,
    handle: i64,
    fill: i64,
    copy: i32,
) -> i64 {
    // SAFETY: live arena; both handles name registry tensors.
    let (kind, shape, cells_len) = {
        let tensor = unsafe { host(arena) }.get(handle);
        (
            tensor.kind(),
            clone_copy(&tensor.shape),
            tensor.logical_len(),
        )
    };
    let (fill_kind, fill_shape, fill_cells) = {
        let source = unsafe { host(arena) }.get(fill);
        let alloc = source.allocator();
        (
            source.kind(),
            clone_copy(&source.shape),
            source.materialize_cells(alloc),
        )
    };
    let rows = tensor_shape_element_count(&fill_shape)
        .unwrap_or_else(|| exit_trap(ERR_BROADCAST_SHAPE, TrapKind::ProgramLogic));
    let last = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
    if kind != fill_kind
        || fill_shape.len() + 1 != shape.len()
        || fill_shape
            .iter()
            .zip(&shape)
            .any(|(fill, cell)| fill != cell)
        || fill_cells.len() != rows
        || cells_len != rows.saturating_mul(last)
    {
        exit_trap(ERR_BROADCAST_SHAPE, TrapKind::ProgramLogic);
    }
    // Row-major dense layout: one row of `last` cells per fill cell. A zero
    // last axis leaves no cells to write, and the closure never divides.
    let alloc = unsafe { allocator(arena) };
    let broadcast = fill_cells.repeat_each(last, alloc);
    if copy != 0 {
        // SAFETY: live arena for the call; both source handles stay rooted.
        unsafe {
            register(
                arena,
                Tensor::contiguous(alloc, shape, broadcast, None),
                &[handle, fill],
            )
        }
    } else {
        // SAFETY: live arena; the handle names the same registry tensor.
        let tensor = unsafe { host(arena) }.get(handle);
        let contiguous = tensor.is_contiguous();
        let backing_len = tensor.backing_len();
        if contiguous {
            tensor.cells.borrow_mut().copy_from(&broadcast);
        } else {
            let mut cells = tensor.cells.borrow_mut();
            for logical in 0..cells_len {
                let physical = tensor
                    .physical_offset_in_backing(logical, backing_len)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                cells.set_raw(physical, broadcast.raw(logical));
            }
        }
        handle
    }
}

/// Deep-copy one tensor: (handle) -> handle. A `copy` binding is independent
/// storage, so writes through one name never cross the other.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_duplicate(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let copy = {
        let tensor = unsafe { host(arena) }.get(handle);
        let alloc = tensor.allocator();
        let lanes = tensor.lanes.as_ref().map(|lanes| {
            let lanes = lanes.borrow();
            let len = tensor.logical_len();
            let lane_alloc = *lanes.allocator();
            let mut copy = RegionVec::with_capacity_in(len, lane_alloc);
            for logical in 0..len {
                let physical = tensor
                    .physical_offset(logical)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                copy.push(clone_copy(&lanes[physical]));
            }
            copy
        });
        let cells = if lanes.is_some() {
            Cells::new(tensor.kind(), alloc, 0)
        } else {
            tensor.materialize_cells(alloc)
        };
        Tensor::contiguous(alloc, clone_copy(&tensor.shape), cells, lanes)
    };
    // SAFETY: live arena; the source handle is an extra root for the collection.
    unsafe { register(arena, copy, &[handle]) }
}

/// Open a root frame of `words` zeroed words for the calling function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_frame_enter(arena: *const Arena, words: i64) -> *mut i64 {
    usize::try_from(words)
        .ok()
        .and_then(|count| unsafe { host(arena) }.roots.enter(count))
        .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_FRAME_STACK, TrapKind::ProgramLogic))
}

/// Close the root frame at `base`, and any above it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_frame_leave(arena: *const Arena, base: *mut i64) {
    // SAFETY: live arena for the call.
    unsafe { host(arena) }.roots.leave(base);
}

/// Apply a numeric elementwise tensor conversion (`op == 102` for float targets,
/// `op == 104` for trapping fixed-width integer targets) on the AOT object route.
#[unsafe(no_mangle)]
#[expect(
    clippy::cast_precision_loss,
    reason = "explicit integer-to-float tensor conversion follows IEEE binary64 widening"
)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_map(
    arena: *const Arena,
    handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    let converted = {
        // SAFETY: live arena; the handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let alloc = source.allocator();
        let len = source.logical_len();
        let shape = clone_copy(&source.shape);
        let source_kind = source.kind();
        match op {
            0 => {
                // Elementwise abs (`abs`).
                let target_kind = kind_from_code(code);
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    match source_kind {
                        DenseKind::F32 | DenseKind::F64 => {
                            let val = f64::from_bits(raw as u64).abs();
                            match target_kind {
                                DenseKind::F32 => u64::from((val as f32).to_bits()),
                                DenseKind::F64 => val.to_bits(),
                                _ => exit_trap(
                                    trap_text::TENSOR_STORE_ELEMENT_KIND,
                                    TrapKind::ProgramLogic,
                                ),
                            }
                        }
                        DenseKind::I32 | DenseKind::I64 => {
                            if target_kind == DenseKind::U64 {
                                raw.unsigned_abs()
                            } else {
                                let abs = raw.checked_abs().unwrap_or_else(|| {
                                    exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                });
                                match target_kind {
                                    DenseKind::I32 => {
                                        let v = i32::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v as u32)
                                    }
                                    DenseKind::I64 => abs as u64,
                                    DenseKind::U32 => {
                                        let v = u32::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v)
                                    }
                                    DenseKind::U8 => {
                                        let v = u8::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v)
                                    }
                                    _ => exit_trap(
                                        trap_text::TENSOR_STORE_ELEMENT_KIND,
                                        TrapKind::ProgramLogic,
                                    ),
                                }
                            }
                        }
                        DenseKind::U8 | DenseKind::U32 | DenseKind::U64 => raw as u64,
                        _ => {
                            exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
                        }
                    }
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            1..=26 | 100 | 101 | 103 | 105 | 106 | 107 => {
                if op == 100 && !source_kind.is_float() {
                    let target_kind = kind_from_code(code);
                    let cells = from_fn(alloc, len, |offset| {
                        let raw = source.load_cell(offset);
                        let val = match source_kind {
                            DenseKind::I32 | DenseKind::I64 => raw.max(0) as u64,
                            DenseKind::U8 | DenseKind::U32 | DenseKind::U64 => raw as u64,
                            _ => exit_trap(
                                trap_text::TENSOR_STORE_ELEMENT_KIND,
                                TrapKind::ProgramLogic,
                            ),
                        };
                        match target_kind {
                            DenseKind::I32 => u64::from((val as i32) as u32),
                            DenseKind::I64 | DenseKind::U64 => val,
                            DenseKind::U32 => u64::from(val as u32),
                            DenseKind::U8 => u64::from(val as u8),
                            _ => exit_trap(
                                trap_text::TENSOR_STORE_ELEMENT_KIND,
                                TrapKind::ProgramLogic,
                            ),
                        }
                    });
                    Tensor::contiguous(
                        alloc,
                        shape,
                        Cells::from_raw(target_kind, alloc, cells),
                        None,
                    )
                } else {
                    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
                    let is_packed_float = float_format_from_code(code).is_some();
                    // Mirror `clif_device_lift::tensor_map`: MIR unary activations/transcendentals
                    // (`101 | 103 | 105 | 106 | 107`) keep the binary64 carrier on `f32` so chains
                    // (such as reverse-mode AD companions) round once at typed boundaries rather
                    // than after every intermediate op.
                    let storage_kind = if target_kind == DenseKind::F32
                        && !is_packed_float
                        && matches!(op, 101 | 103 | 105 | 106 | 107)
                    {
                        DenseKind::F64
                    } else {
                        target_kind
                    };
                    let cells = from_fn(alloc, len, |offset| {
                        let value = cell_f64(source_kind, source.load_cell(offset));
                        let out = match op {
                            1 => value.sqrt(),
                            2 => value.cbrt(),
                            3 => value.exp(),
                            4 => value.ln(),
                            5 => value.log10(),
                            6 => value.sin(),
                            7 => value.cos(),
                            8 => value.tan(),
                            9 => value.asin(),
                            10 => value.acos(),
                            11 => value.atan(),
                            12 => value.sinh(),
                            13 => value.cosh(),
                            14 => value.tanh(),
                            15 => value.asinh(),
                            16 => value.acosh(),
                            17 => value.atanh(),
                            18 => value.exp2(),
                            19 => value.log2(),
                            20 => value.exp_m1(),
                            21 => value.ln_1p(),
                            22 => value.signum(),
                            23 => value.floor(),
                            24 => value.ceil(),
                            25 => value.round_ties_even(),
                            26 => value.trunc(),
                            100 => value.max(0.0),
                            101 => {
                                let alpha = (2.0 / std::f64::consts::PI).sqrt();
                                let beta = 0.044_715;
                                0.5 * value
                                    * (1.0
                                        + (alpha * (value + beta * (value * value * value))).tanh())
                            }
                            103 => {
                                let res = value.exp();
                                if !res.is_finite() {
                                    exit_trap("tensor exp overflow", TrapKind::ProgramLogic);
                                }
                                res
                            }
                            105 => {
                                if !(value > 0.0) {
                                    exit_trap(
                                        "tensor log requires positive input",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                let res = value.ln();
                                if !res.is_finite() {
                                    exit_trap(
                                        "tensor log produced non-finite result",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                res
                            }
                            106 => {
                                if value < 0.0 {
                                    exit_trap(
                                        "tensor sqrt of negative float",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                value.sqrt()
                            }
                            107 => value.tanh(),
                            _ => unreachable!(),
                        };
                        let out = if is_packed_float {
                            crate::param_float::round(out, packed_fmt)
                        } else {
                            out
                        };
                        match storage_kind {
                            DenseKind::F32 => u64::from((out as f32).to_bits()),
                            DenseKind::F64 => out.to_bits(),
                            _ => exit_trap(
                                trap_text::TENSOR_STORE_ELEMENT_KIND,
                                TrapKind::ProgramLogic,
                            ),
                        }
                    });
                    Tensor::contiguous(
                        alloc,
                        shape,
                        Cells::from_raw(storage_kind, alloc, cells),
                        None,
                    )
                }
            }
            102 => {
                let (target_kind, packed_fmt) = float_target_kind_and_format(code);
                let is_packed_float = float_format_from_code(code).is_some();
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    let float = match source_kind {
                        DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64),
                        DenseKind::U64 => (raw as u64) as f64,
                        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                            raw as f64
                        }
                        DenseKind::Bool
                        | DenseKind::Text
                        | DenseKind::Opt
                        | DenseKind::Cf32
                        | DenseKind::Cf64 => {
                            exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
                        }
                    };
                    let float = if is_packed_float {
                        crate::param_float::round(float, packed_fmt)
                    } else {
                        float
                    };
                    match target_kind {
                        DenseKind::F32 => u64::from((float as f32).to_bits()),
                        DenseKind::F64 => float.to_bits(),
                        _ => unreachable!(),
                    }
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            104 => {
                let (target_kind, low, high, is_u64) = integer_narrowing_target(code);
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    source
                        .narrow_integer_cell(raw, target_kind, low, high, is_u64)
                        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic))
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
        }
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, converted, &[handle]) }
}

/// Apply a binary elementwise tensor math operation over two equal-shape
/// tensor handles (`op == 0` is atan2, `op == 1` is hypot) on the AOT object
/// route: (left handle, right handle, op, dense kind code) -> handle. Each
/// element pair computes in binary64 and a binary32 result kind narrows per
/// element, as the JIT bridge's `tensor_map2` does. Shape mismatch and a
/// non-float cell trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_map2(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    let target_kind = DenseKind::from_code(code)
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic));
    let combined = {
        // SAFETY: live arena; the handles name registry tensors.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let right = host.get(right_handle);
        if left.shape != right.shape {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = left.allocator();
        let shape = clone_copy(&left.shape);
        let len = left.logical_len();
        if len != right.logical_len() {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let left_kind = left.kind();
        let right_kind = right.kind();
        let cells = from_fn(alloc, len, |offset| {
            let y = cell_f64(left_kind, left.load_cell(offset));
            let x = cell_f64(right_kind, right.load_cell(offset));
            let value = match op {
                0 => y.atan2(x),
                1 => y.hypot(x),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            };
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; the source handles stay rooted across collection.
    unsafe { register(arena, combined, &[left_handle, right_handle]) }
}

/// Scale every element of a float tensor by a scalar integer exponent `k` on the AOT object
/// route: `(left_handle, k_bits, unsigned_exp, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_ldexp_scalar(
    arena: *const Arena,
    left_handle: i64,
    k_bits: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let unsigned_flag = i8::from(unsigned_exp != 0);
    let scaled = {
        // SAFETY: live arena; handle names a registry tensor.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let alloc = left.allocator();
        let len = left.logical_len();
        let shape = clone_copy(&left.shape);
        let cells = from_fn(alloc, len, |offset| {
            let x = f64::from_bits(left.load_cell(offset) as u64);
            let value = crate::param_float::ldexp(x, k_bits, unsigned_flag, packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, scaled, &[left_handle]) }
}

/// Elementwise `x.ldexp(k)` over a float tensor and an equal-shape integer tensor on the AOT
/// object route: `(left_handle, right_handle, unsigned_exp, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_ldexp_tensor(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let scaled = {
        // SAFETY: live arena; handles name registry tensors.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let right = host.get(right_handle);
        let len = left.logical_len();
        if left.shape != right.shape || len != right.logical_len() {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = left.allocator();
        let shape = clone_copy(&left.shape);
        let right_kind = right.kind();
        let cells = from_fn(alloc, len, |offset| {
            let x = f64::from_bits(left.load_cell(offset) as u64);
            let k_raw = right.load_cell(offset);
            let is_unsigned = unsigned_exp != 0
                || matches!(right_kind, DenseKind::U64 | DenseKind::U32 | DenseKind::U8);
            let value = crate::param_float::ldexp(x, k_raw, i8::from(is_unsigned), packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handles stay rooted across collection.
    unsafe { register(arena, scaled, &[left_handle, right_handle]) }
}

/// Elementwise fused multiply-add `a.fma(b, c)` over three equal-shape float tensors on the AOT
/// object route: `(a_handle, b_handle, c_handle, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fma(
    arena: *const Arena,
    a_handle: i64,
    b_handle: i64,
    c_handle: i64,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let fused = {
        // SAFETY: live arena; handles name registry tensors.
        let host = unsafe { host(arena) };
        let a_t = host.get(a_handle);
        let b_t = host.get(b_handle);
        let c_t = host.get(c_handle);
        let len = a_t.logical_len();
        if a_t.shape != b_t.shape
            || a_t.shape != c_t.shape
            || len != b_t.logical_len()
            || len != c_t.logical_len()
        {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = a_t.allocator();
        let shape = clone_copy(&a_t.shape);
        let (a_kind, b_kind, c_kind) = (a_t.kind(), b_t.kind(), c_t.kind());
        let cells = from_fn(alloc, len, |offset| {
            let a = cell_f64(a_kind, a_t.load_cell(offset));
            let b = cell_f64(b_kind, b_t.load_cell(offset));
            let c = cell_f64(c_kind, c_t.load_cell(offset));
            let value = crate::param_float::fma(a, b, c, packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handles stay rooted across collection.
    unsafe { register(arena, fused, &[a_handle, b_handle, c_handle]) }
}

/// One cell's binary64 value, widening the stored kinds the unary conversion reads.
#[allow(clippy::cast_precision_loss)]
fn cell_f64(kind: DenseKind, raw: i64) -> f64 {
    match kind {
        DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64),
        DenseKind::U64 => (raw as u64) as f64,
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => raw as f64,
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
        }
    }
}

/// Narrow a tensor's integer cells under a new target kind, reporting the first cell that does
/// not fit instead of trapping: `(handle, element kind code) -> handle`. A fitting tensor returns
/// its fresh handle; a cell out of range returns the zero handle and records the message op 104
/// would trap with for [`__faber_clif_v1_tensor_narrow_failure`].
///
/// # Safety
///
/// `handle` names a live registry tensor for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_narrow_checked(
    arena: *const Arena,
    handle: i64,
    code: i64,
) -> i64 {
    if let Some((bits, signed, low, high)) = packed_narrowing_of(code) {
        let (shape, exact, failure) = {
            // SAFETY: live arena; the handle names a registry tensor.
            let host = unsafe { host(arena) };
            let shape = match host.slot(handle) {
                TensorSlot::Dense(source) => clone_copy(&source.shape),
                TensorSlot::Packed(source) => clone_copy(&source.shape),
            };
            let mut exact = Vec::new();
            let mut failure = None;
            match host.slot(handle) {
                TensorSlot::Dense(source) => {
                    for offset in 0..source.logical_len() {
                        match exact_integer_cell(source, source.load_cell(offset)) {
                            Ok(value) if (low..=high).contains(&value) => exact.push(value),
                            Ok(_) => {
                                failure =
                                    Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                                break;
                            }
                            Err(message) => {
                                failure = Some(message);
                                break;
                            }
                        }
                    }
                }
                TensorSlot::Packed(source) => {
                    for offset in 0..source.logical_len() {
                        let Some(value) = source.get(offset) else {
                            failure = Some(ERR_ACCIPE_INVALID_INDEX.to_owned());
                            break;
                        };
                        let value = i128::from(value);
                        if (low..=high).contains(&value) {
                            exact.push(value);
                        } else {
                            failure =
                                Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                            break;
                        }
                    }
                }
            }
            (shape, exact, failure)
        };
        if let Some(message) = failure {
            // SAFETY: live arena; the failure word is read before the next run.
            unsafe { host(arena) }.narrow_failure = Some(message);
            return 0;
        }
        let alloc = unsafe { allocator(arena) };
        let cells: Vec<i64> = exact.into_iter().map(|value| value as i64).collect();
        let Some(packed) = packed_tensor_from_cells(alloc, &shape, bits, signed, &cells) else {
            exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic);
        };
        // SAFETY: live arena; the source handle stays rooted across collection.
        return unsafe { register_packed(arena, packed, &[handle]) };
    }
    let (target_kind, low, high, is_u64) = integer_narrowing_target(code);
    // Packed views must be read in logical order; `host.get` only accepts dense slots.
    if let TensorSlot::Packed(source) = unsafe { host(arena) }.slot(handle) {
        let alloc = unsafe { allocator(arena) };
        let mut cells = RegionVec::with_capacity_in(source.logical_len(), alloc);
        for offset in 0..source.logical_len() {
            let value = source
                .get(offset)
                .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
            if !(low..=high).contains(&i128::from(value)) {
                unsafe { host(arena) }.narrow_failure =
                    Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                return 0;
            }
            cells.push(if target_kind == DenseKind::I32 {
                u64::from(value as i32 as u32)
            } else {
                value as u64
            });
        }
        let converted = Tensor::contiguous(
            alloc,
            clone_copy(&source.shape),
            Cells::from_raw(target_kind, alloc, cells),
            None,
        );
        return unsafe { register(arena, converted, &[handle]) };
    }
    let (converted, failure) = {
        // SAFETY: live arena; the handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let alloc = source.allocator();
        let len = source.logical_len();
        let shape = clone_copy(&source.shape);
        let mut cells = RegionVec::with_capacity_in(len, alloc);
        let mut failure = None;
        for offset in 0..len {
            match source.narrow_integer_cell(
                source.load_cell(offset),
                target_kind,
                low,
                high,
                is_u64,
            ) {
                Ok(bits) => cells.push(bits),
                Err(message) => {
                    failure = Some(message);
                    break;
                }
            }
        }
        (
            Tensor::contiguous(
                alloc,
                shape,
                Cells::from_raw(target_kind, alloc, cells),
                None,
            ),
            failure,
        )
    };
    if let Some(message) = failure {
        // SAFETY: live arena; the failure word is read before the next run.
        unsafe { host(arena) }.narrow_failure = Some(message);
        return 0;
    }
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, converted, &[handle]) }
}

/// Store an integer tensor under a new declared element width, checking every cell once at the
/// store: `(source handle, target element kind code, store-site suffix pointer, suffix length)
/// -> handle`. The source is read in logical order with its exact signedness, dense or packed;
/// the first cell outside the target width ends the run with `<value><suffix>`, worded as the
/// scalar store trap. The result owns fresh backing (dense for a native code, packed for a
/// `PACKED_KIND_BASE` code) and is registered under the source's root. The JIT bridge's tensor
/// store is the same contract.
///
/// # Safety
///
/// `arena` is the live arena, `handle` names a live registry tensor, and `suffix` points to
/// `length` readable bytes in the generated image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_store(
    arena: *const Arena,
    handle: i64,
    code: i64,
    suffix: *const u8,
    length: i64,
) -> i64 {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes: &[u8] = if suffix.is_null() {
        &[]
    } else {
        // SAFETY: the generated caller owns the static suffix bytes for this call.
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let suffix = String::from_utf8_lossy(bytes).into_owned();
    let packed = packed_narrowing_of(code);
    let (low, high) = match packed {
        Some((_, _, low, high)) => (low, high),
        None => {
            let (_, low, high, _) = integer_narrowing_target(code);
            (low, high)
        }
    };
    let unsigned = low == 0;
    let (shape, exact) = {
        // SAFETY: live arena; the handle names a registry tensor.
        let host = unsafe { host(arena) };
        let mut exact = Vec::new();
        let shape = match host.slot(handle) {
            TensorSlot::Dense(source) => {
                let shape = clone_copy(&source.shape);
                for offset in 0..source.logical_len() {
                    let value = match exact_integer_cell(source, source.load_cell(offset)) {
                        Ok(value) => value,
                        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
                    };
                    if !(low..=high).contains(&value) {
                        exit_trap(
                            &store_out_of_range(value, &suffix, unsigned),
                            TrapKind::ProgramLogic,
                        );
                    }
                    exact.push(value);
                }
                shape
            }
            TensorSlot::Packed(source) => {
                let shape = clone_copy(&source.shape);
                for offset in 0..source.logical_len() {
                    let Some(raw) = source.get(offset) else {
                        exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic);
                    };
                    let value = i128::from(raw);
                    if !(low..=high).contains(&value) {
                        exit_trap(
                            &store_out_of_range(value, &suffix, unsigned),
                            TrapKind::ProgramLogic,
                        );
                    }
                    exact.push(value);
                }
                shape
            }
        };
        (shape, exact)
    };
    let alloc = unsafe { allocator(arena) };
    let Some((bits, signed, _, _)) = packed else {
        let (target_kind, _, _, _) = integer_narrowing_target(code);
        let mut cells = RegionVec::with_capacity_in(exact.len(), alloc);
        cells.extend(exact.iter().map(|value| match target_kind {
            DenseKind::I32 => u64::from((*value as i32) as u32),
            DenseKind::I64 => (*value as i64) as u64,
            _ => *value as u64,
        }));
        let stored = Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        );
        // SAFETY: live arena; the source handle stays rooted across collection.
        return unsafe { register(arena, stored, &[handle]) };
    };
    let cells: Vec<i64> = exact.iter().map(|value| *value as i64).collect();
    let Some(stored) = packed_tensor_from_cells(alloc, &shape, bits, signed, &cells) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic);
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register_packed(arena, stored, &[handle]) }
}

/// The store trap of one out-of-range cell: the exact value, the store-site suffix, and the
/// unsigned-slot note, as the scalar store trap words it.
fn store_out_of_range(value: i128, suffix: &str, unsigned: bool) -> String {
    if value < 0 && unsigned {
        let (site, overflow) = suffix
            .strip_suffix(" (integer overflow)")
            .map_or((suffix, ""), |site| (site, " (integer overflow)"));
        return format!(
            "{value}{site}{}{overflow}",
            trap_text::UNSIGNED_SLOT_NEGATIVE
        );
    }
    format!("{value}{suffix}")
}

/// The message of the latest checked integer narrowing's out-of-range cell: () -> text handle.
/// Read only on the failure path, as [`__faber_clif_v1_tensor_flat_failure`] is.
///
/// # Safety
///
/// `arena` is the live arena for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_narrow_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let message = unsafe { host(arena) }
        .narrow_failure
        .take()
        .unwrap_or_default();
    text_new(arena, message.as_bytes()) as i64
}

/// Keep a tensor for the rest of the run: its handle was stored in an aggregate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_pin(arena: *const Arena, handle: i64) {
    // SAFETY: live arena for the call.
    if !unsafe { host(arena) }.pin(handle) {
        exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic);
    }
}

/// Deliver pending device faults before a host effect. The object route has no
/// device session, so there is never queued work to deliver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_device_flush(_arena: *const Arena) {}

/// Finish the device session at program end. The object route has no session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_device_finish(_arena: *const Arena) {}

/// The binary64 number a row operation reads from one cell: floats widen, signed
/// and unsigned integers convert, and a boolean has no number, as the JIT
/// bridge's `number` does (`crates/faber/src/package/clif_tensor_rows.rs`).
#[allow(clippy::cast_precision_loss)]
fn row_number(kind: DenseKind, raw: u64) -> f64 {
    match kind {
        DenseKind::F32 => f64::from(f32::from_bits(raw as u32)),
        DenseKind::F64 => f64::from_bits(raw),
        DenseKind::I32 => f64::from(i32::from_ne_bytes((raw as u32).to_ne_bytes())),
        DenseKind::I64 => raw as i64 as f64,
        DenseKind::U8 => f64::from(raw as u8),
        DenseKind::U32 => f64::from(raw as u32),
        DenseKind::U64 => raw as f64,
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap("tensor row element type mismatch", TrapKind::ProgramLogic)
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn row_numbers_from_raw(kind: DenseKind, cells: &[u64]) -> Vec<f64> {
    match kind {
        DenseKind::F32 => cells
            .iter()
            .map(|&raw| f64::from(f32::from_bits(raw as u32)))
            .collect(),
        DenseKind::F64 => cells.iter().map(|&raw| f64::from_bits(raw)).collect(),
        DenseKind::I32 => cells
            .iter()
            .map(|&raw| f64::from(raw as u32 as i32))
            .collect(),
        DenseKind::I64 => cells.iter().map(|&raw| raw as i64 as f64).collect(),
        DenseKind::U8 => cells.iter().map(|&raw| f64::from(raw as u8)).collect(),
        DenseKind::U32 => cells.iter().map(|&raw| f64::from(raw as u32)).collect(),
        DenseKind::U64 => cells.iter().map(|&raw| raw as f64).collect(),
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64
            if cells.is_empty() =>
        {
            Vec::new()
        }
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap("tensor row element type mismatch", TrapKind::ProgramLogic)
        }
    }
}

/// Store one binary64 row result under the tensor's own float kind, exactly as
/// the bridge's typed storage does. An integer tensor has no float store: the
/// bridge keeps boxed float cells there, and this host ends the run with the
/// runtime's numeric-element text instead of silently narrowing.
#[allow(clippy::cast_precision_loss)]
fn row_store_float(kind: DenseKind, value: f64) -> u64 {
    match kind {
        DenseKind::F32 => u64::from((value as f32).to_bits()),
        DenseKind::F64 => value.to_bits(),
        _ => exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        ),
    }
}

/// The gather id one cell carries, or the not-numerus text the interpreter and
/// the bridge print (`Value` debug) for a cell that is not an integer.
fn row_id(kind: DenseKind, raw: u64) -> i64 {
    let not_numerus = || -> i64 {
        let value = match kind {
            DenseKind::F32 | DenseKind::F64 => format!("Float({:?}", row_number(kind, raw)),
            DenseKind::Bool => format!("Bool({}", raw == 1),
            DenseKind::U64 => format!("UInt({raw}"),
            _ => format!("Int({raw}"),
        };
        exit_trap(
            &trap_text::tensor_gather_non_integer(&format!("{value})")),
            TrapKind::ProgramLogic,
        )
    };
    match kind {
        DenseKind::I32 => i64::from(i32::from_ne_bytes((raw as u32).to_ne_bytes())),
        DenseKind::I64 => raw as i64,
        DenseKind::U8 => i64::from(raw as u8),
        DenseKind::U32 => i64::from(raw as u32),
        DenseKind::U64 => i64::try_from(raw).unwrap_or_else(|_| not_numerus()),
        DenseKind::F32
        | DenseKind::F64
        | DenseKind::Bool
        | DenseKind::Text
        | DenseKind::Opt
        | DenseKind::Cf32
        | DenseKind::Cf64 => not_numerus(),
    }
}

/// An owned snapshot of one row peer: shape and raw cells, read from the
/// registry before the result registration can collect.
struct RowPeer {
    shape: Vec<i64>,
    cells: Vec<u64>,
    kind: DenseKind,
}

/// Snapshot one peer tensor, ending the run with `why` when it has no dense
/// logical layout, as the bridge's `logical_values` failures do.
fn row_peer(arena: *const Arena, handle: i64, why: &str) -> RowPeer {
    let peer = unsafe { host(arena) }.get(handle);
    if peer.lanes.is_some() {
        exit_trap(why, TrapKind::ProgramLogic);
    }
    RowPeer {
        shape: peer.shape.iter().copied().collect(),
        cells: peer.logical_raw_vec(),
        kind: peer.kind(),
    }
}

/// The call's handles that must stay rooted across the result registration, as
/// the bridge publishes before its collecting calls.
fn row_roots(handle: i64, operation: i64, gamma: i64, beta: i64) -> Vec<i64> {
    let mut roots = match operation {
        2 | 3 => vec![handle, gamma, beta],
        4 | 6 | 7 | 8 => vec![handle, gamma],
        _ => vec![handle],
    };
    roots.retain(|root| *root != 0);
    roots
}

/// Register a row result of the given dense kind from owned raw cells.
pub(crate) fn row_register(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cells: Vec<u64>,
    roots: &[i64],
) -> i64 {
    let tensor = Tensor::contiguous(
        alloc,
        collect(alloc, shape.iter().copied()),
        Cells::from_raw(kind, alloc, cells),
        None,
    );
    // SAFETY: live arena; the call's handles are extra roots for the collection.
    unsafe { register(arena, tensor, roots) }
}

/// Softmax one row in binary64, preserving the bridge's max-subtracted order.
fn row_softmax(row: &mut [f64]) {
    let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for value in row.iter_mut() {
        let exp = (*value - maximum).exp();
        sum += exp;
        *value = exp;
    }
    for value in row {
        *value /= sum;
    }
}

/// The Euclidean norm of every logical cell in binary64, as its bits.
fn row_norm(cells: &[f64]) -> i64 {
    let mut sum = 0.0;
    for value in cells {
        sum += value * value;
    }
    i64::from_ne_bytes(sum.sqrt().to_bits().to_ne_bytes())
}

/// Copy the rows of a rank-two table named by a rank-one integer id tensor, in
/// id order, with the interpreter's gather failure texts.
#[allow(clippy::cast_precision_loss)]
fn row_gather(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    table: &[u64],
    ids: i64,
    handle: i64,
) -> i64 {
    if shape.len() != 2 {
        exit_trap(
            "tensor gather requires a rank-2 table receiver",
            TrapKind::ProgramLogic,
        );
    }
    let rows = shape[0];
    let columns = usize::try_from(shape[1]).unwrap_or(0);
    let peer = row_peer(arena, ids, "tensor gather ids layout is invalid");
    if peer.shape.len() != 1 {
        exit_trap(
            "tensor gather ids must be a rank-1 tensor",
            TrapKind::ProgramLogic,
        );
    }
    let mut output: Vec<u64> = Vec::with_capacity(peer.cells.len() * columns);
    for raw in &peer.cells {
        let id = row_id(peer.kind, *raw);
        let row = usize::try_from(id)
            .ok()
            .filter(|_| id < rows)
            .unwrap_or_else(|| {
                exit_trap(
                    &format!("tensor gather id {id} is out of range for table rows {rows}"),
                    TrapKind::ProgramLogic,
                )
            });
        output.extend_from_slice(&table[row * columns..(row + 1) * columns]);
    }
    let count = i64::try_from(peer.cells.len())
        .unwrap_or_else(|_| exit_trap("tensor gather overflow", TrapKind::ProgramLogic));
    row_register(
        arena,
        alloc,
        kind,
        &[count, shape[1]],
        output,
        &[handle, ids],
    )
}

/// Rotate the leading `dim` cells of every row by the angles a
/// `[batch, dim / 2, 3]` table stores as (angle, cosine, sine). Consecutive
/// pairs rotate for the norm form, half-split pairs for the half form.
// WHY: arena, region, kind, shape, cells, form, dim, table and handle arrive
// as the dispatcher's explicit slots, as in every row operation here.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn row_rope(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cells: &[u64],
    half_split: bool,
    dim: i64,
    table: i64,
    handle: i64,
) -> i64 {
    if shape.is_empty() || shape.len() > 2 {
        exit_trap("tensor rope requires rank 1 or 2", TrapKind::ProgramLogic);
    }
    let last = usize::try_from(shape[shape.len() - 1]).unwrap_or(0);
    let Some(width) = usize::try_from(dim)
        .ok()
        .filter(|width| *width > 0 && width % 2 == 0 && *width <= last)
    else {
        exit_trap(
            &format!("tensor rope dim {dim} must be even and within the last-axis extent {last}"),
            TrapKind::ProgramLogic,
        );
    };
    if cells.is_empty() {
        exit_trap(
            "tensor rope requires non-empty tensor",
            TrapKind::ProgramLogic,
        );
    }
    let batch = cells.len() / last;
    let peer = row_peer(arena, table, "tensor rope table layout is invalid");
    let half = width / 2;
    let expected = [
        i64::try_from(batch).unwrap_or(0),
        i64::try_from(half).unwrap_or(0),
        3,
    ];
    if peer.shape != expected {
        exit_trap(
            &format!(
                "tensor rope table shape {:?} must be {expected:?}",
                peer.shape
            ),
            TrapKind::ProgramLogic,
        );
    }
    let peer_numbers = row_numbers_from_raw(peer.kind, &peer.cells);
    let numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
    let mut output: Vec<u64> = cells.to_vec();
    for row in 0..batch {
        let base = row * last;
        for k in 0..half {
            let entry = (row * half + k) * 3;
            let cosine = peer_numbers[entry + 1];
            let sine = peer_numbers[entry + 2];
            let (first, second) = if half_split {
                (base + k, base + k + half)
            } else {
                (base + 2 * k, base + 2 * k + 1)
            };
            let x0 = numbers[first];
            let x1 = numbers[second];
            output[first] = row_store_float(kind, x0 * cosine - x1 * sine);
            output[second] = row_store_float(kind, x0 * sine + x1 * cosine);
        }
    }
    row_register(arena, alloc, kind, shape, output, &[handle, table])
}

/// Sum one axis of a rank-two floating tensor, retaining the result element
/// kind, in the bridge's accumulation order. An empty tensor reads no element,
/// so it keeps the vacuous positive-zero sums instead of the element
/// rejection, as the empty-input reductions do.
// WHY: arena, region, kind, shape, cells, axis, result code and handle arrive
// as the dispatcher's explicit slots, as in every row operation here.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn row_sum_axis(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cell_len: usize,
    axis: i64,
    result_code: i64,
    handle: i64,
) -> i64 {
    // Empty cells cannot violate the float requirement: the sums below never
    // read one, so they stay at their positive-zero start (the reductions'
    // empty-input behavior) and only nonempty input traps here.
    if cell_len != 0 && !matches!(kind, DenseKind::F32 | DenseKind::F64) {
        exit_trap(
            "tensor sum_axis requires f32 or f64 elements",
            TrapKind::ProgramLogic,
        );
    }
    let result_kind = match result_code {
        0 => DenseKind::F32,
        1 => DenseKind::F64,
        _ => exit_trap(
            "tensor sum_axis result requires f32 or f64 elements",
            TrapKind::ProgramLogic,
        ),
    };
    let [rows_extent, columns_extent] = shape else {
        exit_trap(
            "tensor sum_axis requires a rank-2 tensor",
            TrapKind::ProgramLogic,
        );
    };
    let rows = usize::try_from(*rows_extent)
        .unwrap_or_else(|_| exit_trap("tensor sum_axis shape", TrapKind::ProgramLogic));
    let columns = usize::try_from(*columns_extent)
        .unwrap_or_else(|_| exit_trap("tensor sum_axis shape", TrapKind::ProgramLogic));
    if rows.checked_mul(columns) != Some(cell_len) {
        exit_trap("tensor sum_axis layout is invalid", TrapKind::ProgramLogic);
    }
    if !matches!(axis, 0 | 1) {
        exit_trap("tensor sum_axis axis out of range", TrapKind::ProgramLogic);
    }
    let numbers = if cell_len == 0 {
        Vec::new()
    } else {
        unsafe { host(arena) }.get(handle).logical_row_numbers()
    };
    let (result, output_shape) = match axis {
        0 => {
            let mut result = Vec::with_capacity(columns);
            for column in 0..columns {
                let mut sum = 0.0;
                for row in 0..rows {
                    sum += numbers[row * columns + column];
                }
                result.push(sum);
            }
            (result, [i64::try_from(columns).unwrap_or(i64::MAX)])
        }
        1 => {
            let mut result = Vec::with_capacity(rows);
            for row in 0..rows {
                let start = row * columns;
                let mut sum = 0.0;
                for cell in &numbers[start..start + columns] {
                    sum += *cell;
                }
                result.push(sum);
            }
            (result, [i64::try_from(rows).unwrap_or(i64::MAX)])
        }
        _ => exit_trap("tensor sum_axis axis out of range", TrapKind::ProgramLogic),
    };
    let stored: Vec<u64> = result
        .iter()
        .map(|value| row_store_float(result_kind, *value))
        .collect();
    row_register(arena, alloc, result_kind, &output_shape, stored, &[handle])
}

/// Row operations on the AOT object route: the archive-side port of the JIT
/// bridge's `tensor_rows` (`crates/faber/src/package/clif_tensor_rows.rs`),
/// with the same operation codes, accumulation order, and failure texts so the
/// two hosts cannot drift. Ops: 0 softmax, 1 causal softmax, 2 RMS norm, 3
/// layer norm, 4 cross entropy (binary64 bits), 5 Euclidean norm (binary64
/// bits), 6 row gather (`gamma` is the id tensor), 7 and 8 rotary embedding of
/// consecutive and half-split pairs (`axis` is the rotated width, `gamma` the
/// cosine/sine table), 9 sum axis (`beta` is the result element kind code).
///
/// # Safety
///
/// `arena` is live and tensor handles belong to the installed bridge.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)] // one dispatch over the row operations
#[allow(clippy::cast_precision_loss)] // binary64 row math mirrors the bridge
pub unsafe extern "C" fn __faber_clif_v1_tensor_rows(
    arena: *const Arena,
    handle: i64,
    operation: i64,
    axis: i64,
    epsilon: f64,
    gamma: i64,
    beta: i64,
) -> i64 {
    let (kind, shape, cells, logical_len, alloc) = {
        let source = unsafe { host(arena) }.get(handle);
        if source.lanes.is_some() {
            exit_trap("tensor row layout is invalid", TrapKind::ProgramLogic);
        }
        (
            source.kind(),
            source.shape.iter().copied().collect::<Vec<_>>(),
            if matches!(operation, 6..=8) {
                source.logical_raw_vec()
            } else {
                Vec::new()
            },
            source.logical_len(),
            source.allocator(),
        )
    };
    match operation {
        // A norm over an empty tensor is zero and a gather may select no rows,
        // so they take their own shapes before the positive-extent requirement
        // of the row operations.
        5 => {
            if logical_len == 0 {
                return 0.0_f64.to_bits() as i64;
            }
            let numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
            return row_norm(&numbers);
        }
        6 => return row_gather(arena, alloc, kind, &shape, &cells, gamma, handle),
        7 | 8 => {
            return row_rope(
                arena,
                alloc,
                kind,
                &shape,
                &cells,
                operation == 8,
                axis,
                gamma,
                handle,
            );
        }
        9 => return row_sum_axis(arena, alloc, kind, &shape, logical_len, axis, beta, handle),
        0..=4 => {}
        _ => exit_trap("tensor row operation code", TrapKind::ProgramLogic),
    }
    if shape.is_empty() || shape.iter().any(|extent| *extent <= 0) {
        exit_trap(
            "tensor row operation requires positive dimensions",
            TrapKind::ProgramLogic,
        );
    }
    let columns = usize::try_from(shape[shape.len() - 1])
        .unwrap_or_else(|_| exit_trap("tensor row extent is invalid", TrapKind::ProgramLogic));
    let mut numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
    let rows = numbers.len() / columns;
    match operation {
        0 | 1 => {
            if operation == 1 && !(2..=4).contains(&shape.len()) {
                exit_trap(
                    "tensor causal masked softmax requires a rank-2 to rank-4 tensor",
                    TrapKind::ProgramLogic,
                );
            }
            let matrix_rows = if operation == 1 {
                usize::try_from(shape[shape.len() - 2]).unwrap_or_else(|_| {
                    exit_trap("tensor row extent is invalid", TrapKind::ProgramLogic)
                })
            } else {
                rows
            };
            for (index, row) in numbers.chunks_exact_mut(columns).enumerate() {
                let visible = if operation == 1 {
                    (index % matrix_rows + 1).min(columns)
                } else {
                    columns
                };
                row_softmax(&mut row[..visible]);
                row[visible..].fill(0.0);
            }
        }
        2 | 3 => {
            if shape.len() > 2 || usize::try_from(axis).ok() != Some(shape.len() - 1) {
                exit_trap(
                    "tensor normalization requires a rank-1 or rank-2 last axis",
                    TrapKind::ProgramLogic,
                );
            }
            let affine = |peer: Option<RowPeer>| -> Option<Vec<f64>> {
                let peer = peer?;
                if peer.shape != [shape[shape.len() - 1]] {
                    exit_trap(
                        "tensor normalization affine shape mismatch",
                        TrapKind::ProgramLogic,
                    );
                }
                Some(row_numbers_from_raw(peer.kind, &peer.cells))
            };
            let gamma_cell =
                (gamma != 0).then(|| row_peer(arena, gamma, "tensor row peer layout is invalid"));
            let beta_cell =
                (beta != 0).then(|| row_peer(arena, beta, "tensor row peer layout is invalid"));
            let gamma = affine(gamma_cell);
            let beta = affine(beta_cell);
            if operation == 2 && gamma.is_none() {
                exit_trap("tensor rms_norm requires gamma", TrapKind::ProgramLogic);
            }
            for row in numbers.chunks_exact_mut(columns) {
                let mean = if operation == 3 {
                    row.iter().sum::<f64>() / columns as f64
                } else {
                    0.0
                };
                let mut squares = 0.0;
                for value in row.iter() {
                    let centered = *value - mean;
                    squares += centered * centered;
                }
                // RMS deliberately rounds the mean and inverse root in binary32.
                let scale = if operation == 2 {
                    f64::from(1.0_f32 / ((squares / columns as f64) as f32 + epsilon as f32).sqrt())
                } else {
                    1.0 / (squares / columns as f64 + epsilon).sqrt()
                };
                for (column, value) in row.iter_mut().enumerate() {
                    let mut normalized = (*value - mean) * scale;
                    if let Some(gamma) = &gamma {
                        normalized *= gamma[column];
                    }
                    if let Some(beta) = &beta {
                        normalized += beta[column];
                    }
                    *value = normalized;
                }
            }
        }
        4 => {
            if shape.len() > 2 {
                exit_trap(
                    "tensor crux_entropia requires rank-1 or rank-2 tensor",
                    TrapKind::ProgramLogic,
                );
            }
            let targets = row_peer(arena, gamma, "tensor row peer layout is invalid");
            if targets.shape != shape {
                exit_trap(
                    "tensor crux_entropia shape mismatch",
                    TrapKind::ProgramLogic,
                );
            }
            let targets = row_numbers_from_raw(targets.kind, &targets.cells);
            let mut loss = 0.0;
            let mut unscaled = 0.0_f64;
            for (row, target) in numbers
                .chunks_exact_mut(columns)
                .zip(targets.chunks_exact(columns))
            {
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // Keep small tails when the largest probability is close to one.
                let mut skipped_max = false;
                let tail = row.iter().fold(0.0_f64, |sum, value| {
                    if max.is_finite() && !skipped_max && *value == max {
                        skipped_max = true;
                        sum
                    } else {
                        sum + (value - max).exp()
                    }
                });
                let log_sum = tail.ln_1p();
                for (value, expected) in row.iter().zip(target) {
                    if *expected != 0.0 {
                        let batch = rows as f64;
                        let distance = max - value;
                        // A finite weighted distance may have an overflowing
                        // unweighted difference (opposite f64 extremes).
                        if distance.is_infinite() {
                            loss += expected * (max / batch) - expected * (value / batch)
                                + expected * (log_sum / batch);
                        } else {
                            for term in [expected * distance, expected * log_sum] {
                                if (unscaled + term).is_infinite() && term.is_finite() {
                                    loss += unscaled / batch;
                                    unscaled = 0.0;
                                }
                                unscaled += term;
                            }
                        }
                    }
                }
            }
            loss += unscaled / rows as f64;
            return i64::from_ne_bytes(loss.to_bits().to_ne_bytes());
        }
        _ => exit_trap("tensor row operation code", TrapKind::ProgramLogic),
    }
    let stored: Vec<u64> = numbers
        .iter()
        .map(|value| row_store_float(kind, *value))
        .collect();
    row_register(
        arena,
        alloc,
        kind,
        &shape,
        stored,
        &row_roots(handle, operation, gamma, beta),
    )
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tensor_gather_trap_test.rs"]
mod gather_trap_test;

#[cfg(test)]
#[path = "tensor_store_test.rs"]
mod store_test;

#[cfg(test)]
#[path = "tensor_transpose_test.rs"]
mod transpose_test;

#[cfg(test)]
#[path = "tensor_views_ops_test.rs"]
mod views_ops_test;
