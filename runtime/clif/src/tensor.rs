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

#[path = "tensor_constants.rs"]
mod constants;
pub(crate) use constants::TAG_TENSOR;
use constants::*;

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
/// Checked row-padded layout for a packed tensor allocation.
#[derive(Clone, Copy)]
pub(crate) struct PackedLayout {
    len: usize,
    inner: usize,
    row_words: usize,
    pub(crate) words: usize,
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
    pub(crate) fn from_image(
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
pub(crate) struct PackedView {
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
    pub(crate) shape: RegionVec<i64>,
    pub(crate) storage: PackedStorage,
    pub(crate) view: Option<PackedView>,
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
    pub(crate) fn is_contiguous(&self) -> bool {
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
    pub(crate) fn load_cell(&self, logical_offset: usize) -> i64 {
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
            _ => return Err(trap_text::TENSOR_STORE_ELEMENT_KIND.to_owned()),
        })
    }

    /// The number of logical cells: dense cells, or the lane-vector count.
    pub(crate) fn logical_len(&self) -> usize {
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
    /// The latest compact field view validation failure, for the conversion's failure text.
    compact_field_failure: Option<&'static str>,
    /// The latest masked field view validation failure, for the conversion's failure text.
    masked_field_failure: Option<&'static str>,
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
            compact_field_failure: None,
            masked_field_failure: None,
            narrow_failure: None,
            roots: RootStack::new(alloc),
        }
    }

    /// Register a tensor slot and return its handle.
    pub(crate) fn register(&mut self, slot: TensorSlot) -> i64 {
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
    pub(crate) fn collect_if_due(&mut self, extra_roots: &[i64]) {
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

#[path = "tensor_root_stack.rs"]
mod root_stack;
use root_stack::RootStack;

#[path = "tensor_window.rs"]
mod window;
pub use window::__faber_clif_v1_tensor_slice_view_copy_into;

#[path = "tensor_views.rs"]
mod views;
pub use views::{
    __faber_clif_v1_compact_field_failure, __faber_clif_v1_masked_field_failure,
    __faber_clif_v1_sparse_nonzero_count, __faber_clif_v1_tensor_expand,
    __faber_clif_v1_tensor_limes_builtin, __faber_clif_v1_tensor_materialize,
    __faber_clif_v1_tensor_rank, __faber_clif_v1_tensor_reshape, __faber_clif_v1_tensor_select,
    __faber_clif_v1_tensor_shift, __faber_clif_v1_tensor_slice, __faber_clif_v1_tensor_slice_nd,
    __faber_clif_v1_tensor_validate_compact_field, __faber_clif_v1_tensor_validate_masked_field,
    __faber_clif_v1_tensor_whole_eq,
};

#[path = "tensor_ops.rs"]
mod ops;
pub use ops::{__faber_clif_v1_tensor_arithmetic, __faber_clif_v1_tensor_method};

#[path = "tensor_rows.rs"]
mod rows;
pub use rows::__faber_clif_v1_tensor_rows;
use rows::row_numbers_from_raw;
pub(crate) use rows::row_register;

#[path = "tensor_store.rs"]
mod store;
use store::trap_store_element_kind;
pub(crate) use store::{
    __faber_clif_v1_device_finish, __faber_clif_v1_device_flush,
    __faber_clif_v1_tensor_narrow_failure, __faber_clif_v1_tensor_pin,
    __faber_clif_v1_tensor_store,
};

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

#[path = "tensor_float_format.rs"]
mod float_format;
use float_format::{float_format_from_code, float_target_kind_and_format};
#[path = "tensor_registry_helpers.rs"]
mod registry_helpers;
use registry_helpers::*;
pub(crate) use registry_helpers::{
    allocator, host, index_list, kind_from_code, promotable_storage, register,
};
#[path = "tensor_access_abi.rs"]
mod access_abi;
pub use access_abi::*;
pub(crate) use access_abi::{packed_layout, packed_shape, packed_width};
#[path = "tensor_data_abi.rs"]
mod data_abi;
pub use data_abi::*;
pub(crate) use data_abi::{encoded_element_width, tensor_from_image};
#[path = "tensor_math_abi.rs"]
mod math_abi;
use math_abi::CellsView;
#[cfg(test)]
use math_abi::LIFT_ADD;
pub use math_abi::*;
#[cfg(test)]
use math_abi::{
    MatrixSlice, Read, matmul_float_matrix, matmul_signed_matrix, matmul_unsigned_matrix,
};
#[path = "tensor_shape_map_abi.rs"]
mod shape_map_abi;
pub use shape_map_abi::*;
