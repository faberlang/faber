//! Scoped access to one dense source and destination tensor pair.

use std::sync::MutexGuard;

use crate::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_PONDE_INVALID_INDEX, Tensor, flat_offset_checked,
};

/// The lane accessors' invalid-coordinate panic text: an index outside the
/// admitted shape means the compiler built a bad loop coordinate, not a user
/// fault, so it does not use the fatal fault mapping of checked accessors.
pub const ERR_LANE_INDEX_OUTSIDE_SHAPE: &str =
    "tensor lane index outside the admitted loop shape (compiler bug)";

/// Checked element access while a compiler-admitted tensor loop holds both
/// backing storage guards.
#[doc(hidden)]
pub struct TensorLoopAccess<'a, T> {
    source: MutexGuard<'a, Vec<T>>,
    destination: MutexGuard<'a, Vec<T>>,
    shape: &'a [usize],
}

impl<'a, T: Clone> TensorLoopAccess<'a, T> {
    pub(crate) fn new(
        source: MutexGuard<'a, Vec<T>>,
        destination: MutexGuard<'a, Vec<T>>,
        shape: &'a [usize],
    ) -> Self {
        Self {
            source,
            destination,
            shape,
        }
    }

    /// Run `body` with guards held when both tensors have a supported dense
    /// layout and the second storage lock is immediately available.
    ///
    /// Returns `false` without calling `body` when admission fails.
    pub fn try_with(
        source: &'a Tensor<T>,
        destination: &'a mut Tensor<T>,
        body: impl FnOnce(&mut Self),
    ) -> bool {
        Tensor::try_with_loop_access(source, destination, body)
    }

    /// PERF: one-guard entry for lane loops whose binder is unused and whose
    /// only tensor root is the written destination (n2-5). Declines on exactly
    /// the pair path's destination-side conditions: nonzero offset, logical
    /// view, non-row-major strides, zero strides, or destination-lock
    /// contention. Returns `false` without calling `body` when declined.
    pub fn try_with_destination(
        destination: &mut Tensor<T>,
        body: impl FnOnce(&mut TensorDestinationAccess<'_, T>),
    ) -> bool {
        // WHY: the admission and the single-guard acquisition live in
        // `tensor.rs` (`Tensor::try_with_destination_only`), where the
        // storage and layout fields are visible; this entry exists so the
        // generated `if !TensorLoopAccess::try_with_destination(…) { … }`
        // spelling mirrors the pair path.
        Tensor::try_with_destination_only(destination, body)
    }

    /// The common row-major shape admitted for this loop.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Split an admitted rank-two loop into plain row-major slices: the
    /// source and destination storage truncated to the admitted shape's
    /// element count (admission proved the backing store covers the shape)
    /// and the row width `shape[1]`. A row then slices as
    /// `&src[row as usize * w..][..w]`, so the hot loop carries no per-access
    /// coordinate fold, carrier widening or checked boundary.
    ///
    /// # Panics
    ///
    /// Panics with [`ERR_LANE_INDEX_OUTSIDE_SHAPE`] when the admitted shape is
    /// not rank two.
    #[must_use]
    #[inline]
    pub fn split_rank_two(&mut self) -> (&[T], &mut [T], usize) {
        let [rows, width] = self.shape else {
            panic!("{ERR_LANE_INDEX_OUTSIDE_SHAPE}")
        };
        let len = rows * width;
        (&self.source[..len], &mut self.destination[..len], *width)
    }

    /// Plain-slice lane read at a proven row-major linear offset, with the
    /// loop's storage guards already held. See [`LaneRead::lane_at`] for the
    /// proof and panic contract.
    #[must_use]
    #[inline]
    pub fn lane_at(&self, linear: usize) -> T {
        debug_assert!(
            linear < self.source.len(),
            "plain lane read outside the admitted shape"
        );
        // SAFETY: admission proved the backing store covers the shape's
        // element count and the emitter derives `linear` from the admitted
        // loop coordinates.
        unsafe { self.source.get_unchecked(linear).clone() }
    }

    /// Plain-slice lane store at a proven row-major linear offset; see
    /// [`LaneWrite::set_lane_at`] for the proof and panic contract.
    #[inline]
    pub fn set_lane_at(&mut self, linear: usize, value: T) {
        debug_assert!(
            linear < self.destination.len(),
            "plain lane store outside the admitted shape"
        );
        // SAFETY: admission invariant — see [`Self::lane_at`].
        unsafe {
            *self.destination.get_unchecked_mut(linear) = value;
        }
    }

    /// Read a source element, trapping with the same fatal index fault as
    /// `Tensor::index_get` when the coordinates are invalid.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_get`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[must_use]
    #[inline]
    pub fn source_get(&self, indices: &[i64]) -> T {
        checked_element_get(&self.source, indices, self.shape)
    }

    /// Read the destination's current element, including writes already made
    /// by this loop, with `Tensor::index_get` fatal fault mapping.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_get`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[must_use]
    #[inline]
    pub fn destination_get(&self, indices: &[i64]) -> T {
        checked_element_get(&self.destination, indices, self.shape)
    }

    /// Write a destination element, trapping with the same fatal index fault
    /// as `Tensor::index_set` when the coordinates are invalid.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_set`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[inline]
    pub fn destination_set(&mut self, indices: &[i64], value: T) {
        checked_element_set(&mut self.destination, indices, self.shape, value);
    }

    /// Specialized lane read of a source element. The compiler emits this for
    /// coordinates derived from the admitted loop's own shape; coordinates are
    /// still validated so malformed calls through this safe API cannot cause
    /// undefined behavior. Use [`TensorLoopAccess::source_get`] for ordinary
    /// user-computed indices and its standard fatal index fault mapping.
    ///
    /// An invalid lane coordinate panics with
    /// [`ERR_LANE_INDEX_OUTSIDE_SHAPE`]. The backing-store length is covered by
    /// admission, so valid coordinates retain the unchecked storage access.
    #[must_use]
    #[inline]
    pub fn source_get_lane(&self, indices: &[i64]) -> T {
        unchecked_lane_get(&self.source, indices, self.shape)
    }

    /// Specialized lane read of the destination's current element. See
    /// [`TensorLoopAccess::source_get_lane`] for the coordinate validation
    /// and storage-access contract.
    #[must_use]
    #[inline]
    pub fn destination_get_lane(&self, indices: &[i64]) -> T {
        unchecked_lane_get(&self.destination, indices, self.shape)
    }

    /// Specialized lane write of a destination element. See
    /// [`TensorLoopAccess::source_get_lane`] for the coordinate validation
    /// and storage-access contract.
    #[inline]
    pub fn destination_set_lane(&mut self, indices: &[i64], value: T) {
        unchecked_lane_set(&mut self.destination, indices, self.shape, value);
    }

    /// Specialized lane read of a source element at `offset` lanes from
    /// `indices` (rank one). The emitter uses this only for interior lanes,
    /// where its literal ±1 offsets stay in bounds. The resulting coordinate
    /// is validated by the lane accessor, including in release builds.
    #[must_use]
    #[inline]
    pub fn source_get_lane_offset(&self, indices: &[i64], offset: i64) -> T {
        debug_assert!(
            self.shape.len() == 1 && indices.len() == 1,
            "{ERR_LANE_INDEX_OUTSIDE_SHAPE}"
        );
        let index = indices.first().copied().unwrap_or(0).wrapping_add(offset);
        self.source_get_lane(&[index])
    }

    /// Admission-only source read at a signed offset along one axis. Unlike
    /// [`TensorLoopAccess::source_get_lane_offset`], this accessor supports
    /// rank-two (and higher-rank) coordinates. The compiler may use it only
    /// when its loop bounds prove that changing the selected coordinate by
    /// `offset` remains inside the admitted shape. The adjusted coordinate is
    /// checked in every build mode before the unchecked storage access.
    #[must_use]
    #[inline]
    pub fn source_get_lane_axis_offset(&self, indices: &[i64], axis: usize, offset: i64) -> T {
        debug_assert!(
            indices.len() == self.shape.len() && axis < self.shape.len(),
            "{ERR_LANE_INDEX_OUTSIDE_SHAPE}"
        );
        let coordinate = indices[axis].checked_add(offset);
        assert!(
            coordinate.is_some_and(|coordinate| {
                coordinate >= 0 && (coordinate as u64) < self.shape[axis] as u64
            }),
            "{ERR_LANE_INDEX_OUTSIDE_SHAPE}"
        );
        let base = lane_offset(indices, self.shape);
        let stride = self.shape[axis + 1..]
            .iter()
            .copied()
            .fold(1_usize, usize::saturating_mul);
        let displacement = usize::try_from(offset.unsigned_abs())
            .ok()
            .and_then(|distance| distance.checked_mul(stride));
        let shifted = match (offset < 0, displacement) {
            (true, Some(displacement)) => base.checked_sub(displacement),
            (false, Some(displacement)) => base.checked_add(displacement),
            (_, None) => None,
        }
        .unwrap_or(usize::MAX);
        assert!(
            shifted < self.shape.iter().product(),
            "{ERR_LANE_INDEX_OUTSIDE_SHAPE}"
        );
        // SAFETY: the adjusted coordinate and resulting linear offset were
        // checked above; admission proved the backing store covers the shape.
        unsafe { self.source.get_unchecked(shifted).clone() }
    }
}

#[inline]
fn checked_offset(indices: &[i64], shape: &[usize]) -> Option<usize> {
    if shape.len() == 1 {
        let [index] = indices else {
            return None;
        };
        let index = usize::try_from(*index).ok()?;
        return (index < shape[0]).then_some(index);
    }

    if indices.len() != shape.len() {
        return None;
    }

    let mut offset = 0_usize;
    for (&index, &extent) in indices.iter().zip(shape) {
        let index = usize::try_from(index).ok()?;
        if index >= extent {
            return None;
        }
        offset = offset.checked_mul(extent)?.checked_add(index)?;
    }
    Some(offset)
}

/// Row-major offset for a lane accessor. The compiler normally supplies
/// coordinates from the admitted loop, but these methods are safe public APIs,
/// so validate arity, sign, and each extent before forming an unchecked storage
/// access. Invalid coordinates are compiler bugs and panic with
/// [`ERR_LANE_INDEX_OUTSIDE_SHAPE`]; the ordinary checked accessors remain the
/// user-facing path with their fatal index-fault mapping.
///
/// Admission separately guarantees that the backing store contains every
/// element represented by the shape. Therefore, after coordinate validation,
/// the resulting row-major offset is within the backing store.
#[inline]
fn lane_offset(indices: &[i64], shape: &[usize]) -> usize {
    checked_offset(indices, shape).unwrap_or_else(|| panic!("{ERR_LANE_INDEX_OUTSIDE_SHAPE}"))
}

/// The checked-offset read body shared by every element getter of both access
/// types: `TensorLoopAccess` applies it to its source and destination halves,
/// `TensorDestinationAccess` to its single guard, so all three carry
/// `Tensor::index_get`'s fatal fault mapping and cannot drift apart.
#[inline]
fn checked_element_get<T: Clone>(data: &[T], indices: &[i64], shape: &[usize]) -> T {
    let offset =
        checked_offset(indices, shape).unwrap_or_else(|| panic!("{ERR_ACCIPE_INVALID_INDEX}"));
    data.get(offset)
        .cloned()
        .unwrap_or_else(|| panic!("{ERR_ACCIPE_INVALID_INDEX}"))
}

/// The checked-offset store body shared by both access types'
/// `destination_set`, carrying `Tensor::index_set`'s fatal fault mapping.
#[inline]
fn checked_element_set<T>(data: &mut [T], indices: &[i64], shape: &[usize], value: T) {
    let offset =
        checked_offset(indices, shape).unwrap_or_else(|| panic!("{ERR_PONDE_INVALID_INDEX}"));
    let Some(slot) = data.get_mut(offset) else {
        panic!("{ERR_PONDE_INVALID_INDEX}");
    };
    *slot = value;
}

/// The coordinate-validated lane-read body shared by every lane getter of
/// both access types. `lane_offset` validates coordinates before the unchecked
/// storage access, while admission proves the backing length.
#[inline]
fn unchecked_lane_get<T: Clone>(data: &[T], indices: &[i64], shape: &[usize]) -> T {
    let offset = lane_offset(indices, shape);
    // SAFETY: admission invariant — see `lane_offset`'s documentation: the
    // admission proved `backing length ≥ element count`, and the offset is
    // below the element count for in-shape indices.
    unsafe { data.get_unchecked(offset).clone() }
}

/// The coordinate-validated lane-store body shared by both access types'
/// `destination_set_lane`; `lane_offset` validates coordinates before the
/// unchecked storage access, while admission proves the backing length.
#[inline]
fn unchecked_lane_set<T>(data: &mut [T], indices: &[i64], shape: &[usize], value: T) {
    let offset = lane_offset(indices, shape);
    // SAFETY: admission invariant — see `lane_offset`'s documentation.
    unsafe {
        *data.get_unchecked_mut(offset) = value;
    }
}

/// Destination-only scoped access: one storage guard and no source half at
/// all, so a compiler mistake that reads a source through a destination-only
/// loop is a compile error in the generated code rather than a wrong-value
/// bug (WHY: n2-5 — the unused-binder fast path must not be able to observe
/// a source). Constructed by `Tensor::try_with_destination_only` in the
/// tensor module, where the storage fields are visible.
#[doc(hidden)]
pub struct TensorDestinationAccess<'a, T> {
    destination: MutexGuard<'a, Vec<T>>,
    shape: &'a [usize],
}

impl<'a, T: Clone> TensorDestinationAccess<'a, T> {
    /// Single-guard constructor; called by the tensor-module seam.
    pub(crate) fn new(destination: MutexGuard<'a, Vec<T>>, shape: &'a [usize]) -> Self {
        Self { destination, shape }
    }

    /// The common row-major shape admitted for this loop.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Read the destination's current element, including writes already made
    /// by this loop, with `Tensor::index_get` fatal fault mapping.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_get`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[must_use]
    #[inline]
    pub fn destination_get(&self, indices: &[i64]) -> T {
        checked_element_get(&self.destination, indices, self.shape)
    }

    /// Write a destination element, trapping with the same fatal index fault
    /// as `Tensor::index_set` when the coordinates are invalid.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_set`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[inline]
    pub fn destination_set(&mut self, indices: &[i64], value: T) {
        checked_element_set(&mut self.destination, indices, self.shape, value);
    }

    /// Specialized lane read of the destination's current element. Coordinates
    /// are validated before the unchecked storage access, so malformed calls
    /// through this safe API panic with [`ERR_LANE_INDEX_OUTSIDE_SHAPE`]. Use
    /// [`TensorDestinationAccess::destination_get`] for user-computed indices.
    #[must_use]
    #[inline]
    pub fn destination_get_lane(&self, indices: &[i64]) -> T {
        unchecked_lane_get(&self.destination, indices, self.shape)
    }

    /// Specialized lane write of a destination element. Coordinates are
    /// validated before the unchecked storage access; see
    /// [`TensorDestinationAccess::destination_get_lane`].
    #[inline]
    pub fn destination_set_lane(&mut self, indices: &[i64], value: T) {
        unchecked_lane_set(&mut self.destination, indices, self.shape, value);
    }
}

/// A read-only slot of a [`TensorLaneSet`]: one tensor of the admitted loop,
/// read through a dense row-major slice of the loop's common shape. The slice
/// is either the tensor's own storage under a guard held for the whole loop,
/// or an owned snapshot of a view that no store of the loop can reach.
#[doc(hidden)]
pub struct LaneRead<'g, T> {
    data: &'g [T],
    shape: &'g [usize],
}

impl<'g, T: Clone> LaneRead<'g, T> {
    pub(crate) fn new(data: &'g [T], shape: &'g [usize]) -> Self {
        Self { data, shape }
    }

    /// The common row-major shape admitted for this loop.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Read an element, trapping with the same fatal index fault as
    /// `Tensor::index_get` when the coordinates are invalid.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_get`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[must_use]
    #[inline]
    pub fn source_get(&self, indices: &[i64]) -> T {
        checked_element_get(self.data, indices, self.shape)
    }

    /// Lane read at the loop's own coordinates; see
    /// [`TensorLoopAccess::source_get_lane`] for the validation contract.
    #[must_use]
    #[inline]
    pub fn source_get_lane(&self, indices: &[i64]) -> T {
        unchecked_lane_get(self.data, indices, self.shape)
    }

    /// Plain-slice lane read at a proven row-major linear offset.
    ///
    /// The plain-slice kernel body computes the row-major linear index once
    /// per iteration (§5.1: statically addressed tensors address plain
    /// slices) and reads every same-shape slot through it, so the hot loop
    /// carries no per-access coordinate fold or carrier conversion.
    ///
    /// # Panics
    /// Panics in debug builds when `linear` is outside the admitted shape's
    /// element count. Release builds rely on the emitter's proof: the
    /// plain-slice body derives `linear` from loop bounds equal to the
    /// admitted shape's extents, and admission proved the backing length
    /// covers that count.
    #[must_use]
    #[inline]
    pub fn lane_at(&self, linear: usize) -> T {
        debug_assert!(
            linear < self.data.len(),
            "plain lane read outside the admitted shape"
        );
        // SAFETY: admission invariant — the slot is a dense row-major slice
        // with `length ≥ element count`, and a plain-slice body only passes
        // the linear index of coordinates inside those extents.
        unsafe { self.data.get_unchecked(linear).clone() }
    }
}

/// Borrowed read access to one dense row-major tensor: the storage guard and
/// the tensor's shape, held for as long as a read region borrows it.
///
/// [`Tensor::try_read_dense`] admits it, and admission covers everything a
/// caller needs: the layout is gap-free row-major from zero with no zero
/// stride, and the backing store is at least as long as the element count. A
/// linear read inside the element count is therefore always in bounds.
#[doc(hidden)]
pub struct DenseRead<'a, T> {
    data: MutexGuard<'a, Vec<T>>,
    shape: &'a [usize],
}

impl<'a, T: Clone> DenseRead<'a, T> {
    pub(crate) fn new(data: MutexGuard<'a, Vec<T>>, shape: &'a [usize]) -> Self {
        Self { data, shape }
    }

    /// The admitted row-major shape.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Read the element at a proven row-major linear offset.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when `linear` is outside the backing store.
    /// Release builds rely on the caller's proof: the region's shape guard
    /// compared the admitted shape with the region's dims, so an offset the
    /// dims admit is inside the element count admission covers.
    #[must_use]
    #[inline]
    pub fn at(&self, linear: usize) -> T {
        debug_assert!(
            linear < self.data.len(),
            "dense region read outside the admitted shape"
        );
        // SAFETY: admission invariant — the slot is a dense row-major slice
        // with `length ≥ element count`, and the caller passes the linear
        // offset of coordinates inside the admitted shape's extents.
        unsafe { self.data.get_unchecked(linear).clone() }
    }

    /// Read the element at `indices` over `dims`, trapping with the same
    /// fatal index fault as `Tensor::index_get` when an unproven axis index
    /// is invalid. Axes flagged unproven are checked against their own
    /// dimension; the rest are proven in range by the caller.
    ///
    /// # Panics
    ///
    /// Panics with [`ERR_ACCIPE_INVALID_INDEX`] when a flagged axis index is
    /// negative or not below its dimension, or when the resulting linear
    /// offset is outside the admitted storage.
    #[must_use]
    #[inline]
    pub fn at_checked(&self, indices: &[i64], dims: &[i64], unproven: &[bool]) -> T {
        let offset = flat_offset_checked(indices, dims, unproven);
        let offset = usize::try_from(offset)
            .ok()
            .filter(|offset| *offset < self.data.len());
        match offset {
            Some(offset) => self.at(offset),
            None => panic!("{ERR_ACCIPE_INVALID_INDEX}"),
        }
    }
}

/// A written slot of a [`TensorLaneSet`]: one tensor's own storage, held under
/// a guard for the whole loop. It reads back the loop's earlier writes, like
/// the destination half of [`TensorLoopAccess`].
#[doc(hidden)]
pub struct LaneWrite<'g, T> {
    data: &'g mut [T],
    shape: &'g [usize],
}

impl<'g, T: Clone> LaneWrite<'g, T> {
    pub(crate) fn new(data: &'g mut [T], shape: &'g [usize]) -> Self {
        Self { data, shape }
    }

    /// The common row-major shape admitted for this loop.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Read the current element, trapping like [`LaneRead::source_get`].
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_get`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[must_use]
    #[inline]
    pub fn destination_get(&self, indices: &[i64]) -> T {
        checked_element_get(self.data, indices, self.shape)
    }

    /// Write an element, trapping with the same fatal index fault as
    /// `Tensor::index_set` when the coordinates are invalid.
    ///
    /// # Panics
    ///
    /// Panics with `Tensor::index_set`'s fatal fault text when the
    /// coordinates are invalid for the admitted shape.
    #[inline]
    pub fn destination_set(&mut self, indices: &[i64], value: T) {
        checked_element_set(self.data, indices, self.shape, value);
    }

    /// Lane read at the loop's own coordinates.
    #[must_use]
    #[inline]
    pub fn destination_get_lane(&self, indices: &[i64]) -> T {
        unchecked_lane_get(self.data, indices, self.shape)
    }

    /// Lane write at the loop's own coordinates.
    #[inline]
    pub fn destination_set_lane(&mut self, indices: &[i64], value: T) {
        unchecked_lane_set(self.data, indices, self.shape, value);
    }

    /// Plain-slice lane store at a proven row-major linear offset; see
    /// [`LaneRead::lane_at`] for the proof and panic contract.
    #[inline]
    pub fn set_lane_at(&mut self, linear: usize, value: T) {
        debug_assert!(
            linear < self.data.len(),
            "plain lane store outside the admitted shape"
        );
        // SAFETY: admission invariant — see `LaneRead::lane_at`.
        unsafe {
            *self.data.get_unchecked_mut(linear) = value;
        }
    }
}

/// Scoped access to any number of read tensors and written tensors of one
/// common shape: every storage lock is taken once for the whole loop, so an
/// element access is a slice index instead of a lock, an offset
/// recomputation and an unlock.
///
/// The generalization of [`TensorLoopAccess`] (one source, one destination)
/// for lane loops that read several tensors and write several. Admission and
/// its fallback are the same contract: `try_with` returns `false` without
/// calling `body` and the caller runs the checked loop instead.
#[doc(hidden)]
pub struct TensorLaneSet;

impl TensorLaneSet {
    /// Run `body` with read and write slots over `reads` and `writes` when
    /// every written tensor is dense row-major of the common shape (the
    /// first read's), no two slots share storage, every dense read is dense
    /// too (a read view is snapshotted once instead, provided no written
    /// tensor shares its storage), and every storage lock is immediately
    /// available.
    ///
    /// Returns `false` without calling `body` when admission fails.
    pub fn try_with<T: Clone + Default, const R: usize, const W: usize>(
        reads: [&Tensor<T>; R],
        writes: [&mut Tensor<T>; W],
        body: impl for<'g> FnOnce([LaneRead<'g, T>; R], [LaneWrite<'g, T>; W]),
    ) -> bool {
        Tensor::try_with_lane_set(reads, writes, body)
    }
}

impl<T: Clone> Tensor<T> {
    /// PERF: destination-only counterpart of `Tensor::try_with_loop_access`
    /// (n2-5): one written tensor root, no source read, one storage guard.
    /// See [`TensorLoopAccess::try_with_destination`] for the admission
    /// contract.
    pub fn try_with_destination(
        destination: &mut Self,
        body: impl FnOnce(&mut TensorDestinationAccess<'_, T>),
    ) -> bool {
        TensorLoopAccess::try_with_destination(destination, body)
    }
}
