use super::*;

/// The tensor host one root arena owns, created on first use.
///
/// # Safety
///
/// The pointer is the run's live root arena, and programs on this target are
/// single-threaded, so the returned borrow is exclusive in practice.
pub(crate) unsafe fn host(arena: *const Arena) -> &'static mut TensorHost {
    // SAFETY: the field lives as long as the root arena; the borrow is unchecked
    // and exclusive by the single-threaded run contract.
    let slot = unsafe { &*std::ptr::addr_of!((*arena).tensors) };
    let current = unsafe { &mut *slot.get() };
    if current.is_null() {
        // SAFETY: the host and its region allocations live directly in the
        // stationary root arena (bypassing any active child arena) and are
        // destroyed before root bump chunks are released.
        let alloc = unsafe { RegionAllocator::new(arena) };
        *current = unsafe { &*arena }.put_drop_root(TensorHost::new(alloc));
    }
    unsafe { &mut **current }
}

/// Return shared pointer-bearing storage for a live dense tensor handle without
/// allocating a [`TensorHost`] or holding a borrow on it across promotion.
///
/// Scalar-only dense tensors (no `Cells::Raw` and no `lanes`) and packed tensors
/// return `None` in O(1) so promotion skips them with zero allocation.
///
/// # Safety
///
/// `arena` must be a live single-threaded root arena pointer.
pub(crate) unsafe fn promotable_storage(
    arena: *const Arena,
    handle: i64,
) -> Option<(
    Rc<RefCell<Cells>>,
    Option<Rc<RefCell<RegionVec<RegionVec<(i32, i64)>>>>>,
)> {
    // SAFETY: caller guarantees `arena` is live and single-threaded.
    let host_ptr = unsafe { *(*arena).tensors.get() };
    if host_ptr.is_null() {
        return None;
    }
    let host = unsafe { &*host_ptr };
    let index = host.live(handle)?;
    let TensorSlot::Dense(tensor) = host.entries[index].tensor.as_deref()? else {
        return None;
    };
    let has_raw_cells = matches!(&*tensor.cells.borrow(), Cells::Raw(..));
    if !has_raw_cells && tensor.lanes.is_none() {
        return None;
    }
    Some((
        Rc::clone(&tensor.cells),
        tensor.lanes.as_ref().map(Rc::clone),
    ))
}

/// The explicit recyclable-region capability for this run's root arena.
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
pub(crate) fn kind_from_code(code: i64) -> DenseKind {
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
pub(super) fn packed_narrowing_of(code: i64) -> Option<(u8, bool, i128, i128)> {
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
pub(super) fn exact_integer_cell(tensor: &Tensor, raw: i64) -> Result<i128, String> {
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
pub(super) fn packed_tensor_from_cells(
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
pub(super) fn integer_narrowing_target(code: i64) -> (DenseKind, i128, i128, bool) {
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
pub(super) struct NarrowStore {
    /// The smallest finished cell the declared width admits.
    pub(super) low: i128,
    /// The largest finished cell the declared width admits.
    pub(super) high: i128,
    /// The width's display name, as the store trap spells it.
    pub(super) name: &'static str,
}

/// The narrow store policy for an ABI kind code, or `None` for the dense kinds
/// whose stores `store_int_cell` already narrows. The codes mirror
/// `abi::device::TENSOR_KIND_I8/I16/U16`: signed narrow elements keep the
/// sign-extended `i64` carrier so reductions widen every term, and the width
/// applies once where the finished cell lands (ruling 17).
pub(super) fn narrow_store(code: i64) -> Option<NarrowStore> {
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
pub(crate) unsafe fn index_list(list: *mut List, invalid_error: &'static str) -> Vec<i64> {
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
pub(super) unsafe fn cells_of(list: *mut List) -> Vec<(i32, i64)> {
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
pub(super) unsafe fn register_packed(
    arena: *const Arena,
    packed: PackedTensor,
    extra_roots: &[i64],
) -> i64 {
    // SAFETY: live arena; the borrow ends before the registration mutates.
    unsafe { host(arena) }.collect_if_due(extra_roots);
    unsafe { host(arena) }.register(TensorSlot::Packed(packed))
}
