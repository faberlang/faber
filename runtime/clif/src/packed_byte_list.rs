//! Packed 1-byte-per-element `list<b8>` runtime carrier (#241, #645).
//!
//! Layout is a 24-byte `#[repr(C)]` [`ArenaBuf<u8>`] header with 1 byte per
//! capacity slot, zero per-element tags, and zero `wide_storage` header,
//! matching [`FaberClifPackedByteListHeader`]. The public polymorphic list ABI
//! ([`crate::List`] / `FaberClifListHeader`) remains unchanged alongside this
//! carrier.

use radix_runtime_contract::clif_shapes::FaberClifPackedByteListHeader;
use radix_runtime_contract::trap::text::window_inside;
use radix_runtime_contract::trap::{Trap, TrapKind};

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::interval::{interval_parts, interval_stride};
use crate::list::{
    ByteListCarrier, ByteListView, ByteView, LIST_CAPACITY_HINT_MAX, List, clamp_range,
    decode_bytes_to_text, list_ref,
};
use crate::numeric::{decode_scalar_pattern, encode_scalar_bytes, rewidth_byte_slice};
use crate::text::text_new;
use crate::values::{Present, TAG_BITS, packed_bytes_text_with};
use crate::{emit, exact_trap, exit_contract_trap, index_out_of_bounds, window_trap_if_negative};

/// 24-byte header for a packed `list<b8>` / `bytes` value (1 byte per element).
#[repr(C)]
pub struct PackedByteList {
    pub(crate) items: ArenaBuf<u8>,
}

// Pin the layout against both raw offsets and the contract shape header.
const _: () = {
    assert!(std::mem::size_of::<PackedByteList>() == 24);
    assert!(std::mem::align_of::<PackedByteList>() == 8);
    assert!(
        std::mem::size_of::<PackedByteList>()
            == std::mem::size_of::<FaberClifPackedByteListHeader>()
    );
    assert!(
        std::mem::align_of::<PackedByteList>()
            == std::mem::align_of::<FaberClifPackedByteListHeader>()
    );
    assert!(std::mem::offset_of!(PackedByteList, items) == 0);
    assert!(
        std::mem::offset_of!(ArenaBuf<u8>, items)
            == std::mem::offset_of!(FaberClifPackedByteListHeader, items)
    );
    assert!(
        std::mem::offset_of!(ArenaBuf<u8>, length)
            == std::mem::offset_of!(FaberClifPackedByteListHeader, len)
    );
    assert!(
        std::mem::offset_of!(ArenaBuf<u8>, capacity)
            == std::mem::offset_of!(FaberClifPackedByteListHeader, capacity)
    );
};

/// # Safety
/// `handle` must be a live handle returned by the packed byte-list constructors.
pub(crate) unsafe fn packed_ref<'a>(handle: *const PackedByteList) -> &'a PackedByteList {
    unsafe { &*handle }
}

/// # Safety
/// As [`packed_ref`], and no other reference to the list is live.
pub(crate) unsafe fn packed_mut<'a>(handle: *mut PackedByteList) -> &'a mut PackedByteList {
    unsafe { &mut *handle }
}

/// Borrow the initialized bytes of a packed byte list, or `&[]` when null.
///
/// # Safety
/// `handle` must be null or a live `PackedByteList`.
pub unsafe fn packed_bytes<'a>(handle: *const PackedByteList) -> &'a [u8] {
    unsafe { handle.as_ref() }.map_or(&[], |list| list.items.as_slice())
}

/// Why borrowing raw bytes from a [`ByteListCarrier`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteCarrierError {
    /// The carrier kind is unknown or its handle is null.
    InvalidCarrier,
    /// A `List` or `Window` cell payload falls outside `0..=255`.
    NotAByte,
}

/// Borrow raw bytes from an immutable [`ByteListCarrier`] without expanding
/// compact `TEXT` or `PACKED` backings into a polymorphic `List`.
///
/// `LIST` and `WINDOW` backings are compacted directly into a 1 B/byte `Vec<u8>`.
///
/// # Safety
/// `carrier_kind` and `handle` must identify a live immutable backing for `'a`.
pub unsafe fn byte_list_carrier_bytes<'a>(
    carrier_kind: i64,
    handle: *const u8,
) -> Result<std::borrow::Cow<'a, [u8]>, ByteCarrierError> {
    let Some(view) = (unsafe {
        ByteListCarrier {
            kind: carrier_kind,
            handle,
        }
        .view()
    }) else {
        return Err(ByteCarrierError::InvalidCarrier);
    };
    let items = match view {
        ByteListView::Text(bytes) | ByteListView::Packed(bytes) => {
            return Ok(std::borrow::Cow::Borrowed(bytes));
        }
        ByteListView::List(list) => list.items.as_slice(),
        ByteListView::Window(items) => items,
    };
    let mut bytes = Vec::with_capacity(items.len());
    for &(_, bits) in items {
        bytes.push(u8::try_from(bits).map_err(|_| ByteCarrierError::NotAByte)?);
    }
    Ok(std::borrow::Cow::Owned(bytes))
}

/// Allocate a packed byte list populated directly from `bytes` (single 1 B/byte copy).
pub(crate) fn packed_new_from(arena: *const Arena, bytes: &[u8]) -> *mut PackedByteList {
    arena.put(PackedByteList {
        items: ArenaBuf::from_slice(arena, bytes),
    })
}

#[cfg(target_endian = "little")]
fn packed_byte_list_from_le_words<T: Copy>(
    arena: &Arena,
    words: &[T],
) -> Option<*mut PackedByteList> {
    const { assert!(size_of::<T>() == 4) };
    let byte_len = words.len().checked_mul(4)?;
    isize::try_from(byte_len).ok()?;
    let arena_ptr: *const Arena = arena;
    if byte_len == 0 {
        return Some(packed_new_from(arena_ptr, &[]));
    }
    let mut items: ArenaBuf<u8> = ArenaBuf::with_capacity(arena_ptr, byte_len);
    // SAFETY: `words` holds `byte_len` contiguous initialized bytes, `items` has
    // exact capacity `byte_len`, and the fresh arena buffer cannot overlap `words`.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), items.items, byte_len);
    }
    items.length = byte_len;
    Some(arena_ptr.put(PackedByteList { items }))
}

/// Allocate a fresh [`PackedByteList`] sized for exactly `elem_count * 4` bytes
/// and encode each 32-bit word yielded by `words` directly into the arena buffer.
///
/// If `words` yields fewer than `elem_count` items, the returned length stops
/// at the bytes actually written so uninitialized memory is never exposed.
/// Returns `None` if `elem_count * 4` overflows `isize`.
pub fn packed_byte_list_from_four_byte_words(
    arena: &Arena,
    elem_count: usize,
    big_endian: bool,
    words: impl Iterator<Item = u32>,
) -> Option<*mut PackedByteList> {
    let byte_len = elem_count.checked_mul(4)?;
    isize::try_from(byte_len).ok()?;
    let arena_ptr: *const Arena = arena;
    if byte_len == 0 {
        return Some(packed_new_from(arena_ptr, &[]));
    }
    let mut items: ArenaBuf<u8> = ArenaBuf::with_capacity(arena_ptr, byte_len);
    let mut written = 0_usize;
    for word in words.take(elem_count) {
        let bytes = if big_endian {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        // SAFETY: `items` has capacity `byte_len == elem_count * 4`, and
        // `written <= (elem_count - 1) * 4`, so `written..written + 4` is in bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), items.items.add(written), 4);
        }
        written += 4;
    }
    items.length = written;
    Some(arena_ptr.put(PackedByteList { items }))
}

/// Encode a slice of 32-bit unsigned words directly into an exact-sized [`PackedByteList`].
///
/// Returns `None` if `words.len() * 4` overflows `isize`.
pub fn packed_byte_list_from_u32_bytes(
    arena: &Arena,
    words: &[u32],
    big_endian: bool,
) -> Option<*mut PackedByteList> {
    #[cfg(target_endian = "little")]
    if !big_endian {
        return packed_byte_list_from_le_words(arena, words);
    }
    packed_byte_list_from_four_byte_words(arena, words.len(), big_endian, words.iter().copied())
}

/// Encode a slice of 32-bit signed words directly into an exact-sized [`PackedByteList`].
///
/// Returns `None` if `words.len() * 4` overflows `isize`.
pub fn packed_byte_list_from_i32_bytes(
    arena: &Arena,
    words: &[i32],
    big_endian: bool,
) -> Option<*mut PackedByteList> {
    #[cfg(target_endian = "little")]
    if !big_endian {
        return packed_byte_list_from_le_words(arena, words);
    }
    packed_byte_list_from_four_byte_words(
        arena,
        words.len(),
        big_endian,
        words.iter().map(|&word| word.cast_unsigned()),
    )
}

/// Encode a slice of `f32` values directly into an exact-sized [`PackedByteList`], preserving
/// the runtime's existing `f64`-carrier to binary32 bit-conversion rules.
///
/// Returns `None` if `values.len() * 4` overflows `isize`.
pub fn packed_byte_list_from_f32_bytes(
    arena: &Arena,
    values: &[f32],
    big_endian: bool,
) -> Option<*mut PackedByteList> {
    packed_byte_list_from_four_byte_words(
        arena,
        values.len(),
        big_endian,
        values
            .iter()
            .map(|&value| crate::numeric::f32_bits_from_carrier(f64::from(value).to_bits())),
    )
}

/// Allocate an exact-sized zero-filled [`PackedByteList`] for `elem_count` 4-byte elements.
///
/// Returns `None` if `elem_count * 4` overflows `isize`.
pub fn packed_byte_list_zeroed_four_byte(
    arena: &Arena,
    elem_count: usize,
) -> Option<*mut PackedByteList> {
    let byte_len = elem_count.checked_mul(4)?;
    isize::try_from(byte_len).ok()?;
    let arena_ptr: *const Arena = arena;
    let items = if byte_len == 0 {
        ArenaBuf::new()
    } else {
        let mut buf: ArenaBuf<u8> = ArenaBuf::with_capacity(arena_ptr, byte_len);
        // SAFETY: `buf.items` has exact capacity `byte_len`.
        unsafe {
            std::ptr::write_bytes(buf.items, 0, byte_len);
        }
        buf.length = byte_len;
        buf
    };
    Some(arena_ptr.put(PackedByteList { items }))
}

/// Lexicographic unsigned-byte comparison of two packed byte lists.
pub(crate) fn packed_order(left: &PackedByteList, right: &PackedByteList) -> std::cmp::Ordering {
    left.items.as_slice().cmp(right.items.as_slice())
}

/// Structural equality of two packed byte lists.
pub(crate) fn packed_eq(left: &PackedByteList, right: &PackedByteList) -> bool {
    left.items.as_slice() == right.items.as_slice()
}

/// Expand raw bytes into a polymorphic `List` of `(TAG_BITS, byte)` cells in one arena allocation.
pub(crate) fn packed_to_list_handle(arena: *const Arena, bytes: &[u8]) -> *mut List {
    let mut items = ArenaBuf::<(i32, i64)>::with_capacity(arena, bytes.len());
    // SAFETY: `items` was allocated with exact capacity `bytes.len()`.
    unsafe {
        for (slot, &byte) in bytes.iter().enumerate() {
            items.items.add(slot).write((TAG_BITS, i64::from(byte)));
        }
    }
    items.length = bytes.len();
    arena.put(List {
        items,
        wide_storage: ArenaBuf::new(),
    })
}

/// Compact a polymorphic `List` of byte-valued cells into a 1 B/byte `PackedByteList`.
///
/// # Safety
/// `list` must be a live runtime `List`.
pub(crate) unsafe fn packed_from_list_handle(
    arena: *const Arena,
    list: *const List,
) -> *mut PackedByteList {
    let src = unsafe { list_ref(list) }.items.as_slice();
    let mut items = ArenaBuf::<u8>::with_capacity(arena, src.len());
    // SAFETY: `items` was allocated with exact capacity `src.len()`.
    unsafe {
        for (slot, &(_, bits)) in src.iter().enumerate() {
            items.items.add(slot).write(bits as u8);
        }
    }
    items.length = src.len();
    arena.put(PackedByteList { items })
}

/// Allocate an empty packed byte list (0 element bytes until the first push).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_byte_list_new(arena: *const Arena) -> *mut PackedByteList {
    arena.put(PackedByteList {
        items: ArenaBuf::new(),
    })
}

/// Allocate an empty packed byte list with room hinted for `capacity` bytes.
/// Negative hints reserve nothing; oversized hints clamp to [`LIST_CAPACITY_HINT_MAX`].
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_byte_list_with_capacity(
    arena: *const Arena,
    capacity: i64,
) -> *mut PackedByteList {
    let capacity = usize::try_from(capacity)
        .unwrap_or(0)
        .min(LIST_CAPACITY_HINT_MAX);
    arena.put(PackedByteList {
        items: ArenaBuf::with_capacity(arena, capacity),
    })
}

/// Clone a packed byte list into a fresh 1 B/byte arena allocation.
///
/// # Safety
/// `list` must be a live handle returned by the packed byte-list constructors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_clone(
    arena: *const Arena,
    list: *const PackedByteList,
) -> *mut PackedByteList {
    packed_new_from(arena, unsafe { packed_ref(list) }.items.as_slice())
}

/// Allocate a packed byte list filled with `count` copies of `byte`.
/// Negative counts produce an empty list.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_byte_list_repeat(
    arena: *const Arena,
    byte: u8,
    count: i64,
) -> *mut PackedByteList {
    let count = usize::try_from(count).unwrap_or(0);
    arena.put(PackedByteList {
        items: ArenaBuf::filled(arena, count, byte),
    })
}

/// Expand a packed byte list into a polymorphic `List` of `(TAG_BITS, byte)` cells.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_to_list(
    arena: *const Arena,
    list: *const PackedByteList,
) -> *mut List {
    packed_to_list_handle(arena, unsafe { packed_ref(list) }.items.as_slice())
}

/// Compact a polymorphic `List` of byte cells into a 1 B/byte `PackedByteList`.
///
/// # Safety
/// `list` must be a live runtime `List`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_from_list(
    arena: *const Arena,
    list: *const List,
) -> *mut PackedByteList {
    unsafe { packed_from_list_handle(arena, list) }
}

/// Number of bytes in a packed byte list, saturated at `i64::MAX`.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_len(
    _arena: *const Arena,
    list: *const PackedByteList,
) -> i64 {
    i64::try_from(unsafe { packed_ref(list) }.items.len()).unwrap_or(i64::MAX)
}

/// Read the byte at `index` zero-extended to `i64`; out-of-range indices trap
/// identically to `__faber_clif_v1_list_get`.
///
/// # Safety
/// `list` must be a live handle returned by the packed byte-list constructors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_get(
    _arena: *const Arena,
    list: *const PackedByteList,
    index: i64,
) -> i64 {
    let list = unsafe { packed_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some(byte) => i64::from(byte),
        None => index_out_of_bounds(index),
    }
}

/// Read the byte at `index` as a boxed `(TAG_BITS, byte)` optional, or null when out of range.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_get_opt(
    arena: *const Arena,
    list: *const PackedByteList,
    index: i64,
) -> *const Present {
    let list = unsafe { packed_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some(byte) => arena.put(Present {
            tag: TAG_BITS,
            bits: i64::from(byte),
        }),
        None => std::ptr::null(),
    }
}

/// Overwrite the byte at `index`; out-of-range indices trap identically to `__faber_clif_v1_list_set`.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_set(
    _arena: *const Arena,
    list: *mut PackedByteList,
    index: i64,
    byte: u8,
) {
    let list = unsafe { packed_mut(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get_mut(at))
    {
        Some(slot) => *slot = byte,
        None => index_out_of_bounds(index),
    }
}

/// Append one byte to a packed byte list, growing geometrically inside `arena`.
///
/// Generated code handles the `length < capacity` fast path inline and calls
/// this helper only on the cold growth edge.
///
/// # Safety
/// `list` must be a live handle returned by the packed byte-list constructors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_push(
    arena: *const Arena,
    list: *mut PackedByteList,
    byte: u8,
) {
    unsafe { packed_mut(list) }.items.push(arena, byte);
}

/// Remove and return the last byte as a boxed optional, or null if empty.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_pop(
    arena: *const Arena,
    list: *mut PackedByteList,
) -> *const Present {
    match unsafe { packed_mut(list) }.items.pop() {
        Some(byte) => arena.put(Present {
            tag: TAG_BITS,
            bits: i64::from(byte),
        }),
        None => std::ptr::null(),
    }
}

/// Append all bytes from `source` onto `list`. Safe when `list == source`.
///
/// # Safety
/// Both `list` and `source` must be live `PackedByteList` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_extend(
    arena: *const Arena,
    list: *mut PackedByteList,
    source: *const PackedByteList,
) {
    if std::ptr::eq(list.cast_const(), source) {
        let copy = unsafe { packed_ref(source) }.items.as_slice().to_vec();
        unsafe { packed_mut(list) }
            .items
            .extend_from_slice(arena, &copy);
        return;
    }
    let src = unsafe { packed_ref(source) }.items.as_slice();
    unsafe { packed_mut(list) }
        .items
        .extend_from_slice(arena, src);
}

/// Append all bytes from any immutable [`ByteListCarrier`] (`LIST`, `TEXT`, `WINDOW`, or `PACKED`)
/// onto `list`.
///
/// # Safety
/// `list` must be a live `PackedByteList`, and `kind`/`handle` must identify a live immutable
/// byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_extend_carrier(
    arena: *const Arena,
    list: *mut PackedByteList,
    kind: i64,
    handle: *const u8,
) {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    let dest = unsafe { packed_mut(list) };
    match view {
        ByteListView::Text(bytes) | ByteListView::Packed(bytes) => {
            if kind == ByteListCarrier::PACKED && std::ptr::eq(list.cast_const().cast(), handle) {
                let copy = bytes.to_vec();
                dest.items.extend_from_slice(arena, &copy);
            } else {
                dest.items.extend_from_slice(arena, bytes);
            }
        }
        ByteListView::List(_) | ByteListView::Window(_) => {
            let add_len = view.len();
            dest.items.reserve(arena, dest.items.len() + add_len);
            for byte in view.bytes() {
                dest.items.push(arena, byte as u8);
            }
        }
    }
}

/// Concatenate two packed byte lists into a fresh 1 B/byte allocation.
///
/// # Safety
/// Both `left` and `right` must be live `PackedByteList` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_concat(
    arena: *const Arena,
    left: *const PackedByteList,
    right: *const PackedByteList,
) -> *mut PackedByteList {
    let a = unsafe { packed_ref(left) }.items.as_slice();
    let b = unsafe { packed_ref(right) }.items.as_slice();
    let mut items = ArenaBuf::with_capacity(arena, a.len() + b.len());
    items.extend_from_slice(arena, a);
    items.extend_from_slice(arena, b);
    arena.put(PackedByteList { items })
}

/// Return a fresh packed byte list with `byte` appended, leaving `list` unchanged.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_append_immutable(
    arena: *const Arena,
    list: *const PackedByteList,
    byte: u8,
) -> *mut PackedByteList {
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let mut items = ArenaBuf::with_capacity(arena, src.len() + 1);
    items.extend_from_slice(arena, src);
    items.push(arena, byte);
    arena.put(PackedByteList { items })
}

/// Return a fresh packed byte list covering the clamped range `start..end`.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_slice(
    arena: *const Arena,
    list: *const PackedByteList,
    start: i64,
    end: i64,
) -> *mut PackedByteList {
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let (start, end) = clamp_range(start, end, src.len());
    packed_new_from(arena, &src[start..end])
}

/// Return a fresh packed byte list selected by `interval`; out-of-bounds intervals trap.
///
/// # Safety
/// `list` must be a live `PackedByteList` and `interval` a live interval `List`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_range(
    arena: *const Arena,
    list: *const PackedByteList,
    interval: *const List,
) -> *mut PackedByteList {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = usize::try_from(unsafe { interval_stride(interval) }).unwrap_or(usize::MAX);
    window_trap_if_negative(start, end);
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let (start, end) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    match window_inside(start, end, src.len()) {
        Some((start, end)) if stride == 1 => packed_new_from(arena, &src[start..end]),
        Some((start, end)) => {
            let selected: Vec<u8> = src[start..end].iter().step_by(stride).copied().collect();
            packed_new_from(arena, &selected)
        }
        None => exit_contract_trap(
            Trap::ListWindowOutOfBounds {
                start,
                end,
                len: src.len(),
            },
            TrapKind::ProgramLogic,
        ),
    }
}

/// Return a fresh packed byte list window: mode `0` take, `1` take-last, otherwise drop-first.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_window(
    arena: *const Arena,
    list: *const PackedByteList,
    mode: i32,
    count: i64,
) -> *mut PackedByteList {
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let length = src.len();
    let count = usize::try_from(count).unwrap_or(0);
    let (start, end) = match mode {
        0 => (0, count.min(length)),
        1 => (length.saturating_sub(count), length),
        _ => (count.min(length), length),
    };
    packed_new_from(arena, &src[start..end])
}

/// Reverse a packed byte list in place.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_reverse_in_place(
    _arena: *const Arena,
    list: *mut PackedByteList,
) {
    unsafe { packed_mut(list) }.items.reverse();
}

/// Return a reversed copy of a packed byte list.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_reversed(
    arena: *const Arena,
    list: *const PackedByteList,
) -> *mut PackedByteList {
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let mut items = ArenaBuf::<u8>::with_capacity(arena, src.len());
    // SAFETY: `items` covers `src.len()` bytes.
    unsafe {
        for (slot, &byte) in src.iter().rev().enumerate() {
            items.items.add(slot).write(byte);
        }
    }
    items.length = src.len();
    arena.put(PackedByteList { items })
}

/// Remove and return the first byte as a boxed optional, or null if empty.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_remove_first(
    arena: *const Arena,
    list: *mut PackedByteList,
) -> *const Present {
    let items = &mut unsafe { packed_mut(list) }.items;
    if items.is_empty() {
        std::ptr::null()
    } else {
        let byte = items.remove(0);
        arena.put(Present {
            tag: TAG_BITS,
            bits: i64::from(byte),
        })
    }
}

/// Remove and return the last byte as a boxed optional, or null if empty.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_remove_last(
    arena: *const Arena,
    list: *mut PackedByteList,
) -> *const Present {
    unsafe { __faber_clif_v1_packed_byte_list_pop(arena, list) }
}

/// Return an ascending sorted copy of a packed byte list.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_sorted(
    arena: *const Arena,
    list: *const PackedByteList,
) -> *mut PackedByteList {
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let copy = packed_new_from(arena, src);
    unsafe { packed_mut(copy) }
        .items
        .as_mut_slice()
        .sort_unstable();
    copy
}

/// Test whether `byte` (matched as a zero-extended `0..=255` value) occurs in `list`.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_contains(
    _arena: *const Arena,
    list: *const PackedByteList,
    byte: i64,
) -> i8 {
    let found = u8::try_from(byte).is_ok_and(|target| {
        unsafe { packed_ref(list) }
            .items
            .as_slice()
            .contains(&target)
    });
    i8::from(found)
}

/// Return the first zero-based index of `byte` (`0..=255`), or `-1` when absent.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_index_of(
    _arena: *const Arena,
    list: *const PackedByteList,
    byte: i64,
) -> i64 {
    let Ok(target) = u8::try_from(byte) else {
        return -1;
    };
    unsafe { packed_ref(list) }
        .items
        .as_slice()
        .iter()
        .position(|&candidate| candidate == target)
        .and_then(|pos| i64::try_from(pos).ok())
        .unwrap_or(-1)
}

/// Three-way lexicographic unsigned-byte comparison: `-1`, `0`, or `1`.
///
/// # Safety
/// Both `left` and `right` must be live `PackedByteList` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_compare(
    _arena: *const Arena,
    left: *const PackedByteList,
    right: *const PackedByteList,
) -> i64 {
    packed_order(unsafe { packed_ref(left) }, unsafe { packed_ref(right) }) as i64
}

/// Structural equality of two packed byte lists (`1` or `0`).
///
/// # Safety
/// Both `left` and `right` must be live `PackedByteList` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_eq(
    _arena: *const Arena,
    left: *const PackedByteList,
    right: *const PackedByteList,
) -> i8 {
    i8::from(packed_eq(unsafe { packed_ref(left) }, unsafe {
        packed_ref(right)
    }))
}

/// Print one packed byte-list line.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_print(
    _arena: *const Arena,
    stream: i32,
    list: *const PackedByteList,
    dynamic: i32,
) {
    emit(
        stream,
        &packed_bytes_text_with(unsafe { packed_ref(list) }, dynamic != 0),
    );
}

/// Render a packed byte list as a runtime text handle.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_to_text(
    arena: *const Arena,
    list: *const PackedByteList,
    dynamic: i32,
) -> *const u8 {
    let rendered = packed_bytes_text_with(unsafe { packed_ref(list) }, dynamic != 0);
    text_new(arena, rendered.as_bytes())
}

/// Decode a packed byte list to text using `mode` (`1` ASCII, `8` UTF-8, `16` UTF-16,
/// otherwise UTF-32); returns null on invalid input.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_decode(
    arena: *const Arena,
    list: *const PackedByteList,
    mode: i32,
) -> *const u8 {
    decode_bytes_to_text(arena, unsafe { packed_ref(list) }.items.as_slice(), mode)
}

/// Decode a scalar from the leading `width` bytes of a packed byte list using the
/// shared `LIST_READ_SCALAR` flag contract.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_read_scalar(
    _arena: *const Arena,
    list: *const PackedByteList,
    width: i32,
    flags: i32,
) -> i64 {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let src = unsafe { packed_ref(list) }.items.as_slice();
    let mut bytes = [0_u8; 8];
    let count = width.min(src.len());
    bytes[..count].copy_from_slice(&src[..count]);
    decode_scalar_pattern(&bytes[..width], flags)
}

/// Encode a single scalar directly onto a packed byte list without intermediate allocations.
///
/// # Safety
/// `arena` and `list` must be live runtime objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_append_encoded_bytes(
    arena: *const Arena,
    list: *mut PackedByteList,
    bits: i64,
    width: i32,
    flags: i32,
) -> *mut PackedByteList {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut bytes = Vec::with_capacity(width);
    encode_scalar_bytes(bits, width, flags, &mut bytes);
    unsafe { packed_mut(list) }
        .items
        .extend_from_slice(arena, &bytes);
    list
}

/// Encode a single scalar directly into a fresh 1 B/byte packed byte list.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_byte_list_scalar_bytes(
    arena: *const Arena,
    bits: i64,
    width: i32,
    flags: i32,
) -> *mut PackedByteList {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut bytes = Vec::with_capacity(width);
    encode_scalar_bytes(bits, width, flags, &mut bytes);
    packed_new_from(arena, &bytes)
}

/// Encode every element of `list` directly into a fresh 1 B/byte packed byte list.
///
/// # Safety
/// `list` must be a live runtime `List`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_encode_bytes(
    arena: *const Arena,
    list: *const List,
    width: i32,
    flags: i32,
) -> *mut PackedByteList {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let src = unsafe { list_ref(list) }.items.as_slice();
    let mut bytes = Vec::with_capacity(src.len() * width);
    for &(_, bits) in src {
        encode_scalar_bytes(bits, width, flags, &mut bytes);
    }
    packed_new_from(arena, &bytes)
}

/// Regroup a packed byte list into `to`-bit elements; returns null when the byte count
/// does not divide evenly into target elements.
///
/// # Safety
/// `list` must be a live `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_rewidth(
    arena: *const Arena,
    list: *const PackedByteList,
    to: i32,
    flags: i32,
) -> *mut List {
    rewidth_byte_slice(
        arena,
        unsafe { packed_ref(list) }.items.as_slice(),
        to,
        flags,
    )
}

/// Create a zero-copy checked [`ByteView`] over a packed byte list, or return null when
/// the requested window is out of bounds.
///
/// Packed buffers use `ArenaBuf<u8>` allocations, not the list-buffer recycling
/// pool used by `List`'s tagged-cell buffers. Growth allocates and copies instead
/// of returning the old buffer to that pool, so no `disqualify_list_buf` call is
/// needed. The view retains the source descriptor and reads its current buffer.
///
/// # Safety
/// `arena` must be live. `source` must point to a live `PackedByteList` that remains
/// immutable while the view is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_view(
    arena: *const Arena,
    source: *const PackedByteList,
    start: i64,
    size: i64,
) -> *const ByteView {
    let (Ok(start), Ok(size)) = (usize::try_from(start), usize::try_from(size)) else {
        return std::ptr::null();
    };
    let Some(source_ref) = (unsafe { source.as_ref() }) else {
        return std::ptr::null();
    };
    let len = source_ref.items.len();
    if start > len || size > len - start {
        return std::ptr::null();
    }
    ByteView::from_packed(arena, source, start, size)
}

#[cfg(test)]
#[path = "packed_byte_list_test.rs"]
mod packed_byte_list_test;
