//! Arena-backed runtime lists, borrowed byte-list views, sorting, and reductions.

use radix_runtime_contract::clif_shapes::{FaberClifListCell, FaberClifListHeader};
use radix_runtime_contract::trap::text::{self as trap_text, window_inside};
use radix_runtime_contract::trap::{Trap, TrapKind};

use crate::arena::{
    Arena, ArenaBuf, ArenaPointer, LIST_BUF_MAX_CAP, LIST_BUF_MIN_CAP, arena_ref, list_buf_class,
    out_of_memory,
};
use crate::interval::{interval_parts, interval_stride};
use crate::map::{Map, map_find_hashed, map_index_insert, map_key_hash, rebase_map_entries};
use crate::numeric::return_wide;
use crate::packed_byte_list::{PackedByteList, packed_new_from, packed_ref};
use crate::text::{text_bytes, text_new};
use crate::values::{
    Present, TAG_BITS, TAG_BOOL, TAG_FLOAT, TAG_INT, TAG_LIST, TAG_OPT, TAG_U64, TAG_WIDE_BITS,
    TAG_WIDE_INT, element_equal, element_order, is_bits_tag, is_float_tag, list_text_with,
    present_box,
};
use crate::wide_limbs::{
    append_to_storage, rebase_wide_ptr, try_overwrite_in_place, wide_handle_words,
};
use crate::{
    emit, exact_trap, exit_contract_trap, index_out_of_bounds, window_trap_if_negative, with_tokens,
};

/// A runtime list: tagged 64-bit elements (see `abi::TAG_*` in the generator),
/// plus list-owned contiguous wide-limb storage for fixed-width elements (`W > 64`).
///
/// The leading `items` buffer is the [`FaberClifListHeader`] prefix generated code
/// reads to load and store cells inline; the tuple cells below carry the
/// [`FaberClifListCell`] layout, pinned by the assertions in this module.
#[repr(C)]
pub struct List {
    pub(crate) items: ArenaBuf<(i32, i64)>,
    pub(crate) wide_storage: ArenaBuf<u64>,
}

// Pin the contract, the tuple cells the runtime stores, and the two buffer headers.
const _: () = {
    assert!(std::mem::size_of::<FaberClifListCell>() == 16);
    assert!(std::mem::align_of::<FaberClifListCell>() == 8);
    assert!(std::mem::offset_of!(FaberClifListCell, tag) == 0);
    assert!(std::mem::offset_of!(FaberClifListCell, _pad) == 4);
    assert!(std::mem::offset_of!(FaberClifListCell, bits) == 8);
    // The runtime stores `(i32, i64)` cells; their layout must stay byte-identical
    // to the contract cell so generated code can read `bits` at its fixed offset.
    assert!(std::mem::size_of::<(i32, i64)>() == std::mem::size_of::<FaberClifListCell>());
    assert!(std::mem::align_of::<(i32, i64)>() == std::mem::align_of::<FaberClifListCell>());
    assert!(std::mem::offset_of!((i32, i64), 0) == std::mem::offset_of!(FaberClifListCell, tag));
    assert!(std::mem::offset_of!((i32, i64), 1) == std::mem::offset_of!(FaberClifListCell, bits));
    assert!(std::mem::size_of::<List>() == std::mem::size_of::<FaberClifListHeader>());
    assert!(
        std::mem::offset_of!(List, items) + std::mem::offset_of!(ArenaBuf<(i32, i64)>, items)
            == std::mem::offset_of!(FaberClifListHeader, items)
    );
    assert!(
        std::mem::offset_of!(List, items) + std::mem::offset_of!(ArenaBuf<(i32, i64)>, length)
            == std::mem::offset_of!(FaberClifListHeader, len)
    );
    assert!(
        std::mem::offset_of!(List, items) + std::mem::offset_of!(ArenaBuf<(i32, i64)>, capacity)
            == std::mem::offset_of!(FaberClifListHeader, capacity)
    );
    assert!(
        std::mem::offset_of!(List, wide_storage) + std::mem::offset_of!(ArenaBuf<u64>, items)
            == std::mem::offset_of!(FaberClifListHeader, wide_storage)
    );
    assert!(
        std::mem::offset_of!(List, wide_storage) + std::mem::offset_of!(ArenaBuf<u64>, length)
            == std::mem::offset_of!(FaberClifListHeader, wide_len)
    );
    assert!(
        std::mem::offset_of!(List, wide_storage) + std::mem::offset_of!(ArenaBuf<u64>, capacity)
            == std::mem::offset_of!(FaberClifListHeader, wide_capacity)
    );
};

/// Arena-owned descriptor for a checked, non-owning window into a byte list.
/// Its length is also retained for use as an immutable byte-list carrier.
pub struct ByteView {
    kind: i64,
    source: *const u8,
    start: usize,
    len: usize,
}

impl ByteView {
    pub(crate) fn from_packed(
        arena: *const Arena,
        source: *const PackedByteList,
        start: usize,
        len: usize,
    ) -> *const Self {
        arena.put(Self {
            kind: ByteListCarrier::PACKED,
            source: source.cast(),
            start,
            len,
        })
    }

    fn get(&self, index: i64) -> Option<i64> {
        let index = usize::try_from(index).ok()?;
        if index >= self.len {
            return None;
        }
        self.view().get(index as i64)
    }

    /// Borrow exactly the visible bytes from the original live backing.
    pub(crate) fn view(&self) -> ByteListView<'_> {
        let end = self.start + self.len;
        match self.kind {
            ByteListCarrier::LIST => {
                // SAFETY: constructors retain the live immutable backing and its kind.
                let source = unsafe { &*self.source.cast::<List>() };
                ByteListView::Window(&source.items[self.start..end])
            }
            ByteListCarrier::TEXT => {
                // SAFETY: the text backing remains live and immutable for the view.
                let bytes = unsafe { text_bytes(self.source) };
                ByteListView::Text(&bytes[self.start..end])
            }
            ByteListCarrier::PACKED => {
                // SAFETY: constructors retain the live immutable packed backing and its kind.
                let source = unsafe { packed_ref(self.source.cast::<PackedByteList>()) };
                ByteListView::Packed(&source.items.as_slice()[self.start..end])
            }
            _ => exact_trap("invalid byte view backing"),
        }
    }
}

/// Construct a window whose bounds were validated against the receiver by MIR.
/// Nested windows retain the original backing rather than the parent descriptor.
///
/// # Safety
/// The carrier must have a valid list, text, or window tag and a live immutable
/// handle. `start` and `size` must be nonnegative and describe a window within
/// its visible bounds. The arena must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_view(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    start: i64,
    size: i64,
) -> *const ByteView {
    let (kind, source, base) = if kind == ByteListCarrier::WINDOW {
        let parent = unsafe { &*handle.cast::<ByteView>() };
        (parent.kind, parent.source, parent.start)
    } else {
        (kind, handle, 0)
    };
    if kind == ByteListCarrier::LIST {
        if let Some(arena_ref) = unsafe { arena.as_ref() } {
            if let Some(source_list) = unsafe { source.cast::<List>().as_ref() } {
                arena_ref.disqualify_list_buf(source_list.items.items.cast());
            }
        }
    }
    arena.put(ByteView {
        kind,
        source,
        start: base + start as usize,
        len: size as usize,
    })
}

/// Create a byte view, or return null when the requested window is out of bounds.
///
/// # Safety
/// `arena` must be live. `source` must point to a live list that remains
/// immutable while the view is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view(
    arena: *const Arena,
    source: *const List,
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
    if let Some(arena_ref) = unsafe { arena.as_ref() } {
        arena_ref.disqualify_list_buf(source_ref.items.items.cast());
    }
    arena.put(ByteView {
        kind: ByteListCarrier::LIST,
        source: source.cast(),
        start,
        len: size,
    })
}

/// Read a byte from a checked view.
///
/// # Safety
/// `view` must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_get(
    _arena: *const Arena,
    view: *const ByteView,
    index: i64,
) -> i64 {
    let view = unsafe { &*view };
    view.get(index)
        .unwrap_or_else(|| index_out_of_bounds(index))
}

/// Decode a scalar from a checked view's window; see the generator's
/// `LIST_READ_SCALAR` for the flag contract and the list twin for the decode.
///
/// The window holds the view type's statically known length, so the generated
/// length check owns the mismatch failure and this read never materializes an
/// intermediate list.
///
/// # Safety
/// `view` must be live; `width` must be in 1..=8 and equal the view's
/// static length on the success path the generator reaches this call on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_read_scalar(
    _arena: *const Arena,
    view: *const ByteView,
    width: i32,
    flags: i32,
) -> i64 {
    let width = width as usize;
    assert!((1..=8).contains(&width), "invalid byte view width");
    let window = unsafe { &*view }.view();
    assert_eq!(width, window.len());
    let mut bytes = [0_u8; 8];
    for (byte, bits) in bytes.iter_mut().zip(window.bytes()) {
        *byte = bits as u8;
    }
    crate::numeric::decode_scalar_pattern(&bytes[..width], flags)
}

/// Copy the checked window into a fresh owned byte list; the view→owned
/// `list<b8>` copy-out. The static length rides the call.
///
/// # Safety
/// `view` must be live and `size` must equal the view's static length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_bytes(
    arena: *const Arena,
    view: *const ByteView,
    size: i64,
) -> *mut List {
    let size = size as usize;
    let window = unsafe { &*view }.view();
    assert_eq!(size, window.len());
    window.slice(arena, 0, size as i64)
}

/// Copy the checked window into a fresh owned packed byte list (1 B/byte).
///
/// # Safety
/// `view` must be live and `size` must equal the view's static length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_packed_bytes(
    arena: *const Arena,
    view: *const ByteView,
    size: i64,
) -> *mut PackedByteList {
    let size = size as usize;
    let window = unsafe { &*view }.view();
    assert_eq!(size, window.len());
    window.slice_packed(arena, 0, size as i64)
}

/// Two-word, non-owning representation reserved for immutable byte-list references.
/// The handle retains its original list, text, or packed layout; copying this value never
/// transfers ownership.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ByteListCarrier {
    pub(crate) kind: i64,
    pub(crate) handle: *const u8,
}

#[allow(dead_code)]
impl ByteListCarrier {
    pub(crate) const LIST: i64 = 0;
    pub(crate) const TEXT: i64 = 1;
    pub(crate) const WINDOW: i64 = 2;
    pub(crate) const PACKED: i64 = 3;

    /// Decode a valid live backing handle. Unknown kinds and null handles are rejected.
    ///
    /// # Safety
    ///
    /// The handle must point to a live allocation of the layout selected by `kind`
    /// for the returned view's lifetime, without mutation during that lifetime.
    pub(crate) unsafe fn view<'a>(self) -> Option<ByteListView<'a>> {
        if self.handle.is_null() {
            return None;
        }
        match self.kind {
            Self::LIST => Some(ByteListView::List(unsafe { &*self.handle.cast::<List>() })),
            Self::TEXT => Some(ByteListView::Text(unsafe { text_bytes(self.handle) })),
            Self::WINDOW => {
                let view = unsafe { &*self.handle.cast::<ByteView>() };
                Some(view.view())
            }
            Self::PACKED => {
                let packed = unsafe { packed_ref(self.handle.cast::<PackedByteList>()) };
                Some(ByteListView::Packed(packed.items.as_slice()))
            }
            _ => None,
        }
    }
}

/// Read-only view of existing list cells, text bytes, a cell window, or packed bytes.
/// This internal building block does not own any backing allocation.
#[allow(dead_code)]
pub(crate) enum ByteListView<'a> {
    List(&'a List),
    Text(&'a [u8]),
    Window(&'a [(i32, i64)]),
    Packed(&'a [u8]),
}

#[allow(dead_code)]
impl ByteListView<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::List(list) => list.items.len(),
            Self::Text(bytes) | Self::Packed(bytes) => bytes.len(),
            Self::Window(items) => items.len(),
        }
    }

    pub(crate) fn get(&self, index: i64) -> Option<i64> {
        let index = usize::try_from(index).ok()?;
        match self {
            Self::List(list) => list.items.get(index).map(|(_, bits)| bits),
            Self::Text(bytes) | Self::Packed(bytes) => bytes.get(index).copied().map(i64::from),
            Self::Window(items) => items.get(index).map(|(_, bits)| *bits),
        }
    }

    /// Iterate byte payloads without copying any backing.
    pub(crate) fn bytes(&self) -> impl Iterator<Item = i64> + '_ {
        (0..self.len()).map(|index| match self {
            Self::List(list) => list.items[index].1,
            Self::Text(bytes) | Self::Packed(bytes) => i64::from(bytes[index]),
            Self::Window(items) => items[index].1,
        })
    }

    pub(crate) fn contains(&self, byte: i64) -> bool {
        match self {
            Self::Text(bytes) | Self::Packed(bytes) => {
                u8::try_from(byte).is_ok_and(|target| bytes.contains(&target))
            }
            Self::List(_) | Self::Window(_) => self.bytes().any(|item| item == byte),
        }
    }

    pub(crate) fn compare(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Text(a) | Self::Packed(a), Self::Text(b) | Self::Packed(b)) => a.cmp(b),
            _ => self
                .bytes()
                .map(|byte| u64::from_ne_bytes(byte.to_ne_bytes()))
                .cmp(
                    other
                        .bytes()
                        .map(|byte| u64::from_ne_bytes(byte.to_ne_bytes())),
                ),
        }
    }

    /// Materialize a reversed or sorted byte list, leaving the backing unchanged.
    pub(crate) fn ordered_copy(&self, arena: *const Arena, sorted: bool) -> *mut List {
        let mut items: Vec<_> = self.bytes().map(|byte| (TAG_BITS, byte)).collect();
        if sorted {
            items.sort_by(|a, b| element_order(TAG_BITS, a.1, b.1));
        } else {
            items.reverse();
        }
        list_new_from(arena, &items)
    }

    /// Materialize a reversed or sorted packed byte list (1 B/byte), leaving the backing unchanged.
    ///
    /// Callers guarantee `List`/`Window` carriers hold `b8` cells; payloads narrow to their low byte.
    pub(crate) fn ordered_copy_packed(
        &self,
        arena: *const Arena,
        sorted: bool,
    ) -> *mut PackedByteList {
        let mut bytes: Vec<u8> = match self {
            Self::Text(src) | Self::Packed(src) => src.to_vec(),
            Self::List(_) | Self::Window(_) => self.bytes().map(|b| b as u8).collect(),
        };
        if sorted {
            bytes.sort_unstable();
        } else {
            bytes.reverse();
        }
        packed_new_from(arena, &bytes)
    }

    pub(crate) fn slice(&self, arena: *const Arena, start: i64, end: i64) -> *mut List {
        let (start, end) = clamp_range(start, end, self.len());
        match self {
            Self::List(list) => list_new_from(arena, &list.items[start..end]),
            Self::Window(items) => list_new_from(arena, &items[start..end]),
            Self::Text(bytes) | Self::Packed(bytes) => {
                let mut items = ArenaBuf::with_capacity(arena, end - start);
                for &byte in &bytes[start..end] {
                    items.push(arena, (TAG_BITS, i64::from(byte)));
                }
                arena.put(List {
                    items,
                    wide_storage: ArenaBuf::new(),
                })
            }
        }
    }

    /// Materialize the clamped half-open range into a packed byte list (1 B/byte).
    ///
    /// Callers guarantee `List`/`Window` carriers hold `b8` cells; payloads narrow to their low byte.
    pub(crate) fn slice_packed(
        &self,
        arena: *const Arena,
        start: i64,
        end: i64,
    ) -> *mut PackedByteList {
        let (start, end) = clamp_range(start, end, self.len());
        match self {
            Self::Text(bytes) | Self::Packed(bytes) => packed_new_from(arena, &bytes[start..end]),
            Self::List(list) => {
                let mut items = ArenaBuf::with_capacity(arena, end - start);
                for &(_, bits) in &list.items[start..end] {
                    items.push(arena, bits as u8);
                }
                arena.put(PackedByteList { items })
            }
            Self::Window(window) => {
                let mut items = ArenaBuf::with_capacity(arena, end - start);
                for &(_, bits) in &window[start..end] {
                    items.push(arena, bits as u8);
                }
                arena.put(PackedByteList { items })
            }
        }
    }
}

/// Length of a non-owning byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_len(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> i64 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    i64::try_from(view.len()).unwrap_or(i64::MAX)
}

/// Decode a scalar from a borrowed byte-list carrier without materializing a list.
/// Width and flags have the same contract as `__faber_clif_v1_list_read_scalar`;
/// the caller checks the source length before decoding.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_read_scalar(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
    width: i32,
    flags: i32,
) -> i64 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut bytes = [0_u8; 8];
    for (slot, bits) in bytes.iter_mut().zip(view.bytes()).take(width) {
        *slot = bits.to_le_bytes()[0];
    }
    crate::numeric::decode_scalar_pattern(&bytes[..width], flags)
}

/// Read a byte, using the same index traps as a list read.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_get(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
    index: i64,
) -> i64 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.get(index)
        .unwrap_or_else(|| index_out_of_bounds(index))
}

/// Read a byte as an optional, returning none for an invalid index.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_get_opt(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    index: i64,
) -> *const Present {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    match view.get(index) {
        Some(bits) => arena.put(Present {
            tag: TAG_BITS,
            bits,
        }),
        None => std::ptr::null(),
    }
}

/// Materialize the clamped half-open range of a byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_slice(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.slice(arena, start, end)
}

/// Test membership in a non-owning byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_contains(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
    byte: i64,
) -> i8 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    i8::from(view.contains(byte))
}

/// Compare two byte-list carriers lexicographically.
///
/// # Safety
/// Both kind and handle pairs must identify live immutable byte-list backings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_compare(
    _arena: *const Arena,
    left_kind: i64,
    left: *const u8,
    right_kind: i64,
    right: *const u8,
) -> i64 {
    let Some(left) = (unsafe {
        ByteListCarrier {
            kind: left_kind,
            handle: left,
        }
        .view()
    }) else {
        exact_trap("invalid byte-list carrier");
    };
    let Some(right) = (unsafe {
        ByteListCarrier {
            kind: right_kind,
            handle: right,
        }
        .view()
    }) else {
        exact_trap("invalid byte-list carrier");
    };
    left.compare(&right) as i64
}

/// Materialize a reversed byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_reversed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy(arena, false)
}

/// Materialize a sorted byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_sorted(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy(arena, true)
}

/// Materialize a byte-list carrier with one byte appended.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_appended(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    byte: i64,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    let mut items: Vec<_> = view.bytes().map(|value| (TAG_BITS, value)).collect();
    items.push((TAG_BITS, byte));
    list_new_from(arena, &items)
}

/// Materialize the clamped half-open range of a byte-list carrier into a packed byte list.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_slice_packed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *mut PackedByteList {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.slice_packed(arena, start, end)
}

/// Materialize a reversed byte-list carrier into a packed byte list.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_reversed_packed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut PackedByteList {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy_packed(arena, false)
}

/// Materialize a sorted byte-list carrier into a packed byte list.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_sorted_packed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut PackedByteList {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy_packed(arena, true)
}

/// Materialize a byte-list carrier with one byte appended into a packed byte list.
///
/// Callers guarantee `List`/`Window` carriers hold `b8` cells; payloads narrow to their low byte.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_appended_packed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    byte: i64,
) -> *mut PackedByteList {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    let mut items = ArenaBuf::with_capacity(arena, view.len() + 1);
    match view {
        ByteListView::Text(bytes) | ByteListView::Packed(bytes) => {
            items.extend_from_slice(arena, bytes);
        }
        ByteListView::List(_) | ByteListView::Window(_) => {
            for value in view.bytes() {
                items.push(arena, value as u8);
            }
        }
    }
    items.push(arena, byte as u8);
    arena.put(PackedByteList { items })
}

/// The tagged cells of a runtime list or tuple, in order.
///
/// # Safety
/// `handle` is a live list handle (a `TAG_LIST` or `TAG_TUPLE` payload).
pub unsafe fn list_cells(handle: *const List) -> Vec<(i32, i64)> {
    unsafe { list_ref(handle) }.items.as_slice().to_vec()
}

/// Extract every cell's payload as a byte (`0..=255`) into a compact buffer.
///
/// Cell tags are not restricted, matching dense `list<b8> ↦ tensor` decoding.
/// Returns `None` if any element payload falls outside `u8`.
///
/// # Safety
/// `handle` is a live list handle for the duration of the call.
pub unsafe fn list_bytes(handle: *const List) -> Option<Vec<u8>> {
    // SAFETY: caller holds `handle` live for the call.
    let items = unsafe { list_ref(handle) }.items.as_slice();
    let mut bytes = Vec::with_capacity(items.len());
    for &(_, bits) in items {
        bytes.push(u8::try_from(bits).ok()?);
    }
    Some(bytes)
}

/// # Safety
///
/// `handle` is a list returned by `__faber_clif_v1_list_new` family calls.
pub(crate) unsafe fn list_ref<'a>(handle: *const List) -> &'a List {
    unsafe { &*handle }
}

/// # Safety
///
/// As [`list_ref`], and no other reference to the list is live.
pub(crate) unsafe fn list_mut<'a>(handle: *mut List) -> &'a mut List {
    unsafe { &mut *handle }
}

pub(crate) fn list_new_from(arena: *const Arena, items: &[(i32, i64)]) -> *mut List {
    let mut wide_words = 0_usize;
    for &(tag, bits) in items {
        if tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS {
            wide_words += unsafe { wide_handle_words(bits as *const u8) };
        }
    }
    if wide_words == 0 {
        return arena.put(List {
            items: ArenaBuf::from_slice(arena, items),
            wide_storage: ArenaBuf::new(),
        });
    }
    let mut owned_items = ArenaBuf::with_capacity(arena, items.len());
    let mut wide_storage = ArenaBuf::with_capacity(arena, wide_words);
    for &(tag, bits) in items {
        if tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(arena, &mut wide_storage, bits as *const u8, 0) };
            if let Some(rebase) = rebased {
                for (item_tag, item_bits) in owned_items.as_mut_slice() {
                    if *item_tag == TAG_WIDE_INT || *item_tag == TAG_WIDE_BITS {
                        rebase_wide_ptr(item_bits, rebase);
                    }
                }
            }
            owned_items.push(arena, (tag, slot_ptr as i64));
        } else {
            owned_items.push(arena, (tag, bits));
        }
    }
    arena.put(List {
        items: owned_items,
        wide_storage,
    })
}

/// Allocate a fresh `list<b8>` sized for exactly `elem_count * 4` tagged byte cells
/// and encode each 32-bit word yielded by `words` directly into the arena buffer.
///
/// If `words` yields fewer than `elem_count` items, the returned list length stops
/// at the cells actually written so uninitialized memory is never exposed.
/// Returns `None` if `elem_count * 4` or its cell-buffer byte size overflows.
pub fn list_from_four_byte_words(
    arena: &Arena,
    elem_count: usize,
    big_endian: bool,
    words: impl Iterator<Item = u32>,
) -> Option<*mut List> {
    let byte_len = elem_count.checked_mul(4)?;
    let byte_size = byte_len.checked_mul(size_of::<(i32, i64)>())?;
    isize::try_from(byte_size).ok()?;
    let arena_ptr: *const Arena = arena;
    if byte_len == 0 {
        return Some(list_new_from(arena_ptr, &[]));
    }
    let mut items: ArenaBuf<(i32, i64)> = ArenaBuf::with_capacity(arena_ptr, byte_len);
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
            let dst = items.items.add(written);
            dst.write((TAG_BITS, i64::from(bytes[0])));
            dst.add(1).write((TAG_BITS, i64::from(bytes[1])));
            dst.add(2).write((TAG_BITS, i64::from(bytes[2])));
            dst.add(3).write((TAG_BITS, i64::from(bytes[3])));
        }
        written += 4;
    }
    items.length = written;
    Some(arena_ptr.put(List {
        items,
        wide_storage: ArenaBuf::new(),
    }))
}

/// Encode a slice of 32-bit unsigned words directly into an exact-sized `list<b8>`.
///
/// Returns `None` if `words.len() * 4` or its cell-buffer byte size overflows.
pub fn list_from_u32_bytes(arena: &Arena, words: &[u32], big_endian: bool) -> Option<*mut List> {
    list_from_four_byte_words(arena, words.len(), big_endian, words.iter().copied())
}

/// Encode a slice of `f32` values directly into an exact-sized `list<b8>`, preserving
/// the runtime's existing `f64`-carrier to binary32 bit-conversion rules.
///
/// Returns `None` if `values.len() * 4` or its cell-buffer byte size overflows.
pub fn list_from_f32_bytes(arena: &Arena, values: &[f32], big_endian: bool) -> Option<*mut List> {
    list_from_four_byte_words(
        arena,
        values.len(),
        big_endian,
        values
            .iter()
            .map(|&value| crate::numeric::f32_bits_from_carrier(f64::from(value).to_bits())),
    )
}

/// Build a fresh list of copies of a tagged value, or reject an invalid count.
///
/// Handle-valued cells retain the same handle; they do not copy the referent.
/// This internal building block is not yet exposed to generated code.
#[allow(dead_code)]
pub(crate) fn list_prefilled(
    arena: *const Arena,
    count: i64,
    value: (i32, i64),
) -> Option<*mut List> {
    let count = usize::try_from(count).ok()?;
    let items = ArenaBuf::filled(arena, count, value);
    Some(arena.put(List {
        items,
        wide_storage: ArenaBuf::new(),
    }))
}

/// New empty list.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_new(arena: *const Arena) -> *mut List {
    list_new_from(arena, &[])
}

/// Largest capacity a [`__faber_clif_v1_list_with_capacity`] hint reserves.
/// A list can exceed it: the hint clamps, pushes still grow on demand.
pub(crate) const LIST_CAPACITY_HINT_MAX: usize = 1 << 20;

/// New empty list with room hinted for `capacity` elements.
///
/// The hint is advisory: a negative count reserves nothing and a count above
/// [`LIST_CAPACITY_HINT_MAX`] clamps to it, so a bad hint never fails a run
/// that [`__faber_clif_v1_list_new`] would survive.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_with_capacity(
    arena: *const Arena,
    capacity: i64,
) -> *mut List {
    let capacity = usize::try_from(capacity)
        .unwrap_or(0)
        .min(LIST_CAPACITY_HINT_MAX);
    let items = ArenaBuf::with_capacity(arena, capacity);
    arena.put(List {
        items,
        wide_storage: ArenaBuf::new(),
    })
}

/// New empty list with pre-reserved item capacity and contiguous wide-limb storage (`u64` words).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_new_wide(
    arena: *const Arena,
    item_capacity: i64,
    wide_words: i64,
) -> *mut List {
    let item_cap = usize::try_from(item_capacity)
        .unwrap_or(0)
        .min(LIST_CAPACITY_HINT_MAX);
    let word_cap = usize::try_from(wide_words).unwrap_or(0);
    arena.put(List {
        items: ArenaBuf::with_capacity(arena, item_cap),
        wide_storage: ArenaBuf::with_capacity(arena, word_cap),
    })
}

#[inline]
const fn is_recyclable_int_tag(tag: i32) -> bool {
    tag == TAG_INT || tag == TAG_U64
}

fn next_list_buf_capacity(current: usize, wanted: usize) -> Option<usize> {
    let base = current
        .checked_mul(2)
        .filter(|&doubled| doubled > wanted)
        .unwrap_or(wanted);
    let cap = base.max(LIST_BUF_MIN_CAP).checked_next_power_of_two()?;
    (cap <= LIST_BUF_MAX_CAP).then_some(cap)
}

/// Grow `list.items` for `wanted` cells, recycling the displaced backing buffer
/// within `arena` iff every #236 eligibility and provenance condition holds:
/// 1. `wide_storage` is empty (`length == 0 && capacity == 0`),
/// 2. every existing and incoming cell is `TAG_INT` or `TAG_U64`,
/// 3. any non-empty displaced buffer was issued by this exact `arena`'s pool
///    with matching power-of-two capacity and was never disqualified, and
/// 4. the new power-of-two capacity fits within `LIST_BUF_MIN_CAP..=LIST_BUF_MAX_CAP`.
///
/// Any failed check consumes the provenance entry for `old_ptr`, falls back to
/// generic `ArenaBuf::reserve`, does not recycle `old_ptr`, and does not register
/// the replacement buffer.
fn grow_int_or_fallback(arena: *const Arena, list: &mut List, wanted: usize, incoming_int: bool) {
    let old_ptr = list.items.items;
    let old_cap = list.items.capacity;
    let old_len = list.items.length;
    let owner = arena_ref(arena);

    let wide_empty = list.wide_storage.length == 0 && list.wide_storage.capacity == 0;
    let new_cap = if wide_empty && incoming_int {
        next_list_buf_capacity(old_cap, wanted)
    } else {
        None
    };

    // Always consume any provenance entry for `old_ptr` before deciding whether
    // `fresh` may enter this arena's pool.
    let old_proven = if old_cap == 0 {
        true
    } else {
        let recorded = owner.take_list_buf_provenance(old_ptr.cast());
        recorded == Some(old_cap) && list_buf_class(old_cap).is_some()
    };

    let existing_are_int = if old_proven && new_cap.is_some() {
        list.items
            .as_slice()
            .iter()
            .all(|&(tag, _)| is_recyclable_int_tag(tag))
    } else {
        false
    };

    let Some(new_cap) = new_cap.filter(|_| old_proven && existing_are_int) else {
        list.items.reserve(arena, wanted);
        return;
    };

    let (fresh_ptr, _reused) = owner.alloc_list_buf_slot(new_cap);
    #[cfg(any(test, feature = "test-counters"))]
    {
        let new_bytes = new_cap * size_of::<(i32, i64)>();
        if !_reused {
            if old_cap == 0 {
                owner.record_buf_initial(new_bytes);
            } else {
                owner.record_buf_growth_recycled(new_bytes);
            }
        } else if old_cap > 0 {
            owner.record_buf_reallocation_only();
        }
    }

    // SAFETY: `old_ptr` has not been pushed to any free list yet, so `fresh_ptr`
    // and `old_ptr` are strictly disjoint and both cover `old_len` cells.
    unsafe {
        std::ptr::copy_nonoverlapping(old_ptr, fresh_ptr, old_len);
    }

    // Update the stable list header before releasing the displaced buffer.
    list.items = ArenaBuf {
        items: fresh_ptr,
        length: old_len,
        capacity: new_cap,
    };
    owner.register_list_buf(fresh_ptr.cast(), new_cap);

    if old_cap > 0 {
        // SAFETY: `old_ptr` passed same-arena provenance (removed from
        // `list_buf_live` with matching `old_cap`), is no longer referenced by
        // `list`, and satisfied all #236 eligibility checks.
        unsafe { owner.push_list_buf_free(old_ptr.cast(), old_cap) };
    }
}

/// Append one element.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_push(
    arena: *const Arena,
    list: *mut List,
    tag: i32,
    bits: i64,
) {
    let list = unsafe { list_mut(list) };
    if list.items.length == list.items.capacity {
        let wanted = list
            .items
            .length
            .checked_add(1)
            .unwrap_or_else(|| out_of_memory());
        grow_int_or_fallback(arena, list, wanted, is_recyclable_int_tag(tag));
    }
    // SAFETY: `items` covers `length + 1` elements after growth.
    unsafe { list.items.items.add(list.items.length).write((tag, bits)) };
    list.items.length += 1;
}

/// Append one fixed-width wide element directly into the list's own `wide_storage`
/// without boxing a separate arena object per element.
///
/// # Safety
///
/// `list` is a live runtime list and `src` points to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_push_wide(
    arena: *const Arena,
    list: *mut List,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let list = unsafe { list_mut(list) };
    arena_ref(arena).disqualify_list_buf(list.items.items.cast());
    let dst_bits = u16::try_from(bits).unwrap_or(0);
    let (slot_ptr, rebased) =
        unsafe { append_to_storage(arena, &mut list.wide_storage, src, dst_bits) };
    if let Some(rebase) = rebased {
        for (item_tag, item_bits) in list.items.as_mut_slice() {
            if *item_tag == TAG_WIDE_INT || *item_tag == TAG_WIDE_BITS {
                rebase_wide_ptr(item_bits, rebase);
            }
        }
    }
    list.items.push(arena, (tag, slot_ptr as i64));
}

/// Append every element of `source` to `list`.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_extend(
    arena: *const Arena,
    list: *mut List,
    source: *const List,
) {
    let copied = unsafe { list_ref(source) }.items.as_slice().to_vec();
    let dest = unsafe { list_mut(list) };
    if copied.is_empty() {
        return;
    }
    if !copied
        .iter()
        .any(|&(tag, _)| tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS)
    {
        let wanted = dest
            .items
            .length
            .checked_add(copied.len())
            .unwrap_or_else(|| out_of_memory());
        if wanted > dest.items.capacity {
            let incoming_int = copied.iter().all(|&(tag, _)| is_recyclable_int_tag(tag));
            grow_int_or_fallback(arena, dest, wanted, incoming_int);
        }
        // SAFETY: `dest.items` covers `wanted` elements and `copied` is a disjoint heap buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                copied.as_ptr(),
                dest.items.items.add(dest.items.length),
                copied.len(),
            );
        }
        dest.items.length = wanted;
        return;
    }
    arena_ref(arena).disqualify_list_buf(dest.items.items.cast());
    for (tag, bits) in copied {
        if tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(arena, &mut dest.wide_storage, bits as *const u8, 0) };
            if let Some(rebase) = rebased {
                for (item_tag, item_bits) in dest.items.as_mut_slice() {
                    if *item_tag == TAG_WIDE_INT || *item_tag == TAG_WIDE_BITS {
                        rebase_wide_ptr(item_bits, rebase);
                    }
                }
            }
            dest.items.push(arena, (tag, slot_ptr as i64));
        } else {
            dest.items.push(arena, (tag, bits));
        }
    }
}

/// Number of elements.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_len(_arena: *const Arena, list: *const List) -> i64 {
    i64::try_from(unsafe { list_ref(list) }.items.len()).unwrap_or(i64::MAX)
}

/// Element bits at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_get(
    _arena: *const Arena,
    list: *const List,
    index: i64,
) -> i64 {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((_, bits)) => bits,
        None => index_out_of_bounds(index),
    }
}

/// Address the payload of one `f64` cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_f64_cell(
    arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let items_ptr = list.items.items.cast();
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_FLOAT {
        exact_trap(trap_text::LIST_ELEMENT_NOT_F64);
    }
    if let Some(owner) = unsafe { arena.as_ref() } {
        owner.disqualify_list_buf(items_ptr);
    }
    bits
}

/// Address the payload of one signed `i64` cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_i64_cell(
    arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let items_ptr = list.items.items.cast();
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_INT && *tag != TAG_U64 {
        exact_trap(trap_text::LIST_ELEMENT_NOT_I64);
    }
    if let Some(owner) = unsafe { arena.as_ref() } {
        owner.disqualify_list_buf(items_ptr);
    }
    bits
}

/// Address the payload of one bool cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_bool_cell(
    arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let items_ptr = list.items.items.cast();
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_BOOL {
        exact_trap(trap_text::LIST_ELEMENT_NOT_BOOL);
    }
    if let Some(owner) = unsafe { arena.as_ref() } {
        owner.disqualify_list_buf(items_ptr);
    }
    bits
}

/// Read the element's tag at `index`; an index out of range ends the run.
///
/// The embedder's device bridge reads mixed tagged cells back; generated code
/// itself knows its tags statically and keeps using [`__faber_clif_v1_list_get`].
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_tag(
    _arena: *const Arena,
    list: *const List,
    index: i64,
) -> i32 {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((tag, _)) => tag,
        None => index_out_of_bounds(index),
    }
}

/// Overwrite the element at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_set(
    _arena: *const Arena,
    list: *mut List,
    index: i64,
    tag: i32,
    bits: i64,
) {
    let list = unsafe { list_mut(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get_mut(at))
    {
        Some(slot) => *slot = (tag, bits),
        None => index_out_of_bounds(index),
    }
}

/// Overwrite a wide fixed-width element at `index` in place with zero arena allocation
/// whenever the existing slot already owns a compatible wide buffer.
///
/// # Safety
///
/// `list` is a live runtime list and `src` points to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_set_wide(
    arena: *const Arena,
    list: *mut List,
    index: i64,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let list = unsafe { list_mut(list) };
    arena_ref(arena).disqualify_list_buf(list.items.items.cast());
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let Some(&(old_tag, old_bits)) = list.items.as_slice().get(at) else {
        index_out_of_bounds(index);
    };
    let dst_bits = u16::try_from(bits).unwrap_or(0);
    if (old_tag == TAG_WIDE_INT || old_tag == TAG_WIDE_BITS)
        && unsafe { try_overwrite_in_place(old_bits as *mut u8, src, dst_bits) }
    {
        list.items.as_mut_slice()[at].0 = tag;
        return;
    }
    let (slot_ptr, rebased) =
        unsafe { append_to_storage(arena, &mut list.wide_storage, src, dst_bits) };
    if let Some(rebase) = rebased {
        for (item_tag, item_bits) in list.items.as_mut_slice() {
            if *item_tag == TAG_WIDE_INT || *item_tag == TAG_WIDE_BITS {
                rebase_wide_ptr(item_bits, rebase);
            }
        }
    }
    list.items.as_mut_slice()[at] = (tag, slot_ptr as i64);
}

/// Structural equality of two lists or tuples.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_eq(
    _arena: *const Arena,
    left: *const List,
    right: *const List,
) -> i8 {
    i8::from(element_equal(TAG_LIST, left as i64, right as i64))
}

/// Membership test.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_contains(
    _arena: *const Arena,
    list: *const List,
    tag: i32,
    bits: i64,
) -> i8 {
    i8::from(
        unsafe { list_ref(list) }
            .items
            .iter()
            .any(|&(item_tag, item)| item_tag == tag && element_equal(tag, item, bits)),
    )
}

/// A reversed copy.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_reversed(
    arena: *const Arena,
    list: *const List,
) -> *mut List {
    let mut items = unsafe { list_ref(list) }.items.as_slice().to_vec();
    items.reverse();
    list_new_from(arena, &items)
}

fn tagged_order(a: &(i32, i64), b: &(i32, i64)) -> std::cmp::Ordering {
    // Matrix and optional payloads are pointers of distinct layouts; never
    // interpret the other cell through either tag when the tags differ.
    if a.0 != b.0
        && (matches!(a.0, super::values::TAG_MATRIX | super::values::TAG_OPT)
            || matches!(b.0, super::values::TAG_MATRIX | super::values::TAG_OPT))
    {
        return a.0.cmp(&b.0);
    }
    element_order(a.0, a.1, b.1)
}

/// Lexicographic order of two lists (tuples compare the same way).
pub(crate) fn list_order(left: &List, right: &List) -> std::cmp::Ordering {
    for (a, b) in left.items.iter().zip(&right.items) {
        let ordering = tagged_order(a, b);
        if ordering.is_ne() {
            return ordering;
        }
    }
    left.items.len().cmp(&right.items.len())
}

/// Three-way compare of two tuples or lists: -1, 0 or 1.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_compare(
    _arena: *const Arena,
    left: *const List,
    right: *const List,
) -> i64 {
    list_order(unsafe { list_ref(left) }, unsafe { list_ref(right) }) as i64
}

/// Order-preserving involution mapping IEEE 754 `f64` bit patterns to signed
/// `i64` keys matching [`f64::total_cmp`].
#[inline]
const fn float_total_order_key(bits: i64) -> i64 {
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

fn list_from_tag_and_values<T: Copy>(
    arena: *const Arena,
    tag: i32,
    values: &[T],
    to_bits: impl Fn(T) -> i64,
) -> *mut List {
    let mut items = ArenaBuf::<(i32, i64)>::with_capacity(arena, values.len());
    // SAFETY: `items` was allocated with capacity for `values.len()` elements.
    unsafe {
        for (slot, &value) in values.iter().enumerate() {
            items.items.add(slot).write((tag, to_bits(value)));
        }
    }
    items.length = values.len();
    arena.put(List {
        items,
        wide_storage: ArenaBuf::new(),
    })
}

/// Fast path for homogeneous scalar lists: sort compact 8-byte payloads without
/// per-comparison tag dispatch, then write the tagged cells directly into the
/// destination arena buffer without staging a second `(i32, i64)` vector.
fn try_sort_homogeneous_scalars(arena: *const Arena, src: &[(i32, i64)]) -> Option<*mut List> {
    let first_tag = src.first()?.0;
    // Each class maps its payloads to an order-preserving `i64` key and back, so
    // one sort covers signed, unsigned and float cells alike.
    let (to_key, from_key): (fn(i64) -> i64, fn(i64) -> i64) =
        if first_tag == TAG_INT || first_tag == TAG_BOOL {
            (|bits| bits, |bits| bits)
        } else if first_tag == TAG_U64 || is_bits_tag(first_tag) {
            (|bits| bits ^ i64::MIN, |key| key ^ i64::MIN)
        } else if is_float_tag(first_tag) {
            (float_total_order_key, float_total_order_key)
        } else {
            return None;
        };
    if src.iter().any(|&(tag, _)| tag != first_tag) {
        return None;
    }
    let mut keys: Vec<i64> = src.iter().map(|&(_, bits)| to_key(bits)).collect();
    keys.sort_unstable();
    Some(list_from_tag_and_values(arena, first_tag, &keys, from_key))
}

/// An ascending sorted copy.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sorted(
    arena: *const Arena,
    list: *const List,
) -> *mut List {
    let src = unsafe { list_ref(list) }.items.as_slice();
    if src.len() <= 1 {
        return list_new_from(arena, src);
    }
    if let Some(sorted) = try_sort_homogeneous_scalars(arena, src) {
        return sorted;
    }
    let mut items = src.to_vec();
    items.sort_by(tagged_order);
    list_new_from(arena, &items)
}

/// Stable top-k values and original indices, returned as a tuple carrier.
///
/// # Safety
/// `kind` and `handle` identify a live byte-list carrier or ordinary list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_topk(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    count: i64,
    descending: i8,
) -> *mut List {
    if count < 0 {
        exact_trap("topk count must be non-negative");
    }
    let carrier = ByteListCarrier { kind, handle };
    let view = unsafe { carrier.view() }.expect("invalid list carrier");
    let items: Vec<(i32, i64)> = match view {
        ByteListView::List(list) => list.items.as_slice().to_vec(),
        ByteListView::Window(items) => items.to_vec(),
        ByteListView::Text(bytes) | ByteListView::Packed(bytes) => {
            bytes.iter().map(|&b| (TAG_BITS, i64::from(b))).collect()
        }
    };
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        if descending != 0 {
            tagged_order(&items[b], &items[a])
        } else {
            tagged_order(&items[a], &items[b])
        }
    });
    order.truncate(
        usize::try_from(count)
            .unwrap_or(usize::MAX)
            .min(order.len()),
    );
    let selected: Vec<_> = order.iter().map(|&i| items[i]).collect();
    let indices: Vec<_> = order.iter().map(|&i| (TAG_INT, i as i64)).collect();
    let values = list_new_from(arena, &selected);
    let indices = list_new_from(arena, &indices);
    list_new_from(
        arena,
        &[(TAG_LIST, values as i64), (TAG_LIST, indices as i64)],
    )
}

/// Stable zero-based indices ordered by the list elements.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_argsort(
    arena: *const Arena,
    list: *const List,
    descending: i8,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        if descending != 0 {
            tagged_order(&items[b], &items[a])
        } else {
            tagged_order(&items[a], &items[b])
        }
    });
    let indices: Vec<(i32, i64)> = order.into_iter().map(|i| (TAG_INT, i as i64)).collect();
    list_new_from(arena, &indices)
}

/// A new copy ordered stably by a parallel list of keys; a length mismatch
/// ends the run.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sorted_by_keys(
    arena: *const Arena,
    list: *const List,
    keys: *const List,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let keys = &unsafe { list_ref(keys) }.items;
    if items.len() != keys.len() {
        exact_trap(trap_text::SORT_BY_KEYS_LENGTH_MISMATCH);
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    if items.len() >= 64 && keys.iter().all(|&(tag, _)| tag == TAG_INT) {
        order.sort_by_cached_key(|&at| keys[at].1);
    } else {
        order.sort_by(|&a, &b| tagged_order(&keys[a], &keys[b]));
    }
    let ordered: Vec<(i32, i64)> = order.into_iter().map(|at| items[at]).collect();
    list_new_from(arena, &ordered)
}

/// Print one list line.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_list(
    arena: *const Arena,
    stream: i32,
    list: *const List,
    dynamic: i32,
) {
    with_tokens(arena, |tokens| {
        emit(
            stream,
            &list_text_with(unsafe { list_ref(list) }, dynamic != 0, tokens),
        );
    });
}

/// Print one tuple line with the executing entry's localized tuple word.
///
/// # Safety
///
/// `tuple` is a live runtime list used as a tuple carrier.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_tuple(
    arena: *const Arena,
    stream: i32,
    tuple: *const List,
    dynamic: i32,
) {
    with_tokens(arena, |tokens| {
        emit(
            stream,
            &format!(
                "{} {}",
                tokens.tuple,
                list_text_with(unsafe { list_ref(tuple) }, dynamic != 0, tokens)
            ),
        );
    });
}

/// Render a list as text.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_list(
    arena: *const Arena,
    list: *const List,
    dynamic: i32,
) -> *const u8 {
    let rendered = with_tokens(arena, |tokens| {
        list_text_with(unsafe { list_ref(list) }, dynamic != 0, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

/// The element at `index` as an optional: none out of range.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_get_opt(
    arena: *const Arena,
    list: *const List,
    index: i64,
) -> *const Present {
    let list = unsafe { list_ref(list) };
    let item = usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at));
    present_box(arena, item)
}

/// Read an optional element without boxing an existing optional a second time.
/// Raw elements (such as parsed JSON values) are boxed on demand.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_get_opt_flat(
    arena: *const Arena,
    list: *const List,
    index: i64,
) -> *const Present {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((TAG_OPT, bits)) => bits as *const Present,
        item => present_box(arena, item),
    }
}

/// A new list with one element appended.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_appended(
    arena: *const Arena,
    list: *const List,
    tag: i32,
    bits: i64,
) -> *mut List {
    let mut items = unsafe { list_ref(list) }.items.as_slice().to_vec();
    items.push((tag, bits));
    list_new_from(arena, &items)
}

pub(crate) fn clamp_range(start: i64, end: i64, length: usize) -> (usize, usize) {
    let end = usize::try_from(end).unwrap_or(0).min(length);
    let start = usize::try_from(start).unwrap_or(0).min(end);
    (start, end)
}

/// A new list of the clamped range `start..end`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_slice(
    arena: *const Arena,
    list: *const List,
    start: i64,
    end: i64,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let (start, end) = clamp_range(start, end, items.len());
    list_new_from(arena, &items[start..end])
}

/// A new list: 0 take, 1 take-last, 2 drop-first, by count.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_window(
    arena: *const Arena,
    list: *const List,
    mode: i32,
    count: i64,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let length = items.len();
    let count = usize::try_from(count).unwrap_or(0);
    let (start, end) = match mode {
        0 => (0, count.min(length)),
        1 => (length.saturating_sub(count), length),
        _ => (count.min(length), length),
    };
    list_new_from(arena, &items[start..end])
}

/// Remove and return the first element as an optional.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_remove_first(
    arena: *const Arena,
    list: *mut List,
) -> *const Present {
    let items = &mut unsafe { list_mut(list) }.items;
    present_box(
        arena,
        if items.is_empty() {
            None
        } else {
            Some(items.remove(0))
        },
    )
}

/// Remove and return the last element as an optional.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_remove_last(
    arena: *const Arena,
    list: *mut List,
) -> *const Present {
    present_box(arena, unsafe { list_mut(list) }.items.pop())
}

/// Reverse a list in place.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_reverse_in_place(
    _arena: *const Arena,
    list: *mut List,
) {
    unsafe { list_mut(list) }.items.reverse();
}

/// Checked sum of an integer list; an overflow ends the run.
///
/// # Safety
///
/// `list` is a live runtime list of integers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_i64(
    _arena: *const Arena,
    list: *const List,
) -> i64 {
    let items = &unsafe { list_ref(list) }.items;
    if items.first().is_some_and(|cell| cell.0 == TAG_U64) {
        let total = items
            .iter()
            .try_fold(0_u64, |total, &(_, bits)| {
                total.checked_add(bits.cast_unsigned())
            })
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        return total.cast_signed();
    }
    let mut total: i64 = 0;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        if let Some(next) = total.checked_add(bits) {
            total = next;
        } else {
            exact_trap(trap_text::NUMERUS_OVERFLOW);
        }
    }
    total
}

/// Checked sum of an unsigned 64-bit integer list; an overflow ends the run.
///
/// # Safety
///
/// `list` is a live runtime list of unsigned integers represented by their exact `u64` bits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_u64(
    _arena: *const Arena,
    list: *const List,
) -> i64 {
    let mut total = 0_u64;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        total = total
            .checked_add(u64::from_ne_bytes(bits.to_ne_bytes()))
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
    }
    i64::from_ne_bytes(total.to_ne_bytes())
}

/// Exact sum of an integer list, returned through the low/high wide-result channel.
/// `mode == 1` interprets each payload as an unsigned 64-bit value; other modes are signed.
/// Signed intermediates remain in the runner's exact `i64`/`u64` carrier interval;
/// unsigned intermediates use the full positive `i128` carrier.
///
/// # Safety
///
/// `list` is a live runtime list of integer payloads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_wide(
    _arena: *const Arena,
    list: *const List,
    mode: i32,
) -> i64 {
    let mut total = 0_i128;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        let value = if mode == 1 {
            i128::from(u64::from_ne_bytes(bits.to_ne_bytes()))
        } else {
            i128::from(bits)
        };
        total = total
            .checked_add(value)
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        if mode != 1 && (total < i128::from(i64::MIN) || total > i128::from(u64::MAX)) {
            exact_trap(trap_text::NUMERUS_OVERFLOW);
        }
    }
    return_wide(total)
}

/// Sum of a float list.
///
/// # Safety
///
/// `list` is a live runtime list of floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_f64(
    _arena: *const Arena,
    list: *const List,
) -> f64 {
    unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(_, bits)| f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
        .fold(0.0, |total, value| total + value)
}

/// A new list with every element clamped by a scalar `bound`: mode 0 is the
/// integer minimum, 1 the integer maximum, 2 the float minimum and 3 the float
/// maximum (the bound is then the float's bits). A float comparison with a NaN
/// gives NaN, as the scalar form does.
///
/// # Safety
///
/// `list` is a live runtime list of integers (modes 0 and 1) or floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_extremum(
    arena: *const Arena,
    list: *const List,
    bound: i64,
    mode: i32,
) -> *mut List {
    let float_bound = f64::from_bits(u64::from_ne_bytes(bound.to_ne_bytes()));
    let items: Vec<(i32, i64)> = unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(tag, bits)| {
            let picked = match mode {
                0 if tag == TAG_U64 => bits
                    .cast_unsigned()
                    .min(bound.cast_unsigned())
                    .cast_signed(),
                1 if tag == TAG_U64 => bits
                    .cast_unsigned()
                    .max(bound.cast_unsigned())
                    .cast_signed(),
                0 => bits.min(bound),
                1 => bits.max(bound),
                _ => {
                    let value = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
                    let picked = if value.is_nan() || float_bound.is_nan() {
                        f64::NAN
                    } else if mode == 2 {
                        value.min(float_bound)
                    } else {
                        value.max(float_bound)
                    };
                    i64::from_ne_bytes(picked.to_bits().to_ne_bytes())
                }
            };
            (tag, picked)
        })
        .collect();
    list_new_from(arena, &items)
}

fn float_arg_extremum_replaces(candidate_bits: i64, best_bits: i64, want_max: bool) -> bool {
    let best_val = f64::from_bits(best_bits.cast_unsigned());
    let val = f64::from_bits(candidate_bits.cast_unsigned());
    if best_val.is_nan() {
        return !val.is_nan();
    }
    if val.is_nan() {
        return false;
    }
    if want_max {
        val > best_val
    } else {
        val < best_val
    }
}

/// Whether `candidate` replaces `best` for argmax (`want_max`) or argmin (`!want_max`).
/// NaN never replaces a number and ties keep the first element.
fn arg_extremum_replaces(candidate: (i32, i64), best: (i32, i64), want_max: bool) -> bool {
    let (tag, bits) = candidate;
    let (best_tag, best_bits) = best;
    if tag == TAG_U64 && best_tag == TAG_U64 {
        let ordering = bits.cast_unsigned().cmp(&best_bits.cast_unsigned());
        return if want_max {
            ordering.is_gt()
        } else {
            ordering.is_lt()
        };
    }
    if tag == TAG_INT && best_tag == TAG_INT {
        return if want_max {
            bits > best_bits
        } else {
            bits < best_bits
        };
    }
    if is_float_tag(tag) && is_float_tag(best_tag) {
        return float_arg_extremum_replaces(bits, best_bits, want_max);
    }
    exact_trap(trap_text::ARGMAX_TYPE_MISMATCH);
}

/// Index of the largest (flag 1) or smallest (flag 0) element as an
/// optional; NaN never replaces a number and the first of equals wins.
///
/// # Safety
///
/// `list` is a live runtime list of integers or floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_arg_extremum(
    arena: *const Arena,
    list: *const List,
    want_max: i32,
) -> *const Present {
    let items = &unsafe { list_ref(list) }.items;
    let want_max = want_max != 0;
    let mut winner: Option<usize> = None;
    for (index, &candidate) in items.iter().enumerate() {
        let Some(best) = winner else {
            winner = Some(index);
            continue;
        };
        if arg_extremum_replaces(candidate, items[best], want_max) {
            winner = Some(index);
        }
    }
    match winner {
        Some(index) => arena.put(Present {
            tag: 0,
            bits: i64::try_from(index).unwrap_or(0),
        }),
        None => std::ptr::null(),
    }
}

/// A list into a new set; equal elements collapse to the first.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_to_set(
    arena: *const Arena,
    list: *const List,
) -> *mut Map {
    let mut set = Map {
        set: true,
        ledger: false,
        entries: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    };
    for &(tag, bits) in &unsafe { list_ref(list) }.items {
        let hash = map_key_hash(tag, bits);
        if map_find_hashed(&set, hash, tag, bits).is_none() {
            let stored = if tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS {
                let (slot_ptr, rebased) = unsafe {
                    append_to_storage(arena, &mut set.wide_storage, bits as *const u8, 0)
                };
                if let Some(rebase) = rebased {
                    rebase_map_entries(set.entries.as_mut_slice(), rebase);
                }
                slot_ptr as i64
            } else {
                bits
            };
            let position = set.entries.len();
            set.entries.push(arena, (tag, stored, 0, 0));
            map_index_insert(arena, &mut set, hash, position);
        }
    }
    arena.put(set)
}

/// A copy of a list whose elements keep their bits under a new tag.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_retag(
    arena: *const Arena,
    list: *const List,
    tag: i32,
) -> *mut List {
    list_new_from(
        arena,
        &unsafe { list_ref(list) }
            .items
            .iter()
            .map(|&(_, bits)| (tag, bits))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// A copy of the range of a list an interval names; a range that does not lie
/// fully inside the list ends the run.
///
/// # Safety
///
/// `list` is a live list and `interval` a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_range(
    arena: *const Arena,
    list: *const List,
    interval: *const List,
) -> *mut List {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = usize::try_from(unsafe { interval_stride(interval) }).unwrap_or(usize::MAX);
    window_trap_if_negative(start, end);
    let items = &unsafe { list_ref(list) }.items;
    let (start, end) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    match window_inside(start, end, items.len()) {
        Some((start, end)) => {
            let selected: Vec<_> = items[start..end].iter().step_by(stride).copied().collect();
            list_new_from(arena, &selected)
        }
        None => exit_contract_trap(
            Trap::ListWindowOutOfBounds {
                start,
                end,
                len: items.len(),
            },
            TrapKind::ProgramLogic,
        ),
    }
}

/// Decode code units of width selected by `mode` (`1` ASCII, `8` UTF-8, `16` UTF-16,
/// otherwise UTF-32) into a runtime text handle, or null when invalid.
pub(crate) fn decode_bytes_to_text(arena: *const Arena, bytes: &[u8], mode: i32) -> *const u8 {
    let decoded: Option<&str> = match mode {
        1 if bytes.is_ascii() => std::str::from_utf8(bytes).ok(),
        8 => std::str::from_utf8(bytes).ok(),
        _ => None,
    };
    if let Some(text) = decoded {
        return text_new(arena, text.as_bytes());
    }
    if mode == 1 || mode == 8 {
        return std::ptr::null();
    }
    let units = bytes.iter().map(|&b| u64::from(b));
    decode_code_units_to_text(arena, units, mode)
}

pub(crate) fn decode_code_units_to_text(
    arena: *const Arena,
    units: impl Iterator<Item = u64>,
    mode: i32,
) -> *const u8 {
    let decoded: Option<String> = match mode {
        8 | 1 => units
            .map(|unit| u8::try_from(unit).ok())
            .collect::<Option<Vec<_>>>()
            .and_then(|bytes| {
                if mode == 1 && !bytes.is_ascii() {
                    None
                } else {
                    String::from_utf8(bytes).ok()
                }
            }),
        16 => units
            .map(|unit| u16::try_from(unit).ok())
            .collect::<Option<Vec<_>>>()
            .and_then(|words| String::from_utf16(&words).ok()),
        _ => units
            .map(|unit| u32::try_from(unit).ok().and_then(char::from_u32))
            .collect::<Option<String>>(),
    };
    decoded.map_or(std::ptr::null(), |text| text_new(arena, text.as_bytes()))
}

/// A list of unit patterns to text; null when the list does not decode.
///
/// # Safety
///
/// `list` is a live runtime list of raw-bits elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_decode(
    arena: *const Arena,
    list: *const List,
    mode: i32,
) -> *const u8 {
    // A unit keeps only its code-unit width, as the runner reads it: a cell holding a wider
    // integer (a bounded literal read as a byte list keeps its integer cells) decodes by its
    // low bits.
    let width_mask: u64 = match mode {
        8 | 1 => 0xff,
        16 => 0xffff,
        _ => 0xffff_ffff,
    };
    let units = unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(_, bits)| u64::from_ne_bytes(bits.to_ne_bytes()) & width_mask);
    decode_code_units_to_text(arena, units, mode)
}

#[cfg(test)]
#[path = "list_recycle_proof_test.rs"]
mod list_recycle_proof_test;
#[cfg(test)]
#[path = "list_test.rs"]
mod list_test;
