//! UTF-8 text handles, character classification, slicing, searching, and encoding.

use std::cell::Cell;

use radix_runtime_contract::trap::text::window_inside;
use radix_runtime_contract::trap::{Trap, TrapKind};

use crate::arena::{Arena, ArenaPointer, arena_ref, out_of_memory};
use crate::interval::{interval_parts, interval_stride};
use crate::list::{List, list_cells, list_new_from};
use crate::values::{Present, TAG_BITS, TAG_INT, TAG_TEXT};
use crate::{
    emit, exit_contract_trap, exit_trap, index_trap, regex_program, window_trap_if_negative,
};

/// Maximum UTF-8 byte length stored as a flat `[len: i64][bytes...]` inline handle.
/// Slices up to this byte length are always copied inline so small slices never pin
/// large parent buffers.
pub(crate) const SMALL_INLINE_TEXT_MAX: usize = 64;

/// Discriminator bit (bit 63) in word 0 of a text handle: `< 0` means [`TextView`],
/// `>= 0` means inline `[byte_len: i64][utf8 bytes...]`.
pub(crate) const VIEW_TAG: i64 = i64::MIN;

/// Bit 62 in `TextView::flags_and_len`: set when every byte in the view is `< 0x80`.
pub(crate) const ASCII_FLAG: i64 = 1_i64 << 62;

/// Bits 0..61 in `TextView::flags_and_len`: exact UTF-8 byte length.
pub(crate) const LEN_MASK: i64 = (1_i64 << 62) - 1;

/// Log2 of [`CHUNK_SCALARS`]: each chunk spans `1024` Unicode scalars.
pub(crate) const CHUNK_SHIFT: usize = 10;

/// Number of Unicode scalars per [`ChunkIndex`] entry.
pub(crate) const CHUNK_SCALARS: usize = 1 << CHUNK_SHIFT;

/// Threshold below which short prefix/suffix scans avoid building a [`ChunkIndex`].
const LAZY_INDEX_EDGE_SCALARS: usize = 64;

/// Maximum sequential cursor delta served via the 1-slot hint without chunk lookup.
const CURSOR_STEP_MAX: usize = 16;

/// Zero-allocation static empty inline text handle (`[0_i64]`).
#[repr(C, align(8))]
struct StaticInline0 {
    len: i64,
}

static EMPTY_TEXT: StaticInline0 = StaticInline0 { len: 0 };

/// Zero-allocation static 1-byte ASCII inline text handle (`[1_i64][byte]`).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct StaticAscii1 {
    len: i64,
    bytes: [u8; 8],
}

const fn make_ascii_single_table() -> [StaticAscii1; 128] {
    let mut table = [StaticAscii1 {
        len: 1,
        bytes: [0; 8],
    }; 128];
    let mut byte = 0_u8;
    while byte < 128 {
        table[byte as usize] = StaticAscii1 {
            len: 1,
            bytes: [byte, 0, 0, 0, 0, 0, 0, 0],
        };
        byte += 1;
    }
    table
}

static ASCII_SINGLE_TABLE: [StaticAscii1; 128] = make_ascii_single_table();

/// Return the static 0-byte inline text handle without allocating.
pub(crate) fn empty_text_handle() -> *const u8 {
    (&raw const EMPTY_TEXT).cast::<u8>()
}

/// Return the static 1-byte ASCII inline text handle for `byte` (`< 128`) without allocating.
pub(crate) fn ascii_single_handle(byte: u8) -> *const u8 {
    (&raw const ASCII_SINGLE_TABLE[usize::from(byte & 0x7f)]).cast::<u8>()
}

/// Encode `VIEW_TAG | ASCII_FLAG? | byte_len` for [`TextView::flags_and_len`].
pub(crate) fn make_view_flags(byte_len: usize, is_ascii: bool) -> i64 {
    let masked = i64::try_from(byte_len).unwrap_or_else(|_| out_of_memory());
    if masked > LEN_MASK {
        out_of_memory();
    }
    VIEW_TAG | if is_ascii { ASCII_FLAG } else { 0 } | masked
}

/// Sparse scalar-to-byte checkpoint index (`K = 1024` scalars) shared across
/// zero-copy [`TextView`] sub-slices.
#[repr(C)]
pub(crate) struct ChunkIndex {
    pub(crate) base_ptr: *const u8,
    pub(crate) total_bytes: usize,
    pub(crate) total_scalars: usize,
    pub(crate) offsets_ptr: *const usize,
    pub(crate) offsets_len: usize,
    pub(crate) last_scalar: Cell<usize>,
    pub(crate) last_byte: Cell<usize>,
}

/// Discriminated view handle (`word0 < 0`) pointing into flat immutable UTF-8
/// bytes with O(1) cached `char_len`, `is_ascii`, and lazy shared [`ChunkIndex`].
#[repr(C)]
pub(crate) struct TextView {
    pub(crate) flags_and_len: i64,
    pub(crate) ptr: *const u8,
    pub(crate) char_len: i64,
    pub(crate) index: Cell<*const ChunkIndex>,
    pub(crate) base_scalar: usize,
    pub(crate) base_byte: usize,
}

/// Count Unicode scalars and detect ASCII in valid UTF-8 using 8-byte SWAR chunks.
pub(crate) fn count_utf8_scalars(bytes: &[u8]) -> (usize, bool) {
    let mut non_cont = 0_usize;
    let mut high_bits = 0_u64;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_ne_bytes(*chunk);
        let msb = word & 0x8080_8080_8080_8080;
        high_bits |= msb;
        let cont = msb & !((word & 0x4040_4040_4040_4040) << 1);
        non_cont += 8 - usize::try_from(cont.count_ones()).unwrap_or(8);
    }
    for &byte in remainder {
        high_bits |= u64::from(byte & 0x80);
        if (byte & 0xc0) != 0x80 {
            non_cont += 1;
        }
    }
    (non_cont, high_bits == 0)
}

/// Count scalars and ASCII status for any byte slice, preserving lossy behavior
/// on defensive invalid UTF-8 inputs.
pub(crate) fn count_text_scalars(bytes: &[u8]) -> (usize, bool) {
    if bytes.is_ascii() {
        (bytes.len(), true)
    } else if std::str::from_utf8(bytes).is_ok() {
        count_utf8_scalars(bytes)
    } else {
        (String::from_utf8_lossy(bytes).chars().count(), false)
    }
}

#[inline]
const fn utf8_char_width(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xe0 {
        2
    } else if lead < 0xf0 {
        3
    } else {
        4
    }
}

/// Advance `count` valid UTF-8 scalars from `start_byte`.
fn walk_forward_scalars(bytes: &[u8], start_byte: usize, count: usize) -> usize {
    let mut pos = start_byte;
    let mut remaining = count;
    while remaining > 0 && pos < bytes.len() {
        pos += utf8_char_width(bytes[pos]);
        remaining -= 1;
    }
    pos.min(bytes.len())
}

/// Step backward `count` valid UTF-8 scalars from `end_byte`.
fn walk_backward_scalars(bytes: &[u8], end_byte: usize, count: usize) -> usize {
    let mut pos = end_byte;
    let mut remaining = count;
    while remaining > 0 && pos > 0 {
        pos -= 1;
        while pos > 0 && (bytes[pos] & 0xc0) == 0x80 {
            pos -= 1;
        }
        remaining -= 1;
    }
    pos
}

/// Checked forward walk for unvalidated slices: steps only `count` scalars without
/// scanning the rest of the buffer.
fn try_walk_forward_scalars(bytes: &[u8], start_byte: usize, count: usize) -> Option<usize> {
    let mut pos = start_byte;
    let mut remaining = count;
    while remaining > 0 {
        let &lead = bytes.get(pos)?;
        let width = utf8_char_width(lead);
        let next = pos.checked_add(width)?;
        std::str::from_utf8(bytes.get(pos..next)?).ok()?;
        pos = next;
        remaining -= 1;
    }
    Some(pos)
}

/// Checked backward walk for unvalidated slices: steps only `count` scalars from
/// `end_byte` without scanning the rest of the buffer.
fn try_walk_backward_scalars(bytes: &[u8], end_byte: usize, count: usize) -> Option<usize> {
    let mut pos = end_byte;
    let mut remaining = count;
    while remaining > 0 {
        if pos == 0 {
            return None;
        }
        let mut start = pos - 1;
        while start > 0 && (bytes[start] & 0xc0) == 0x80 && pos - start < 4 {
            start -= 1;
        }
        std::str::from_utf8(bytes.get(start..pos)?).ok()?;
        pos = start;
        remaining -= 1;
    }
    Some(pos)
}

/// Allocate a [`ChunkIndex`] in `arena` for valid UTF-8 `bytes` with `total_scalars` scalars.
fn build_chunk_index(arena: &Arena, bytes: &[u8], total_scalars: usize) -> *const ChunkIndex {
    let num_full_chunks = total_scalars >> CHUNK_SHIFT;
    let offsets_len = num_full_chunks + 2;
    let offsets_mut = arena.alloc_array::<usize>(offsets_len);
    // SAFETY: `offsets_mut` covers `offsets_len` aligned `usize` slots.
    unsafe {
        offsets_mut.write(0);
        let mut chunk_idx = 1_usize;
        let mut scalar_in_chunk = 0_usize;
        let mut byte_pos = 0_usize;
        while byte_pos < bytes.len() && chunk_idx <= num_full_chunks {
            byte_pos += utf8_char_width(bytes[byte_pos]);
            scalar_in_chunk += 1;
            if scalar_in_chunk == CHUNK_SCALARS {
                offsets_mut.add(chunk_idx).write(byte_pos);
                chunk_idx += 1;
                scalar_in_chunk = 0;
            }
        }
        offsets_mut.add(num_full_chunks + 1).write(bytes.len());
    }
    arena
        .put(ChunkIndex {
            base_ptr: bytes.as_ptr(),
            total_bytes: bytes.len(),
            total_scalars,
            offsets_ptr: offsets_mut.cast_const(),
            offsets_len,
            last_scalar: Cell::new(0),
            last_byte: Cell::new(0),
        })
        .cast_const()
}

/// Resolve an absolute scalar offset `abs_scalar` (`0..=index.total_scalars`) to its
/// byte offset inside `index` using the 1-slot cursor hint, per-chunk ASCII fast path,
/// and bidirectional intra-chunk scan.
///
/// # Safety
///
/// `index` must point to a live [`ChunkIndex`] for valid UTF-8 storage.
pub(crate) unsafe fn scalar_to_byte_indexed(index: *const ChunkIndex, abs_scalar: usize) -> usize {
    let idx = unsafe { &*index };
    if abs_scalar >= idx.total_scalars {
        return idx.total_bytes;
    }
    let last_s = idx.last_scalar.get();
    let last_b = idx.last_byte.get();
    if abs_scalar == last_s {
        return last_b;
    }
    let bytes = unsafe { std::slice::from_raw_parts(idx.base_ptr, idx.total_bytes) };
    if abs_scalar > last_s && abs_scalar - last_s <= CURSOR_STEP_MAX {
        let byte = walk_forward_scalars(bytes, last_b, abs_scalar - last_s);
        idx.last_scalar.set(abs_scalar);
        idx.last_byte.set(byte);
        return byte;
    }
    if abs_scalar < last_s && last_s - abs_scalar <= CURSOR_STEP_MAX {
        let byte = walk_backward_scalars(bytes, last_b, last_s - abs_scalar);
        idx.last_scalar.set(abs_scalar);
        idx.last_byte.set(byte);
        return byte;
    }
    let offsets = unsafe { std::slice::from_raw_parts(idx.offsets_ptr, idx.offsets_len) };
    let num_full_chunks = idx.total_scalars >> CHUNK_SHIFT;
    let chunk = abs_scalar >> CHUNK_SHIFT;
    let rem = abs_scalar & (CHUNK_SCALARS - 1);
    let chunk_start = offsets[chunk];
    let chunk_end = offsets[chunk + 1];
    let chunk_scalars = if chunk < num_full_chunks {
        CHUNK_SCALARS
    } else {
        idx.total_scalars - (chunk << CHUNK_SHIFT)
    };
    let byte = if chunk_end - chunk_start == chunk_scalars {
        chunk_start + rem
    } else if rem <= chunk_scalars / 2 {
        walk_forward_scalars(bytes, chunk_start, rem)
    } else {
        walk_backward_scalars(bytes, chunk_end, chunk_scalars - rem)
    };
    idx.last_scalar.set(abs_scalar);
    idx.last_byte.set(byte);
    byte
}

/// Text handles are either inline (`word0 >= 0`: `[byte_len: i64][bytes...]`)
/// or discriminated views (`word0 < 0`: [`TextView`]).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
pub(crate) unsafe fn text_bytes<'a>(handle: *const u8) -> &'a [u8] {
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    if word0 < 0 {
        let view = unsafe { Arena::text_view_ref(handle) };
        let byte_len = usize::try_from(view.flags_and_len & LEN_MASK).unwrap_or(0);
        unsafe { std::slice::from_raw_parts(view.ptr, byte_len) }
    } else {
        let length = usize::try_from(word0).unwrap_or(0);
        unsafe { std::slice::from_raw_parts(handle.add(size_of::<i64>()), length) }
    }
}

/// Resolve or lazily cache a [`TextView`] for any `TextView` handle or large
/// (`> 64` B) inline handle. Returns `None` for small (`<= 64` B) inline handles.
///
/// # Safety
///
/// `handle` addresses a well-formed text, and `arena` is null or live.
unsafe fn resolve_text_view<'a>(arena: *const Arena, handle: *const u8) -> Option<&'a TextView> {
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    if word0 < 0 {
        return Some(unsafe { Arena::text_view_ref(handle) });
    }
    let byte_len = usize::try_from(word0).unwrap_or(0);
    if byte_len > SMALL_INLINE_TEXT_MAX && !arena.is_null() {
        let arena_ref = arena_ref(arena);
        if let Some(view) = arena_ref
            .text_meta
            .borrow()
            .get(&(handle as usize))
            .copied()
        {
            return Some(unsafe { &*view });
        }
        let bytes = unsafe { std::slice::from_raw_parts(handle.add(size_of::<i64>()), byte_len) };
        let (char_len, is_ascii) = count_text_scalars(bytes);
        let view = arena_ref.put(TextView {
            flags_and_len: make_view_flags(byte_len, is_ascii),
            ptr: bytes.as_ptr(),
            char_len: i64::try_from(char_len).unwrap_or(i64::MAX),
            index: Cell::new(std::ptr::null()),
            base_scalar: 0,
            base_byte: 0,
        });
        arena_ref
            .text_meta
            .borrow_mut()
            .insert(handle as usize, view.cast_const());
        return Some(unsafe { &*view });
    }
    None
}

/// Metadata extracted from a text handle for scalar operations.
struct TextInfo<'a> {
    bytes: &'a [u8],
    char_len: usize,
    is_ascii: bool,
    view: Option<&'a TextView>,
    from_view_handle: bool,
}

/// Inspect a text handle, using cached [`TextView`] metadata when available and
/// fast SWAR counting for small (`<= 64` B) inline texts.
unsafe fn inspect_text<'a>(arena: *const Arena, handle: *const u8) -> TextInfo<'a> {
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    let from_view_handle = word0 < 0;
    if let Some(view) = unsafe { resolve_text_view(arena, handle) } {
        let byte_len = usize::try_from(view.flags_and_len & LEN_MASK).unwrap_or(0);
        let bytes = unsafe { std::slice::from_raw_parts(view.ptr, byte_len) };
        let char_len = usize::try_from(view.char_len).unwrap_or(0);
        let is_ascii = (view.flags_and_len & ASCII_FLAG) != 0;
        return TextInfo {
            bytes,
            char_len,
            is_ascii,
            view: Some(view),
            from_view_handle,
        };
    }
    let bytes = unsafe { text_bytes(handle) };
    let (char_len, is_ascii) = count_text_scalars(bytes);
    TextInfo {
        bytes,
        char_len,
        is_ascii,
        view: None,
        from_view_handle,
    }
}

/// Ensure `view` has a [`ChunkIndex`] when `bytes` is valid UTF-8 and
/// `char_len >= CHUNK_SCALARS`, returning the shared index pointer if built.
fn ensure_chunk_index(
    arena: *const Arena,
    view: &TextView,
    bytes: &[u8],
    char_len: usize,
) -> Option<*const ChunkIndex> {
    let existing = view.index.get();
    if !existing.is_null() {
        return Some(existing);
    }
    if char_len < CHUNK_SCALARS || arena.is_null() || std::str::from_utf8(bytes).is_err() {
        return None;
    }
    let active = arena_ref(arena);
    // Do not write a child-arena ChunkIndex pointer into a parent-owned TextView;
    // falling back keeps the parent immutable and avoids allocating an uncached index.
    if !active.owns_ptr(std::ptr::from_ref(view).cast::<u8>()) {
        return None;
    }
    let idx = build_chunk_index(active, bytes, char_len);
    view.index.set(idx);
    Some(idx)
}

/// Resolve a valid scalar offset `pos` (`0..=char_len`) to a byte offset in `info.bytes`,
/// lazily building [`ChunkIndex`] only when `pos` is deep inside a long non-ASCII text.
/// Returns `None` only on invalid UTF-8 fallback.
fn resolve_scalar_byte(arena: *const Arena, info: &TextInfo<'_>, pos: usize) -> Option<usize> {
    if info.is_ascii {
        return Some(pos);
    }
    if pos == 0 {
        return Some(0);
    }
    if pos == info.char_len {
        return Some(info.bytes.len());
    }
    if let Some(view) = info.view {
        let existing = view.index.get();
        if !existing.is_null() {
            let abs_byte = unsafe { scalar_to_byte_indexed(existing, view.base_scalar + pos) };
            return Some(abs_byte - view.base_byte);
        }
    }
    let from_end = info.char_len - pos;
    if pos < LAZY_INDEX_EDGE_SCALARS && pos <= from_end {
        return try_walk_forward_scalars(info.bytes, 0, pos);
    }
    if from_end <= LAZY_INDEX_EDGE_SCALARS {
        return try_walk_backward_scalars(info.bytes, info.bytes.len(), from_end);
    }
    if let Some(view) = info.view
        && let Some(idx) = ensure_chunk_index(arena, view, info.bytes, info.char_len)
    {
        let abs_byte = unsafe { scalar_to_byte_indexed(idx, view.base_scalar + pos) };
        return Some(abs_byte - view.base_byte);
    }
    if pos <= from_end {
        try_walk_forward_scalars(info.bytes, 0, pos)
    } else {
        try_walk_backward_scalars(info.bytes, info.bytes.len(), from_end)
    }
}

/// Resolve a scalar window `start_u..end_u` (`0 <= start_u <= end_u <= info.char_len`)
/// to byte offsets `(start_byte, end_byte)` for valid UTF-8, or `None` for invalid UTF-8.
fn resolve_window_bytes(
    arena: *const Arena,
    info: &TextInfo<'_>,
    start_u: usize,
    end_u: usize,
) -> Option<(usize, usize)> {
    if info.is_ascii {
        return Some((start_u, end_u));
    }
    if start_u == end_u {
        return Some((0, 0));
    }
    if let Some(view) = info.view {
        let existing = view.index.get();
        if !existing.is_null() {
            let start_abs = unsafe { scalar_to_byte_indexed(existing, view.base_scalar + start_u) };
            let start_byte = start_abs - view.base_byte;
            let end_byte = if end_u == info.char_len {
                info.bytes.len()
            } else {
                let end_abs = unsafe { scalar_to_byte_indexed(existing, view.base_scalar + end_u) };
                end_abs - view.base_byte
            };
            return Some((start_byte, end_byte));
        }
    }
    let start_edge =
        start_u < LAZY_INDEX_EDGE_SCALARS || (info.char_len - start_u) <= LAZY_INDEX_EDGE_SCALARS;
    let end_edge =
        end_u < LAZY_INDEX_EDGE_SCALARS || (info.char_len - end_u) <= LAZY_INDEX_EDGE_SCALARS;
    if !(start_edge && end_edge)
        && let Some(view) = info.view
        && let Some(idx) = ensure_chunk_index(arena, view, info.bytes, info.char_len)
    {
        let start_abs = unsafe { scalar_to_byte_indexed(idx, view.base_scalar + start_u) };
        let start_byte = start_abs - view.base_byte;
        let end_byte = if end_u == info.char_len {
            info.bytes.len()
        } else {
            let end_abs = unsafe { scalar_to_byte_indexed(idx, view.base_scalar + end_u) };
            end_abs - view.base_byte
        };
        return Some((start_byte, end_byte));
    }
    let start_byte = resolve_scalar_byte(arena, info, start_u)?;
    let end_byte = if end_u == info.char_len {
        info.bytes.len()
    } else if end_u - start_u <= info.char_len - end_u {
        try_walk_forward_scalars(info.bytes, start_byte, end_u - start_u)?
    } else {
        try_walk_backward_scalars(info.bytes, info.bytes.len(), info.char_len - end_u)?
    };
    Some((start_byte, end_byte))
}

/// Materialize a validated sub-slice `start_u..end_u` / `start_byte..end_byte` using
/// Model A rules: static for 0 / 1-byte ASCII, inline copy for `<= 64` B, and
/// zero-copy [`TextView`] sharing parent bytes and `ChunkIndex` for `> 64` B.
fn materialize_slice(
    arena: *const Arena,
    handle: *const u8,
    info: &TextInfo<'_>,
    start_u: usize,
    end_u: usize,
    start_byte: usize,
    end_byte: usize,
) -> *const u8 {
    let slice_bytes = &info.bytes[start_byte..end_byte];
    if slice_bytes.is_empty() {
        return empty_text_handle();
    }
    if slice_bytes.len() == 1 && slice_bytes[0] < 128 {
        return ascii_single_handle(slice_bytes[0]);
    }
    if slice_bytes.len() <= SMALL_INLINE_TEXT_MAX {
        return arena_ref(arena).put_inline_text(slice_bytes);
    }
    if start_byte == 0 && end_byte == info.bytes.len() && info.from_view_handle {
        return handle;
    }
    let sub_chars = end_u - start_u;
    let sub_is_ascii = info.is_ascii || sub_chars == slice_bytes.len();
    let (shared_index, base_scalar, base_byte) = match info.view {
        Some(view) if !view.index.get().is_null() => (
            view.index.get(),
            view.base_scalar + start_u,
            view.base_byte + start_byte,
        ),
        _ => (std::ptr::null(), 0, 0),
    };
    arena_ref(arena)
        .put(TextView {
            flags_and_len: make_view_flags(slice_bytes.len(), sub_is_ascii),
            ptr: slice_bytes.as_ptr(),
            char_len: i64::try_from(sub_chars).unwrap_or(i64::MAX),
            index: Cell::new(shared_index),
            base_scalar,
            base_byte,
        })
        .cast::<u8>()
        .cast_const()
}

/// One text handle in the arena (static for 0 / 1-byte ASCII, inline for `<= 64` B,
/// single-allocation [`TextView`] + bytes for `> 64` B).
pub(crate) fn text_new(arena: *const Arena, bytes: &[u8]) -> *const u8 {
    if bytes.is_empty() {
        return empty_text_handle();
    }
    if bytes.len() == 1 && bytes[0] < 128 {
        return ascii_single_handle(bytes[0]);
    }
    arena.put_text(bytes)
}

/// Allocate a text value with the ABI's `[length][UTF-8 bytes]` representation.
/// Embedders that synthesize typed Faber error values use this instead of treating a diagnostic
/// string as a raw pointer.
pub fn text_from_utf8(arena: &Arena, bytes: &[u8]) -> *const u8 {
    text_new(arena, bytes)
}

pub(crate) fn text_str(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

/// The text a runtime text handle holds, lossily decoded.
///
/// # Safety
/// `handle` is a live text handle.
pub unsafe fn text_string(handle: *const u8) -> String {
    text_str(unsafe { text_bytes(handle) }).into_owned()
}

/// Render a text element with the quoted/escaped form used in typed collection displays.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_debug(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    text_new(
        arena,
        format!("{:?}", text_str(unsafe { text_bytes(text) })).as_bytes(),
    )
}

/// Print one text line (stream 0 stdout, 1 stderr).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_text(
    _arena: *const Arena,
    stream: i32,
    handle: *const u8,
) {
    emit(stream, &text_str(unsafe { text_bytes(handle) }));
}

/// Concatenate two texts into a new text.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_concat(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> *const u8 {
    let (left, right) = unsafe { (text_bytes(left), text_bytes(right)) };
    arena_ref(arena).put_text_parts(&[left, right])
}

/// Join counted text handles into one new text, writing every part once into
/// its final arena slot. One call replaces a left fold of pair concatenations,
/// which allocated a new text and re-copied the accumulated prefix per piece.
///
/// # Safety
///
/// `parts` addresses `count` well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_join(
    arena: *const Arena,
    count: i64,
    parts: *const *const u8,
) -> *const u8 {
    let count = usize::try_from(count).unwrap_or_else(|_| out_of_memory());
    let handles = unsafe { std::slice::from_raw_parts(parts, count) };
    let mut total = 0_usize;
    for handle in handles {
        let bytes = unsafe { text_bytes(*handle) };
        total = total
            .checked_add(bytes.len())
            .unwrap_or_else(|| out_of_memory());
    }
    arena_ref(arena).alloc_text_with(total, |mut cursor| {
        // SAFETY: `cursor` spans `total` writable bytes and handles point to distinct live texts.
        unsafe {
            for handle in handles {
                let bytes = text_bytes(*handle);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), cursor, bytes.len());
                cursor = cursor.add(bytes.len());
            }
        }
    })
}

/// Join a list of text handles with a separator, writing every piece once into
/// the result slot.
///
/// WHY: a left fold over the pieces concatenates pairs and re-copies the
/// accumulated prefix per element; this pass counts the total first, then copies
/// each piece and the separators between neighbours exactly once.
///
/// # Safety
///
/// `parts` addresses a well-formed list whose cells hold text handles, and
/// `separator` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_join_list(
    arena: *const Arena,
    parts: *const List,
    separator: *const u8,
) -> *const u8 {
    let cells = unsafe { list_cells(parts) };
    let separator = unsafe { text_bytes(separator) };
    let mut total = 0_usize;
    for (index, (_, value)) in cells.iter().enumerate() {
        if index > 0 {
            total = total
                .checked_add(separator.len())
                .unwrap_or_else(|| out_of_memory());
        }
        let bytes = unsafe { text_bytes(*value as *const u8) };
        total = total
            .checked_add(bytes.len())
            .unwrap_or_else(|| out_of_memory());
    }
    arena_ref(arena).alloc_text_with(total, |mut cursor| {
        // SAFETY: `cursor` spans `total` writable bytes; every handle and `separator`
        // address distinct live bytes.
        unsafe {
            for (index, (_, value)) in cells.iter().enumerate() {
                if index > 0 {
                    std::ptr::copy_nonoverlapping(separator.as_ptr(), cursor, separator.len());
                    cursor = cursor.add(separator.len());
                }
                let bytes = text_bytes(*value as *const u8);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), cursor, bytes.len());
                cursor = cursor.add(bytes.len());
            }
        }
    })
}

/// Render an integer as text, writing its digits straight into the arena slot.
///
/// # Safety
///
/// `arena` must point to a live runtime arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_i64(
    arena: *const Arena,
    value: i64,
) -> *const u8 {
    let mut digits = [0u8; 20];
    let mut cursor = digits.len();
    let mut magnitude = value.unsigned_abs();
    loop {
        cursor -= 1;
        digits[cursor] = b'0' + (magnitude % 10) as u8;
        magnitude /= 10;
        if magnitude == 0 {
            break;
        }
    }
    if value < 0 {
        cursor -= 1;
        digits[cursor] = b'-';
    }
    arena_ref(arena).put_text(&digits[cursor..])
}

/// The only Unicode scalar of a text, if it holds exactly one.
fn only_scalar(bytes: &[u8]) -> Option<char> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut chars = text.chars();
    let first = chars.next()?;
    chars.next().is_none().then_some(first)
}

pub(crate) fn char_text(arena: *const Arena, ch: char) -> *const u8 {
    let mut buffer = [0u8; 4];
    text_new(arena, ch.encode_utf8(&mut buffer).as_bytes())
}

/// A one-letter text from a text of exactly one scalar; null otherwise.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_from_text(
    _arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    match only_scalar(unsafe { text_bytes(text) }) {
        Some(_) => text,
        None => std::ptr::null(),
    }
}

/// A one-letter text from a code point; null for a surrogate or past Unicode.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_char_from_code(arena: *const Arena, value: i64) -> *const u8 {
    match u32::try_from(value).ok().and_then(char::from_u32) {
        Some(ch) => char_text(arena, ch),
        None => std::ptr::null(),
    }
}

/// A one-letter text from a decimal digit; null outside 0 to 9.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_char_from_digit(arena: *const Arena, value: i64) -> *const u8 {
    match u32::try_from(value)
        .ok()
        .and_then(|digit| char::from_digit(digit, 10))
    {
        Some(ch) => char_text(arena, ch),
        None => std::ptr::null(),
    }
}

/// The code point of a one-letter text.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_code(_arena: *const Arena, text: *const u8) -> i64 {
    only_scalar(unsafe { text_bytes(text) }).map_or(0, |ch| i64::from(u32::from(ch)))
}

/// The decimal digit a one-letter text holds, or -1.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_digit(_arena: *const Arena, text: *const u8) -> i64 {
    only_scalar(unsafe { text_bytes(text) })
        .and_then(|ch| ch.to_digit(10))
        .map_or(-1, i64::from)
}

/// Classify a single-scalar char using the Unicode digit predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_digit(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| {
        regex_program::char_is_decimal_digit(ch)
            .unwrap_or_else(|error| exit_trap(error, TrapKind::Conversion))
    }))
}

/// Classify a single-scalar char using the Unicode letter predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_letter(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) })
            .is_some_and(|ch| regex_program::char_is_letter(ch)),
    )
}

/// Classify a single-scalar char using the Unicode space predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_space(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_space(ch)),
    )
}

/// Classify a single-scalar char using the Unicode upper predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_upper(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_upper(ch)),
    )
}

/// Classify a single-scalar char using the Unicode lower predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_lower(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_lower(ch)),
    )
}

/// Classify a single-scalar char using the Unicode control predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_control(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) })
            .is_some_and(|ch| regex_program::char_is_control(ch)),
    )
}

/// Classify a single-scalar char using the Unicode ascii predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_ascii(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_ascii(ch)),
    )
}

/// The letters of a text: a list of one-letter texts, one per scalar.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_chars(
    arena: *const Arena,
    text: *const u8,
) -> *mut List {
    let active = arena_ref(arena);
    let cached = active
        .text_char_lists
        .borrow()
        .get(&(text as usize))
        .copied();
    if let Some(list) = cached {
        return list;
    }
    let items: Vec<(i32, i64)> = text_str(unsafe { text_bytes(text) })
        .chars()
        .map(|ch| (TAG_TEXT, char_text(arena, ch) as i64))
        .collect();
    let list = list_new_from(arena, &items);
    // PERF: Text handles are immutable for the active arena's lifetime. Repeated
    // iteration reuses the scalar handles; DrainCursor makes its own list copy.
    active
        .text_char_lists
        .borrow_mut()
        .insert(text as usize, list);
    list
}

/// Text equality.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_eq(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    i8::from(unsafe { text_bytes(left) == text_bytes(right) })
}

/// Text ordering by bytes: -1, 0 or 1.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_cmp(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i64 {
    match unsafe { text_bytes(left).cmp(text_bytes(right)) } {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Text length in characters (Unicode scalars).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_len(arena: *const Arena, handle: *const u8) -> i64 {
    if let Some(view) = unsafe { resolve_text_view(arena, handle) } {
        return view.char_len;
    }
    let bytes = unsafe { text_bytes(handle) };
    let (count, _) = count_text_scalars(bytes);
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// Text length in UTF-8 bytes in O(1), used for statically-known ASCII receivers.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_byte_len(
    _arena: *const Arena,
    handle: *const u8,
) -> i64 {
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    if word0 < 0 { word0 & LEN_MASK } else { word0 }
}

/// Narrow a text to ASCII: the same handle when every byte is below 0x80,
/// null otherwise.
///
/// Text bytes are UTF-8, so a non-ASCII scalar always contributes a byte at or
/// above 0x80; the byte test is the whole check. Success returns the source
/// handle unchanged, because an ASCII-only text is its own ascii form.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_ascii(
    _arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    if word0 < 0 {
        if (word0 & ASCII_FLAG) != 0 {
            handle
        } else {
            std::ptr::null()
        }
    } else if unsafe { text_bytes(handle) }.is_ascii() {
        handle
    } else {
        std::ptr::null()
    }
}

/// Parse a text as a boolean: 1 for the true word, 0 for the false word, -1
/// for any other text.
///
/// The match is exact against the program's installed display words
/// ([`tokens`]), not truthiness (operator ruling 2026-10-15), and this row
/// never aborts: the caller raises the conversion fault or applies its `⊥`.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_parse_bool(
    arena: *const Arena,
    handle: *const u8,
) -> i8 {
    let text = text_str(unsafe { text_bytes(handle) });
    crate::with_tokens(arena, |words| {
        if text == words.true_.as_str() {
            1
        } else if text == words.false_.as_str() {
            0
        } else {
            -1
        }
    })
}

/// Look up the 1-scalar character handle at `index`, returning `None` when out of bounds.
unsafe fn lookup_char_handle(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> Option<*const u8> {
    let target = usize::try_from(index).ok()?;
    let info = unsafe { inspect_text(arena, handle) };
    if target >= info.char_len {
        return None;
    }
    if info.is_ascii {
        return Some(ascii_single_handle(info.bytes[target]));
    }
    if let Some(byte_pos) = resolve_scalar_byte(arena, &info, target) {
        let width = utf8_char_width(info.bytes[byte_pos]);
        if let Some(char_bytes) = info.bytes.get(byte_pos..byte_pos + width)
            && std::str::from_utf8(char_bytes).is_ok()
        {
            return Some(text_new(arena, char_bytes));
        }
    }
    let found = text_str(info.bytes).chars().nth(target)?;
    Some(char_text(arena, found))
}

/// The character at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_index(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const u8 {
    match unsafe { lookup_char_handle(arena, handle, index) } {
        Some(character) => character,
        None => index_trap(index, Trap::TextIndexOutOfBounds),
    }
}

/// The character at `index` as an optional: none out of range.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_index_opt(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const Present {
    match unsafe { lookup_char_handle(arena, handle, index) } {
        Some(character) => arena.put(Present {
            tag: TAG_TEXT,
            bits: character as i64,
        }),
        None => std::ptr::null(),
    }
}

/// Copy the zero-based, half-open Unicode scalar interval `start..end` from
/// `bytes`, clamping both bounds as the list slice clamps them.
///
/// WHY: per-call slicing must not collect every character of the text. ASCII
/// bytes pass lossy conversion through unchanged and one byte is one scalar, so
/// the character window is the byte window; other text scans scalar boundaries
/// directly (the MIR runner's `slice_text_by_characters` semantics), keeping
/// temporary space constant regardless of input length.
fn char_window_bytes(text: &str, start: i64, end: i64) -> (usize, usize) {
    let start = usize::try_from(start.min(end)).unwrap_or(0);
    let end = usize::try_from(end).unwrap_or(0);
    // End-of-input is both a valid UTF-8 boundary and the clamp for an
    // unreached scalar offset. Equal or inverted bounds select no bytes: the
    // start capture happens first only because the end capture breaks the scan.
    let mut start_byte = text.len();
    let mut end_byte = text.len();
    for (character_index, (byte_index, _)) in text.char_indices().enumerate() {
        if character_index == start {
            start_byte = byte_index;
        }
        if character_index == end {
            end_byte = byte_index;
            break;
        }
    }
    (start_byte.min(end_byte), end_byte)
}

#[cfg(test)]
pub(crate) fn slice_text_characters(bytes: &[u8], start: i64, end: i64) -> String {
    if bytes.is_ascii() {
        let (start, end) = crate::list::clamp_range(start, end, bytes.len());
        return String::from_utf8_lossy(&bytes[start..end]).into_owned();
    }
    let text = text_str(bytes);
    let (start_byte, end_byte) = char_window_bytes(&text, start, end);
    text[start_byte..end_byte].to_owned()
}

/// Shared scalar slice for `start_i..end_i` (`start_i >= 0, end_i >= 0`), trapping
/// when outside `0..=char_len`.
unsafe fn text_slice_i128(
    arena: *const Arena,
    handle: *const u8,
    start_i: i128,
    end_i: i128,
) -> *const u8 {
    let info = unsafe { inspect_text(arena, handle) };
    let Some((start_u, end_u)) = window_inside(start_i, end_i, info.char_len) else {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: info.char_len,
            },
            TrapKind::ProgramLogic,
        );
    };
    if let Some((start_byte, end_byte)) = resolve_window_bytes(arena, &info, start_u, end_u) {
        return materialize_slice(arena, handle, &info, start_u, end_u, start_byte, end_byte);
    }
    let text = text_str(info.bytes);
    let (start_byte, end_byte) = char_window_bytes(
        &text,
        i64::try_from(start_u).unwrap_or(i64::MAX),
        i64::try_from(end_u).unwrap_or(i64::MAX),
    );
    text_new(arena, text[start_byte..end_byte].as_bytes())
}

/// A new text of the character range `start..end`; traps if out of bounds.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_slice(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *const u8 {
    window_trap_if_negative(start, end);
    unsafe { text_slice_i128(arena, handle, i128::from(start), i128::from(end)) }
}

/// Suffix slice `start..len` in characters; traps if out of bounds.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_slice_from(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
) -> *const u8 {
    window_trap_if_negative(start, start);
    let info = unsafe { inspect_text(arena, handle) };
    let start_i = i128::from(start);
    let end_i = i128::try_from(info.char_len).unwrap_or(i128::MAX);
    let Some((start_u, end_u)) = window_inside(start_i, end_i, info.char_len) else {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: info.char_len,
            },
            TrapKind::ProgramLogic,
        );
    };
    if let Some(start_byte) = resolve_scalar_byte(arena, &info, start_u) {
        return materialize_slice(
            arena,
            handle,
            &info,
            start_u,
            end_u,
            start_byte,
            info.bytes.len(),
        );
    }
    let text = text_str(info.bytes);
    let (start_byte, end_byte) = char_window_bytes(
        &text,
        i64::try_from(start_u).unwrap_or(i64::MAX),
        i64::try_from(end_u).unwrap_or(i64::MAX),
    );
    text_new(arena, text[start_byte..end_byte].as_bytes())
}

/// Pure byte-offset slice `start..end` for statically-known ASCII receivers;
/// traps if out of bounds. Performs zero UTF-8 or ASCII scans.
///
/// # Safety
///
/// `handle` addresses a well-formed ASCII text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_slice_bytes(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *const u8 {
    window_trap_if_negative(start, end);
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    let bytes = unsafe { text_bytes(handle) };
    let (start_i, end_i) = (i128::from(start), i128::from(end));
    let Some((start_u, end_u)) = window_inside(start_i, end_i, bytes.len()) else {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: bytes.len(),
            },
            TrapKind::ProgramLogic,
        );
    };
    let slice_bytes = &bytes[start_u..end_u];
    if slice_bytes.is_empty() {
        return empty_text_handle();
    }
    if slice_bytes.len() == 1 && slice_bytes[0] < 128 {
        return ascii_single_handle(slice_bytes[0]);
    }
    if slice_bytes.len() <= SMALL_INLINE_TEXT_MAX {
        return arena_ref(arena).put_inline_text(slice_bytes);
    }
    if start_u == 0 && end_u == bytes.len() && word0 < 0 {
        return handle;
    }
    arena_ref(arena)
        .put(TextView {
            flags_and_len: make_view_flags(slice_bytes.len(), true),
            ptr: slice_bytes.as_ptr(),
            char_len: i64::try_from(slice_bytes.len()).unwrap_or(i64::MAX),
            index: Cell::new(std::ptr::null()),
            base_scalar: 0,
            base_byte: 0,
        })
        .cast::<u8>()
        .cast_const()
}

/// A transformed text: 0 uppercase, 1 lowercase, 2 trim.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_map(
    arena: *const Arena,
    handle: *const u8,
    mode: i32,
) -> *const u8 {
    let text = text_str(unsafe { text_bytes(handle) });
    let changed = match mode {
        0 => text.to_uppercase(),
        1 => text.to_lowercase(),
        _ => text.trim().to_owned(),
    };
    text_new(arena, changed.as_bytes())
}

/// A text test: 0 starts-with, 1 ends-with.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_test(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
    mode: i32,
) -> i8 {
    let left = text_str(unsafe { text_bytes(left) });
    let right = text_str(unsafe { text_bytes(right) });
    i8::from(match mode {
        0 => left.starts_with(&*right),
        1 => left.ends_with(&*right),
        _ => left.contains(&*right),
    })
}

/// Find a needle at or after a character offset, returning an optional character index.
///
/// # Safety
///
/// Both handles address well-formed texts and `arena` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_find(
    arena: *const Arena,
    handle: *const u8,
    needle: *const u8,
    offset: i64,
) -> *const Present {
    if offset < 0 {
        return std::ptr::null();
    }
    let text = text_str(unsafe { text_bytes(handle) });
    let needle = text_str(unsafe { text_bytes(needle) });
    let Ok(offset) = usize::try_from(offset) else {
        return std::ptr::null();
    };
    let byte_offset = if offset == 0 {
        0
    } else if let Some((byte, _)) = text.char_indices().nth(offset) {
        byte
    } else if text.chars().count() == offset {
        text.len()
    } else {
        return std::ptr::null();
    };
    match text[byte_offset..].find(&*needle) {
        Some(byte) => arena.put(Present {
            tag: TAG_INT,
            bits: (offset + text[byte_offset..byte_offset + byte].chars().count()) as i64,
        }),
        None => std::ptr::null(),
    }
}

/// The pieces of a text between delimiters.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_split(
    arena: *const Arena,
    handle: *const u8,
    delimiter: *const u8,
) -> *mut List {
    let text = text_str(unsafe { text_bytes(handle) });
    let delimiter = text_str(unsafe { text_bytes(delimiter) });
    let items: Vec<(i32, i64)> = text
        .split(&*delimiter)
        .map(|part| (TAG_TEXT, text_new(arena, part.as_bytes()) as i64))
        .collect();
    list_new_from(arena, &items)
}

/// A text with every occurrence of `from` replaced by `to`.
///
/// # Safety
///
/// All handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_replace(
    arena: *const Arena,
    handle: *const u8,
    from: *const u8,
    to: *const u8,
) -> *const u8 {
    let text = text_str(unsafe { text_bytes(handle) });
    let from = text_str(unsafe { text_bytes(from) });
    let to = text_str(unsafe { text_bytes(to) });
    text_new(arena, text.replace(&*from, &to).as_bytes())
}

/// A copy of the range of a text (in characters) an interval names; a range
/// that does not lie fully inside the text ends the run.
///
/// # Safety
///
/// `text` is a well-formed text handle and `interval` a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_range(
    arena: *const Arena,
    text: *const u8,
    interval: *const List,
) -> *const u8 {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = usize::try_from(unsafe { interval_stride(interval) }).unwrap_or(usize::MAX);
    window_trap_if_negative(start, end);
    let (start_i, end_i) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    if stride == 1 {
        return unsafe { text_slice_i128(arena, text, start_i, end_i) };
    }
    let info = unsafe { inspect_text(arena, text) };
    let Some((start_u, end_u)) = window_inside(start_i, end_i, info.char_len) else {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: info.char_len,
            },
            TrapKind::ProgramLogic,
        );
    };
    if start_u == end_u {
        return empty_text_handle();
    }
    if info.is_ascii {
        let sampled: Vec<u8> = info.bytes[start_u..end_u]
            .iter()
            .copied()
            .step_by(stride)
            .collect();
        return text_new(arena, &sampled);
    }
    if let Some((start_byte, end_byte)) = resolve_window_bytes(arena, &info, start_u, end_u)
        && let Ok(sub_str) = std::str::from_utf8(&info.bytes[start_byte..end_byte])
    {
        let window: String = sub_str.chars().step_by(stride).collect();
        return text_new(arena, window.as_bytes());
    }
    let window: String = text_str(info.bytes)
        .chars()
        .skip(start_u)
        .take(end_u - start_u)
        .step_by(stride)
        .collect();
    text_new(arena, window.as_bytes())
}

/// A non-negative integer as fixed-width, zero-padded, lowercase digits in
/// radix 2, 8 or 16; null when it is negative or wider than `width`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_pack(
    arena: *const Arena,
    value: i64,
    width: i64,
    radix: i32,
) -> *const u8 {
    let Ok(magnitude) = u64::try_from(value) else {
        return std::ptr::null();
    };
    let digits = match radix {
        16 => format!("{magnitude:x}"),
        2 => format!("{magnitude:b}"),
        8 => format!("{magnitude:o}"),
        _ => return std::ptr::null(),
    };
    let width = usize::try_from(width).unwrap_or(0);
    if digits.len() > width {
        return std::ptr::null();
    }
    text_new(arena, format!("{digits:0>width$}").as_bytes())
}

/// Text to a list of UTF-8, UTF-16 or UTF-32 units tagged as raw bits.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_encode(
    arena: *const Arena,
    text: *const u8,
    width: i32,
) -> *mut List {
    let source = text_str(unsafe { text_bytes(text) });
    let (tag, units): (i32, Vec<i64>) = match width {
        8 => (TAG_BITS, source.bytes().map(i64::from).collect()),
        16 => (TAG_BITS + 1, source.encode_utf16().map(i64::from).collect()),
        _ => (
            TAG_BITS + 2,
            source.chars().map(|ch| i64::from(u32::from(ch))).collect(),
        ),
    };
    list_new_from(
        arena,
        &units
            .into_iter()
            .map(|unit| (tag, unit))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// Encode a UTF-8 text handle directly into a 1 B/byte [`crate::packed_byte_list::PackedByteList`].
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_encode_packed(
    arena: *const Arena,
    text: *const u8,
) -> *mut crate::packed_byte_list::PackedByteList {
    crate::packed_byte_list::packed_new_from(arena, unsafe { text_bytes(text) })
}

#[cfg(test)]
#[path = "text_test.rs"]
mod text_test;

#[cfg(test)]
#[path = "text_child_test.rs"]
mod text_child_test;
