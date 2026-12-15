//! UTF-8 text handles, character classification, slicing, searching, and encoding.

use radix_runtime_contract::trap::text::window_inside;
use radix_runtime_contract::trap::{Trap, TrapKind};

use crate::arena::{Arena, ArenaPointer, out_of_memory};
use crate::interval::{interval_parts, interval_stride};
use crate::list::{List, clamp_range, list_cells, list_new_from};
use crate::values::{Present, TAG_BITS, TAG_CHAR, TAG_INT, TAG_TEXT};
use crate::{
    emit, exit_contract_trap, exit_trap, index_trap, regex_program, window_trap_if_negative,
};

/// Text handles point at `[len: i64][bytes...]` (literals are static data in
/// that shape; computed texts are leaked allocations of it).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
pub(crate) unsafe fn text_bytes<'a>(handle: *const u8) -> &'a [u8] {
    let length = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    unsafe { std::slice::from_raw_parts(handle.add(8), usize::try_from(length).unwrap_or(0)) }
}

/// One text handle: `[len: i64][bytes...]` in the arena, the layout the
/// generated literals are baked in.
pub(crate) fn text_new(arena: *const Arena, bytes: &[u8]) -> *const u8 {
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
    let arena = unsafe { &*arena };
    arena.put_text_parts(&[left, right])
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
    let arena = unsafe { &*arena };
    let size = size_of::<i64>()
        .checked_add(total)
        .unwrap_or_else(|| out_of_memory());
    let slot = arena.alloc_raw(size, align_of::<i64>());
    let header = i64::try_from(total)
        .unwrap_or_else(|_| out_of_memory())
        .to_ne_bytes();
    // SAFETY: `slot` spans the checked header-plus-parts extent; each handle is a distinct live text.
    unsafe {
        std::ptr::copy_nonoverlapping(header.as_ptr(), slot, size_of::<i64>());
        let mut cursor = slot.add(size_of::<i64>());
        for handle in handles {
            let bytes = text_bytes(*handle);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), cursor, bytes.len());
            cursor = cursor.add(bytes.len());
        }
    }
    slot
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
    let arena = unsafe { &*arena };
    let size = size_of::<i64>()
        .checked_add(total)
        .unwrap_or_else(|| out_of_memory());
    let slot = arena.alloc_raw(size, align_of::<i64>());
    let header = i64::try_from(total)
        .unwrap_or_else(|_| out_of_memory())
        .to_ne_bytes();
    // SAFETY: `slot` spans the checked header-plus-pieces extent; every handle is a
    // distinct live text and the separator is copied between neighbours only.
    unsafe {
        std::ptr::copy_nonoverlapping(header.as_ptr(), slot, size_of::<i64>());
        let mut cursor = slot.add(size_of::<i64>());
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
    slot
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
    let arena = unsafe { &*arena };
    arena.put_text(&digits[cursor..])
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
    let arena_ref = unsafe { &*arena };
    let cached = arena_ref
        .text_char_lists
        .borrow()
        .get(&(text as usize))
        .copied();
    if let Some(list) = cached {
        return list;
    }
    let items: Vec<(i32, i64)> = text_str(unsafe { text_bytes(text) })
        .chars()
        .map(|ch| (TAG_CHAR, char_text(arena, ch) as i64))
        .collect();
    let list = list_new_from(arena, &items);
    // PERF: Text handles are immutable for the program lifetime. Repeated
    // iteration reuses the scalar handles; DrainCursor makes its own list copy.
    arena_ref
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

/// Text length in characters.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_len(_arena: *const Arena, handle: *const u8) -> i64 {
    let bytes = unsafe { text_bytes(handle) };
    // ASCII bytes pass lossy conversion through unchanged and one byte is one
    // scalar, so the byte length is the character count without decoding.
    if bytes.is_ascii() {
        return i64::try_from(bytes.len()).unwrap_or(i64::MAX);
    }
    let count = text_str(bytes).chars().count();
    i64::try_from(count).unwrap_or(i64::MAX)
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
    if unsafe { text_bytes(handle) }.is_ascii() {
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
    let bytes = unsafe { text_bytes(handle) };
    // ASCII: the scalar at `index` is the byte at `index`; lossy conversion is
    // the identity, so no character scan is needed.
    if bytes.is_ascii() {
        let found = usize::try_from(index).ok().and_then(|at| bytes.get(at));
        return match found {
            Some(&byte) => {
                let mut buffer = [0_u8; 4];
                text_new(arena, (byte as char).encode_utf8(&mut buffer).as_bytes())
            }
            None => index_trap(index, Trap::TextIndexOutOfBounds),
        };
    }
    let text = text_str(bytes);
    match usize::try_from(index)
        .ok()
        .and_then(|at| text.chars().nth(at))
    {
        Some(found) => {
            let mut buffer = [0_u8; 4];
            text_new(arena, found.encode_utf8(&mut buffer).as_bytes())
        }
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
    let bytes = unsafe { text_bytes(handle) };
    // ASCII: the scalar at `index` is the byte at `index`; lossy conversion is
    // the identity, so no character scan is needed.
    if bytes.is_ascii() {
        let found = usize::try_from(index).ok().and_then(|at| bytes.get(at));
        return match found {
            Some(&byte) => {
                let mut buffer = [0_u8; 4];
                let character = text_new(arena, (byte as char).encode_utf8(&mut buffer).as_bytes());
                arena.put(Present {
                    tag: TAG_CHAR,
                    bits: character as i64,
                })
            }
            None => std::ptr::null(),
        };
    }
    let text = text_str(bytes);
    match usize::try_from(index)
        .ok()
        .and_then(|at| text.chars().nth(at))
    {
        Some(found) => {
            let mut buffer = [0_u8; 4];
            let character = text_new(arena, found.encode_utf8(&mut buffer).as_bytes());
            arena.put(Present {
                tag: TAG_CHAR,
                bits: character as i64,
            })
        }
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

pub(crate) fn slice_text_characters(bytes: &[u8], start: i64, end: i64) -> String {
    if bytes.is_ascii() {
        let (start, end) = clamp_range(start, end, bytes.len());
        return String::from_utf8_lossy(&bytes[start..end]).into_owned();
    }
    let text = text_str(bytes);
    let (start_byte, end_byte) = char_window_bytes(&text, start, end);
    text[start_byte..end_byte].to_owned()
}

/// The bytes a text slice selects, borrowed from the source text when the
/// window is exact.
///
/// WHY: the slice result is written into the arena right after this scan, so
/// staging it through an owned `String` allocated on the heap and copied the
/// bytes a second time. ASCII bytes are scalars one-to-one and a valid UTF-8
/// window scanned on scalar boundaries is exact, so only text that is not
/// valid UTF-8 (the defensive path; text handles are well-formed) still goes
/// through the lossy owned form.
fn slice_text_byte_window(bytes: &[u8], start: i64, end: i64) -> std::borrow::Cow<'_, [u8]> {
    if bytes.is_ascii() {
        let (start, end) = clamp_range(start, end, bytes.len());
        return std::borrow::Cow::Borrowed(&bytes[start..end]);
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let (start_byte, end_byte) = char_window_bytes(text, start, end);
        return std::borrow::Cow::Borrowed(&bytes[start_byte..end_byte]);
    }
    std::borrow::Cow::Owned(slice_text_characters(bytes, start, end).into_bytes())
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
    let bytes = unsafe { text_bytes(handle) };
    let char_len = if bytes.is_ascii() {
        bytes.len()
    } else {
        text_str(bytes).chars().count()
    };
    let (start_i, end_i) = (i128::from(start), i128::from(end));
    if window_inside(start_i, end_i, char_len).is_none() {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: char_len,
            },
            TrapKind::ProgramLogic,
        );
    }
    let sliced = slice_text_byte_window(bytes, start, end);
    text_new(arena, &sliced)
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
    let text = text_str(unsafe { text_bytes(text) });
    let chars: Vec<char> = text.chars().collect();
    let (start, end) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    match window_inside(start, end, chars.len()) {
        Some((start, end)) => {
            let window: String = chars[start..end].iter().step_by(stride).collect();
            text_new(arena, window.as_bytes())
        }
        None => exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start,
                end,
                len: chars.len(),
            },
            TrapKind::ProgramLogic,
        ),
    }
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

#[cfg(test)]
#[path = "text_test.rs"]
mod text_test;
