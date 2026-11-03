//! Unicode-scalar windows for the MIR interpreter's text collection slice intrinsic.
//!
//! `runtime.rs` evaluates the receiver and converts both bounds with `Value::as_index` before
//! calling this helper with an immutable `Text` and zero-based, half-open scalar offsets. This file
//! maps that window to UTF-8 boundaries and returns an owned `String`; the dispatcher wraps it in a
//! fresh `Value::Str`. Text storage, metadata, and single-character indexing belong to `value.rs`.
//!
//! `Text` construction keeps the cached ASCII flag consistent with the immutable bytes, allowing
//! direct byte slicing for ASCII. Other text is traversed by scalar boundaries, without collecting
//! every character. Bounds are clamped, not diagnosed. This helper only allocates result text: it
//! does not mutate the input, use the host, or render diagnostics. Operand/index errors belong to
//! the runtime dispatcher and are handled before entry.

use super::value::Text;

/// Copy the zero-based, half-open Unicode scalar interval `start..end` from `text`.
///
/// Both bounds clamp to the scalar count; equal or inverted bounds produce an empty string.
/// Every `usize` bound is accepted without a bounds error. Offsets count scalars, not UTF-8 bytes
/// or grapheme clusters: a window can separate a combining mark from its base character. The result
/// preserves the selected bytes without normalization and owns them independently of `text`.
///
/// The cached ASCII flag permits constant-time boundary lookup followed by copying the selected
/// bytes. Non-ASCII text scans from the beginning to the requested end boundary or end of input,
/// even for an empty window. Neither path uses the cached scalar count or builds a character/index
/// vector; temporary space beyond the returned string is constant. There is no host interaction or
/// mutation, and valid `Text` metadata keeps all byte slices on UTF-8 boundaries.
pub(crate) fn slice_text_by_characters(text: &Text, start: usize, end: usize) -> String {
    let ascii = text.is_ascii();
    let text = text.as_str();
    let start = start.min(end);
    if ascii {
        // Immutability makes the cached ASCII flag a boundary proof: each byte is one scalar,
        // so only the selected bytes need to be visited, even for a window near the end.
        let end = end.min(text.len());
        let start = start.min(end);
        return text[start..end].to_owned();
    }

    // End-of-input is both a valid UTF-8 boundary and the clamp for an unreached scalar offset.
    // Keep byte offsets rather than collecting characters so storage scales only with the result.
    let mut start_byte = text.len();
    let mut end_byte = text.len();
    for (character_index, (byte_index, _)) in text.char_indices().enumerate() {
        if character_index == start {
            start_byte = byte_index;
        }
        if character_index == end {
            end_byte = byte_index;
            // Capture start first: equal or originally inverted bounds must select no bytes.
            break;
        }
    }
    text[start_byte.min(end_byte)..end_byte].to_owned()
}
