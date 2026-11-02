//! Character-indexed slicing of `textus` values.
//!
//! Faber indexes text by Unicode scalar value, not by byte. Immutable text
//! storage retains ASCII metadata, so ASCII slices use byte offsets without
//! rescanning the whole source. Unicode slices walk scalar boundaries only up
//! to the requested end. Neither path materializes all source characters.

use super::value::Text;

/// Returns the characters `start..end` of `text`, clamped to its length.
///
/// An inverted range yields the empty string, matching the earlier
/// collect-and-slice behaviour. ASCII detection and scalar length come from
/// immutable storage metadata, avoiding a full-text scan on each parser step.
pub(crate) fn slice_text_by_characters(text: &Text, start: usize, end: usize) -> String {
    let ascii = text.is_ascii();
    let text = text.as_str();
    let start = start.min(end);
    if ascii {
        let end = end.min(text.len());
        let start = start.min(end);
        return text[start..end].to_owned();
    }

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
    text[start_byte.min(end_byte)..end_byte].to_owned()
}
