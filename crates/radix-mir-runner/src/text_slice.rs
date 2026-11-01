//! Character-indexed slicing of `textus` values.
//!
//! Faber indexes text by Unicode scalar value, not by byte. The runner keeps text
//! as a Rust `String`, so a slice must turn character positions into byte
//! offsets. Collecting every character into a vector does that, but it
//! allocates the whole text on each call, and parsers written in Faber slice in
//! their inner loops. ASCII text takes the direct byte route; other text walks
//! the character boundaries once and stops at the end of the slice.

/// Returns the characters `start..end` of `text`, clamped to its length.
///
/// An inverted range yields the empty string, matching the earlier
/// collect-and-slice behaviour.
pub(crate) fn slice_text_by_characters(text: &str, start: usize, end: usize) -> String {
    let start = start.min(end);
    if text.is_ascii() {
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
