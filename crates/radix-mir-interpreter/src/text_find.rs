//! Character-indexed text search for the MIR collection dispatcher.

/// Search from a validated non-negative scalar offset, returning a scalar index.
/// An empty needle matches at the end boundary, but not beyond it.
pub(crate) fn find_text(text: &str, needle: &str, offset: usize) -> Option<usize> {
    let byte_offset = match text.char_indices().nth(offset) {
        Some((byte, _)) => byte,
        None if text.chars().count() == offset => text.len(),
        None => return None,
    };
    let suffix = &text[byte_offset..];
    let byte = suffix.find(needle)?;
    Some(offset + suffix[..byte].chars().count())
}
