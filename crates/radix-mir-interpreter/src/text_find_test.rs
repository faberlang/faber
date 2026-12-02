use super::text_find::find_text;

#[test]
fn find_text_uses_scalar_indices_and_boundaries() {
    assert_eq!(find_text("aé🦊é", "é", 0), Some(1));
    assert_eq!(find_text("aé🦊é", "é", 2), Some(3));
    assert_eq!(find_text("aé🦊é", "🦊é", 1), Some(2));
    assert_eq!(find_text("aé🦊é", "z", 0), None);
    assert_eq!(find_text("aé🦊é", "", 4), Some(4));
    assert_eq!(find_text("aé🦊é", "é", 4), None);
    assert_eq!(find_text("aé🦊é", "", 5), None);
    assert_eq!(find_text("aé🦊é", "", usize::MAX), None);
    assert_eq!(find_text("", "", 0), Some(0));
    assert_eq!(find_text("e\u{301}x", "\u{301}", 0), Some(1));
    // Offsets and matches use Unicode scalars, not grapheme clusters or bytes.
    assert_eq!(find_text("e\u{301}e\u{301}", "e\u{301}", 1), Some(2));
    assert_eq!(find_text("🦊🦊🦊", "🦊🦊", 1), Some(1));
    assert_eq!(find_text("🦊🦊🦊", "🦊🦊", 2), None);
    assert_eq!(find_text("é", "", 0), Some(0));
}
