use super::*;

#[test]
fn text_join_writes_header_and_parts_without_alignment_casts() {
    let arena = crate::test_arena_ptr();
    let parts = [
        text_new(arena, b"sal"),
        text_new(arena, b""),
        text_new(arena, "ve 🌍".as_bytes()),
    ];
    let joined = unsafe { __faber_clif_v1_text_join(arena, 3, parts.as_ptr()) };
    assert_eq!(unsafe { text_bytes(joined) }, "salve 🌍".as_bytes());
}

#[test]
fn text_list_join_handles_empty_unicode_and_separators() {
    let arena = crate::test_arena_ptr();
    let separator = text_new(arena, " 🌍 ".as_bytes());
    let items: Vec<_> = ["α", "", "β"]
        .iter()
        .map(|s| (TAG_TEXT, text_new(arena, s.as_bytes()) as i64))
        .collect();
    let list = list_new_from(arena, &items);
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, list, separator) };
    assert_eq!(unsafe { text_bytes(joined) }, "α 🌍  🌍 β".as_bytes());
    let empty = list_new_from(arena, &[]);
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, empty, separator) };
    assert_eq!(unsafe { text_bytes(joined) }, b"");
    let no_separator = text_new(arena, b"");
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, list, no_separator) };
    assert_eq!(unsafe { text_bytes(joined) }, "αβ".as_bytes());
}

#[test]
fn text_module_has_no_clippy_suppressions() {
    assert!(!include_str!("text.rs").contains("clippy::"));
}
