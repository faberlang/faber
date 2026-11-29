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
fn text_module_has_no_clippy_suppressions() {
    assert!(!include_str!("text.rs").contains("clippy::"));
}
