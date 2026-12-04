use super::*;

#[test]
fn complex_list_reformat_preserves_values_and_narrow_display() {
    let arena = crate::test_arena_ptr();
    let source = alloc_complex(arena, f64::from(0.1_f32), -2.0, F64_PACKED_FMT);
    let list = list_new_from(arena, &[(TAG_COMPLEX, source as i64)]);
    let formatted = __faber_clif_v1_complex_list_reformat(arena, list, (1 << 16) | (8 << 8) | 23);
    let items = unsafe { list_ref(formatted) }.items.as_slice();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].0, TAG_COMPLEX);
    let output = items[0].1 as *const u8;
    assert_eq!(unsafe { complex_text(output) }, "0.1 - 2.0i");
    assert_eq!(unsafe { complex_ref(output) }.re, f64::from(0.1_f32));
    assert_eq!(unsafe { complex_ref(source) }.narrow, 0);
    let empty = list_new_from(arena, &[]);
    let result = __faber_clif_v1_complex_list_reformat(arena, empty, F64_PACKED_FMT);
    assert!(unsafe { list_ref(result) }.items.is_empty());
}
