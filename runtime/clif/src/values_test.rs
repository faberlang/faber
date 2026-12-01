use super::*;

#[test]
fn float32_display_and_equality_follow_runtime_contract() {
    let f32_one_tenth = f64::from(0.1_f32).to_bits().cast_signed();
    assert_eq!(element_text(TAG_FLOAT32, f32_one_tenth), "0.1");

    let pos_zero = 0.0_f64.to_bits().cast_signed();
    let neg_zero = (-0.0_f64).to_bits().cast_signed();
    let nan = f64::NAN.to_bits().cast_signed();
    assert!(element_equal(TAG_FLOAT, pos_zero, neg_zero));
    assert!(!element_equal(TAG_FLOAT, nan, nan));
}

#[test]
fn duplicate_byte_list_keeps_appends_independent() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = crate::test_arena_ptr();
    let source = list_new_from(arena, &[(TAG_BITS, 1)]);
    let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, source as i64) } as *mut List;
    unsafe {
        __faber_clif_v1_list_push(arena, copied, TAG_BITS, 2);
        __faber_clif_v1_list_push(arena, source, TAG_BITS, 3);
        __faber_clif_v1_list_push(arena, source, TAG_BITS, 4);
        assert_eq!(
            list_ref(copied).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 2)]
        );
        assert_eq!(
            list_ref(source).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 3), (TAG_BITS, 4)]
        );
    }
}

#[test]
fn duplicate_nested_list_copies_inner_storage() {
    use crate::list::{__faber_clif_v1_list_push, list_ref};

    let arena = crate::test_arena_ptr();
    let inner = list_new_from(arena, &[(TAG_BITS, 1)]);
    let outer = list_new_from(arena, &[(TAG_LIST, inner as i64)]);
    let copied = unsafe { __faber_clif_v1_duplicate(arena, TAG_LIST, outer as i64) } as *mut List;
    unsafe {
        let copied_inner = list_ref(copied).items.as_slice()[0].1 as *mut List;
        __faber_clif_v1_list_push(arena, copied_inner, TAG_BITS, 2);
        assert_eq!(list_ref(inner).items.as_slice(), &[(TAG_BITS, 1)]);
        assert_eq!(
            list_ref(copied_inner).items.as_slice(),
            &[(TAG_BITS, 1), (TAG_BITS, 2)]
        );
    }
}
