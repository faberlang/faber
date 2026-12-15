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

#[test]
fn complex_division_extreme_cancellation() {
    let arena = crate::test_arena_ptr();
    let s = 2.0_f64.powi(1022);
    let u = 2.0_f64.powi(-52);
    let a = (1.25 + 3.0 * u) * s;
    let b = -2.0 * (1.25 + 2.0 * u) * s;
    let expected = 2.0_f64.powi(970) / 1.25;
    for (num, den) in [((a, b), (1.0, 0.5)), ((b, a), (0.5, 1.0))] {
        let lhs = alloc_complex(arena, num.0, num.1, F64_PACKED_FMT);
        let rhs = alloc_complex(arena, den.0, den.1, F64_PACKED_FMT);
        let out = __faber_clif_v1_complex_binary(arena, 3, lhs, rhs, F64_PACKED_FMT);
        assert_eq!(unsafe { complex_ref(out) }.re.to_bits(), expected.to_bits());
    }
    // Exercise the exponent-separated fallback and the ordinary and exceptional paths
    // through the actual runtime entry point as well.
    for (num, den, expected) in [
        ((1e308, 1e-308), (1e-308, 0.0), (f64::INFINITY, 1.0)),
        ((11.0, -2.0), (1.0, -2.0), (3.0, 4.0)),
        ((1.0, 1.0), (f64::INFINITY, 0.0), (0.0, 0.0)),
    ] {
        let lhs = alloc_complex(arena, num.0, num.1, F64_PACKED_FMT);
        let rhs = alloc_complex(arena, den.0, den.1, F64_PACKED_FMT);
        let out = __faber_clif_v1_complex_binary(arena, 3, lhs, rhs, F64_PACKED_FMT);
        let result = unsafe { complex_ref(out) };
        assert_eq!(result.re, expected.0);
        assert!((result.im - expected.1).abs() < 1e-12);
    }
}
