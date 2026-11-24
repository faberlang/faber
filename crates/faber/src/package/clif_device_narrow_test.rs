//! The bridge's checked integer tensor narrowing: an out-of-range cell reports the
//! conversion message instead of trapping, as the runtime's own checked entry does.

use super::*;

#[test]
fn checked_integer_tensor_narrowing_reports_out_of_range_without_trapping() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-narrow-checked-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let wide_flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let wide_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: every list and tensor belongs to this run's arena and registry.
        unsafe {
            for value in [200, 7] {
                push_cell(arena, wide_flat, abi::TAG_INT as i32, value);
            }
            push_cell(arena, wide_shape, abi::TAG_INT as i32, 2);
            let wide = tensor_from_flat(
                arena,
                wide_flat,
                wide_shape,
                device::TENSOR_KIND_I16,
                0,
                0,
                0,
            );
            assert_eq!(
                tensor_narrow_checked(arena, wide, device::TENSOR_KIND_I8),
                0,
                "a cell outside i8 returns the zero handle instead of trapping"
            );
            let message = tensor_narrow_failure(arena);
            assert_eq!(
                read_text_cell(message),
                radix_runtime_contract::trap::text::conversion_out_of_range("numerus", "numerus")
            );

            let fitting_flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let fitting_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for value in [12, -5] {
                push_cell(arena, fitting_flat, abi::TAG_INT as i32, value);
            }
            push_cell(arena, fitting_shape, abi::TAG_INT as i32, 2);
            let fitting = tensor_from_flat(
                arena,
                fitting_flat,
                fitting_shape,
                device::TENSOR_KIND_I16,
                0,
                0,
                0,
            );
            let narrowed = tensor_narrow_checked(arena, fitting, device::TENSOR_KIND_I8);
            assert_ne!(narrowed, 0, "a fitting tensor returns its fresh handle");
            let flat = tensor_flatten(arena, narrowed, abi::TAG_INT as i32);
            assert_eq!(
                list_cells(arena, flat),
                vec![(abi::TAG_INT as i32, 12), (abi::TAG_INT as i32, -5)]
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// The dense-float bridge methods read plain binary64 series and store typed results
/// directly, without boxed carriers: every operator, both float kinds, a scalar operand on
/// either side, and the exact sums agree with the boxed path's carriers, rounding, and
/// result kinds.
#[test]
fn dense_float_tensor_methods_keep_the_boxed_path_carriers_and_sums() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("dense-float-method-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let float_bits = |value: f64| i64::from_ne_bytes(value.to_bits().to_ne_bytes());
        // SAFETY: every handle names a tensor of this run's registry, and each fresh flat
        // list is consumed before another is created.
        let status = unsafe {
            let tensor_with_shape = |values: &[f64], dimensions: &[i64], kind: i64| {
                let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
                let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for value in values {
                    push_cell(arena, flat, abi::TAG_FLOAT as i32, float_bits(*value));
                }
                for dimension in dimensions {
                    push_cell(arena, shape, abi::TAG_INT as i32, *dimension);
                }
                tensor_from_flat(arena, flat, shape, kind, 0, 0, 0)
            };
            let tensor_with =
                |values: &[f64], kind: i64| tensor_with_shape(values, &[values.len() as i64], kind);
            let flattened = |handle: i64| {
                let actual = tensor_flatten(arena, handle, abi::TAG_FLOAT as i32);
                list_cells(arena, actual)
                    .into_iter()
                    .map(|(_, bits)| f64::from_bits(bits as u64))
                    .collect::<Vec<f64>>()
            };
            let kind_of = |handle: i64| {
                with_bridge(arena, |state| {
                    lookup_tensor(arena, state, handle).borrow().data.kind()
                })
            };
            let mut failures = 0;
            let left = tensor_with(&[1.5, 3.0], device::DENSE_KIND_F64);
            let right = tensor_with(&[2.0, 4.0], device::DENSE_KIND_F64);
            let scalar = float_bits(2.0);
            let tensor_tag = abi::TAG_TENSOR as i32;
            let float_tag = abi::TAG_FLOAT as i32;
            let mut expect = |actual: Vec<f64>, expected: &[f64], kind: Option<DenseKind>| {
                if actual != expected.to_vec() || kind != Some(DenseKind::F64) {
                    failures += 1;
                }
            };
            let added = tensor_method(
                arena,
                0,
                tensor_tag,
                left,
                tensor_tag,
                right,
                device::DENSE_KIND_F64,
            );
            expect(flattened(added), &[3.5, 7.0], kind_of(added));
            let subtracted = tensor_method(
                arena,
                1,
                tensor_tag,
                added,
                tensor_tag,
                right,
                device::DENSE_KIND_F64,
            );
            expect(flattened(subtracted), &[1.5, 3.0], kind_of(subtracted));
            let scaled = tensor_method(
                arena,
                2,
                tensor_tag,
                left,
                float_tag,
                scalar,
                device::DENSE_KIND_F64,
            );
            expect(flattened(scaled), &[3.0, 6.0], kind_of(scaled));
            let divided = tensor_method(
                arena,
                3,
                tensor_tag,
                scaled,
                float_tag,
                scalar,
                device::DENSE_KIND_F64,
            );
            expect(flattened(divided), &[1.5, 3.0], kind_of(divided));
            let scalar_left = tensor_method(
                arena,
                1,
                float_tag,
                scalar,
                tensor_tag,
                right,
                device::DENSE_KIND_F64,
            );
            expect(flattened(scalar_left), &[0.0, -2.0], kind_of(scalar_left));
            // Unequal tensor ranks decline the direct path; the established rank extension
            // still broadcasts the trailing dimension across the two rows.
            let matrix = tensor_with_shape(&[1.0, 2.0, 3.0, 4.0], &[2, 2], device::DENSE_KIND_F64);
            let row = tensor_with_shape(&[10.0, 20.0], &[2], device::DENSE_KIND_F64);
            let broadcast = tensor_method(
                arena,
                0,
                tensor_tag,
                matrix,
                tensor_tag,
                row,
                device::DENSE_KIND_F64,
            );
            expect(
                flattened(broadcast),
                &[11.0, 22.0, 13.0, 24.0],
                kind_of(broadcast),
            );
            let negated = tensor_method(
                arena,
                5,
                tensor_tag,
                left,
                float_tag,
                0,
                device::DENSE_KIND_F64,
            );
            expect(flattened(negated), &[-1.5, -3.0], kind_of(negated));
            let total = tensor_sum(arena, added, device::DENSE_KIND_F64);
            if f64::from_bits(total as u64) != 10.5 {
                failures += 1;
            }
            // Binary32 results narrow each carrier through the boxed path's rounding:
            // one third is not representable in binary32, so the quotient keeps the
            // rounded bits.
            let narrow_divisor = float_bits(3.0);
            let narrow = tensor_with(&[1.0, 3.0], device::DENSE_KIND_F32);
            let narrow_result = tensor_method(
                arena,
                3,
                tensor_tag,
                narrow,
                float_tag,
                narrow_divisor,
                device::DENSE_KIND_F32,
            );
            let values = flattened(narrow_result);
            let kind = kind_of(narrow_result);
            if values != [f64::from(1.0_f32 / 3.0), 1.0] || kind != Some(DenseKind::F32) {
                failures += 1;
            }
            let narrow_total = tensor_sum(arena, narrow_result, device::DENSE_KIND_F32);
            let expected_sum = f64::from(1.0_f32 / 3.0) + 1.0;
            if f64::from_bits(narrow_total as u64) != expected_sum {
                failures += 1;
            }
            failures
        };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
