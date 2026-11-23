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
