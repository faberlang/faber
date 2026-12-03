use super::*;

#[test]
fn b16_tensor_keeps_typed_dense_storage_across_create_store_and_read() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("b16-tensor-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let idx0 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let idx3 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let tag_b16 = (abi::TAG_BITS + 1) as i32;
        // SAFETY: arena and lists are live for the duration of this entry.
        unsafe {
            faber_rt_clif::__faber_clif_v1_list_push(arena, shape, abi::TAG_INT as i32, 4);
            faber_rt_clif::__faber_clif_v1_list_push(arena, idx0, abi::TAG_INT as i32, 0);
            faber_rt_clif::__faber_clif_v1_list_push(arena, idx3, abi::TAG_INT as i32, 3);
            let handle = tensor_create(arena, tag_b16, 0, shape, device::TENSOR_KIND_U16);
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                assert_eq!(
                    tensor.borrow().data.kind(),
                    Some(DenseKind::I64),
                    "tensor<b16> must stay on typed dense storage, not fall back to boxed cells"
                );
            });
            tensor_set(arena, handle, idx0, tag_b16, 1024);
            tensor_set(arena, handle, idx3, tag_b16, 0xffff);
            assert_eq!(tensor_get_rank1(arena, handle, 0), 1024);
            assert_eq!(tensor_get_rank1(arena, handle, 1), 0);
            assert_eq!(tensor_get_rank1(arena, handle, 3), 0xffff);
        }
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
