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

#[test]
fn complex_cell_decodes_to_the_runner_complex_value() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("complex-cell-decode-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: the arena is live for this entry; the pair is the runtime's own layout.
        let pair = unsafe {
            faber_rt_clif::__faber_clif_v1_complex_new(arena, 1.5, -2.5, (1 << 16) | (11 << 8) | 52)
        };
        let decoded = with_bridge(arena, |state| {
            cell_value(
                arena,
                state,
                i32::try_from(abi::TAG_COMPLEX).expect("complex tag fits i32"),
                pair as i64,
            )
        });
        let ok = decoded == Value::Complex(1.5, -2.5);
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        i32::from(!ok)
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn complex_f64_tensor_reads_and_flatten_encode_runtime_cells() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("complex-tensor-cell-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let complex_tag = abi::TAG_COMPLEX as i32;
        let pair = faber_rt_clif::__faber_clif_v1_complex_new(
            arena,
            1.0000000000000002,
            -2.5,
            (1 << 16) | (11 << 8) | 52,
        );
        // SAFETY: lists, complex pair, and tensor handles remain live for the entry.
        unsafe {
            faber_rt_clif::__faber_clif_v1_list_push(arena, shape, abi::TAG_INT as i32, 2);
            faber_rt_clif::__faber_clif_v1_list_push(arena, index, abi::TAG_INT as i32, 1);
            let tensor = tensor_create(
                arena,
                complex_tag,
                pair as i64,
                shape,
                device::TENSOR_KIND_CF64,
            );
            let other = faber_rt_clif::__faber_clif_v1_complex_new(
                arena,
                -3.5,
                4.25,
                (1 << 16) | (11 << 8) | 52,
            );
            tensor_set(arena, tensor, index, complex_tag, other as i64);
            let check = |bits: i64, re: f64, im: f64| {
                let decoded =
                    with_bridge(arena, |state| cell_value(arena, state, complex_tag, bits));
                assert_eq!(decoded, Value::Complex(re, im));
            };
            check(tensor_get(arena, tensor, index), -3.5, 4.25);
            check(tensor_get_rank1(arena, tensor, 0), 1.0000000000000002, -2.5);
            check(tensor_index(arena, tensor, 1), -3.5, 4.25);
            let optional = tensor_get_opt(arena, tensor, index);
            let (tag, bits) =
                faber_rt_clif::optional_cell(optional as *const faber_rt_clif::Present)
                    .expect("in-range optional read");
            assert_eq!(tag, complex_tag);
            check(bits, -3.5, 4.25);
            let cells = list_cells(arena, tensor_flatten(arena, tensor, complex_tag));
            assert_eq!(cells.len(), 2);
            assert_eq!(cells[0].0, complex_tag);
            assert_eq!(cells[1].0, complex_tag);
            check(cells[0].1, 1.0000000000000002, -2.5);
            check(cells[1].1, -3.5, 4.25);
            // A complex sum crosses back as one boxed pair rounded to the declared kind.
            check(
                tensor_sum(arena, tensor, device::TENSOR_KIND_CF64),
                -2.5,
                1.75,
            );
            check(
                tensor_sum(arena, tensor, device::TENSOR_KIND_CF32),
                -2.5,
                1.75,
            );
            for (format, large, expected) in [
                (radix_types::FloatFormat::F16, 2048.0, 2048.0),
                (radix_types::FloatFormat::BF16, 256.0, 256.0),
                (
                    radix_types::FloatFormat::new(true, 4, 3).unwrap(),
                    16.0,
                    16.0,
                ),
            ] {
                let packed = (i32::from(format.is_signed()) << 16)
                    | (i32::from(format.exp_bits()) << 8)
                    | i32::from(format.mant_bits());
                let first =
                    faber_rt_clif::__faber_clif_v1_complex_new(arena, large, -large, packed);
                let second = faber_rt_clif::__faber_clif_v1_complex_new(arena, 1.0, -1.0, packed);
                let tensor = tensor_create(
                    arena,
                    complex_tag,
                    first as i64,
                    shape,
                    device::TENSOR_KIND_CF64,
                );
                tensor_set(arena, tensor, index, complex_tag, second as i64);
                check(
                    tensor_sum(arena, tensor, device::complex_sum_kind_code(format)),
                    expected,
                    -expected,
                );
                check(
                    tensor_sum(arena, tensor, device::TENSOR_KIND_CF64),
                    large + 1.0,
                    -large - 1.0,
                );
            }
            // A binary32 component sum re-rounds its pair, so 2^24 + 1 stays even there.
            let cf32_format = (1 << 16) | (8 << 8) | 23;
            let even =
                faber_rt_clif::__faber_clif_v1_complex_new(arena, 16777216.0, 0.0, cf32_format);
            let one = faber_rt_clif::__faber_clif_v1_complex_new(arena, 1.0, 0.0, cf32_format);
            let narrow = tensor_create(
                arena,
                complex_tag,
                even as i64,
                shape,
                device::TENSOR_KIND_CF32,
            );
            tensor_set(arena, narrow, index, complex_tag, one as i64);
            check(
                tensor_sum(arena, narrow, device::TENSOR_KIND_CF32),
                16777216.0,
                0.0,
            );
            check(
                tensor_sum(arena, narrow, device::TENSOR_KIND_CF64),
                16777217.0,
                0.0,
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn unbacked_seed_is_distinct_from_a_backed_rank_zero_scalar() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("rank-zero-seed"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: the lists and arena are live during this entry.
        unsafe {
            faber_rt_clif::__faber_clif_v1_list_push(arena, flat, abi::TAG_INT as i32, 42);
            let seed = tensor_empty(arena);
            let scalar = tensor_from_flat(arena, flat, shape, device::DENSE_KIND_I64, 0, 0, 0);
            let empty_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let no_cells = faber_rt_clif::__faber_clif_v1_list_new(arena);
            faber_rt_clif::__faber_clif_v1_list_push(arena, empty_shape, abi::TAG_INT as i32, 0);
            let empty_axis = tensor_from_flat(
                arena,
                no_cells,
                empty_shape,
                device::DENSE_KIND_I64,
                0,
                0,
                0,
            );
            assert_eq!(tensor_unbacked_seed(arena, seed), 1);
            assert_eq!(tensor_unbacked_seed(arena, scalar), 0);
            assert_eq!(tensor_unbacked_seed(arena, empty_axis), 0);
            assert_eq!(tensor_index(arena, scalar, 0), 42);
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry follows the runtime ABI.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
