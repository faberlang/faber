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

/// Copying a row-sized source into a middle row of the base writes exactly
/// that window's `extent × stride` cells and leaves every other row alone.
#[test]
fn window_copy_into_writes_exactly_the_window_rows() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-window-capacity"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let base_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: the lists and arena are live during this entry.
        unsafe {
            faber_rt_clif::__faber_clif_v1_list_push(arena, base_shape, abi::TAG_INT as i32, 4);
            faber_rt_clif::__faber_clif_v1_list_push(arena, base_shape, abi::TAG_INT as i32, 2);
            faber_rt_clif::__faber_clif_v1_list_push(arena, row_shape, abi::TAG_INT as i32, 2);
            let base = tensor_create(
                arena,
                abi::TAG_FLOAT as i32,
                0.0_f64.to_bits() as i64,
                base_shape,
                device::DENSE_KIND_F64,
            );
            let row = tensor_create(
                arena,
                abi::TAG_FLOAT as i32,
                1.0_f64.to_bits() as i64,
                row_shape,
                device::DENSE_KIND_F64,
            );
            tensor_slice_view_copy_into(arena, base, 1, 1, row);
            let one = 1.0_f64.to_bits() as i64;
            let zero = 0.0_f64.to_bits() as i64;
            let cells: Vec<i64> = (0..8)
                .map(|index| tensor_index(arena, base, index))
                .collect();
            assert_eq!(cells, [zero, zero, one, one, zero, zero, zero, zero]);
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry follows the runtime ABI.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// A source longer than the window's `extent × stride` capacity traps with
/// the window-bounds code even though it still fits the remaining base:
/// a one-row window of two cells in a four-row base, a four-cell source,
/// and six cells of base room behind the window.
#[test]
fn oversized_window_source_traps_window_bounds_not_remaining_base() {
    use radix_runtime_contract::tensor::ERR_SECTIO_WINDOW_BOUNDS;
    use radix_runtime_contract::trap::{TrapKind, exit_status, trap_line};
    const PROBE: &str = "FABER_HOST_TENSOR_WINDOW_OVERSIZED_SOURCE_PROBE";
    const TEST_PATH: &str = "package::clif_device::cells::b16_dense_tests::oversized_window_source_traps_window_bounds_not_remaining_base";
    if std::env::var_os(PROBE).is_some() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: run_program supplies its live arena.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("tensor-window-oversized-source"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let base_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let source_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            // SAFETY: the lists and arena are live during this entry.
            unsafe {
                faber_rt_clif::__faber_clif_v1_list_push(arena, base_shape, abi::TAG_INT as i32, 4);
                faber_rt_clif::__faber_clif_v1_list_push(arena, base_shape, abi::TAG_INT as i32, 2);
                faber_rt_clif::__faber_clif_v1_list_push(
                    arena,
                    source_shape,
                    abi::TAG_INT as i32,
                    4,
                );
                let base = tensor_create(
                    arena,
                    abi::TAG_FLOAT as i32,
                    0,
                    base_shape,
                    device::DENSE_KIND_F64,
                );
                let source = tensor_create(
                    arena,
                    abi::TAG_FLOAT as i32,
                    0,
                    source_shape,
                    device::DENSE_KIND_F64,
                );
                tensor_slice_view_copy_into(arena, base, 1, 1, source);
            }
            // A panic inside the extern "C" entry would abort instead of
            // unwinding; report the missing trap with a plain exit status.
            eprintln!("oversized window source returned instead of trapping");
            std::process::exit(101);
        }
        // SAFETY: entry follows the runtime ABI; the trap exits before it returns.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("oversized window source must trap, entry returned {status}");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", TEST_PATH, "--nocapture"])
        .env(PROBE, "1")
        .output()
        .expect("spawn the tensor window trap probe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(exit_status(TrapKind::ProgramLogic)),
        "{stderr}"
    );
    let last_line = stderr.lines().last().unwrap_or_default();
    assert_eq!(last_line, trap_line(ERR_SECTIO_WINDOW_BOUNDS), "{stderr}");
}

unsafe fn test_install_bridge() {
    install_host_tensors(
        Vec::new(),
        PathBuf::from("tensor-from-bytes-test"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
}

unsafe fn test_byte_list(arena: &Arena, bytes: &[u8]) -> *mut List {
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
    let tag_b8 = abi::TAG_BITS as i32;
    for &byte in bytes {
        unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, list, tag_b8, i64::from(byte)) };
    }
    list
}

unsafe fn test_shape_list(arena: &Arena, dims: &[i64]) -> *mut List {
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
    for &dim in dims {
        unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, list, abi::TAG_INT as i32, dim) };
    }
    list
}

#[test]
fn tensor_from_bytes_decodes_dense_and_small_widths_with_endian_and_length_checks() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        unsafe { test_install_bridge() };

        // Empty tensors: [0] and [0, 4] with empty bytes.
        for dims in [&[0_i64][..], &[0_i64, 4_i64][..]] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, &[]),
                    test_shape_list(arena, dims),
                    device::DENSE_KIND_U32,
                    0,
                )
            };
            assert_ne!(handle, 0);
            assert_eq!(unsafe { tensor_length(arena, handle) }, 0);
        }

        // U32 LE & BE with nontrivial bit patterns (including high bit set).
        let u32_words: [u32; 4] = [0x0000_0000, 0x0102_0304, 0xdead_beef, 0x8000_0001];
        let u32_le: Vec<u8> = u32_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let u32_be: Vec<u8> = u32_words.iter().flat_map(|w| w.to_be_bytes()).collect();
        for (raw, flags) in [(&u32_le, 0), (&u32_be, 1)] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, raw),
                    test_shape_list(arena, &[4]),
                    device::DENSE_KIND_U32,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                let borrowed = tensor.borrow();
                assert_eq!(
                    borrowed.data.with_slice::<u32, _>(|s| s.to_vec()),
                    Some(u32_words.to_vec()),
                    "u32 flags={flags}"
                );
            });
            for (i, &word) in u32_words.iter().enumerate() {
                assert_eq!(
                    unsafe { tensor_get_rank1(arena, handle, i as i64) } as u32,
                    word
                );
            }
        }

        // F32 LE & BE with nontrivial bit patterns (-0.0, 1.5, -42.25, subnormal, NaN payload).
        let f32_bits: [u32; 5] = [
            (-0.0_f32).to_bits(),
            1.5_f32.to_bits(),
            (-42.25_f32).to_bits(),
            0x0000_0001,
            0x7fc0_1234,
        ];
        let f32_le: Vec<u8> = f32_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let f32_be: Vec<u8> = f32_bits.iter().flat_map(|b| b.to_be_bytes()).collect();
        for (raw, flags) in [(&f32_le, 0), (&f32_be, 1)] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, raw),
                    test_shape_list(arena, &[5]),
                    device::DENSE_KIND_F32,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                let borrowed = tensor.borrow();
                let actual_bits = borrowed.data.with_slice::<f32, _>(|vals| {
                    vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                });
                assert_eq!(actual_bits, Some(f32_bits.to_vec()), "f32 flags={flags}");
            });
        }

        // Small-integer widening: i8, i16 (LE/BE), u16 (LE/BE).
        let i8_handle = unsafe {
            tensor_from_bytes(
                arena,
                test_byte_list(arena, &[0x00, 0x7f, 0x80, 0xff]),
                test_shape_list(arena, &[4]),
                device::TENSOR_KIND_I8,
                0,
            )
        };
        assert_ne!(i8_handle, 0);
        let i8_vals: Vec<i64> = (0..4)
            .map(|i| unsafe { tensor_get_rank1(arena, i8_handle, i) })
            .collect();
        assert_eq!(i8_vals, vec![0, 127, -128, -1]);

        let i16_vals_expected = vec![-32768_i64, -2, 0, 32767];
        let i16_le: Vec<u8> = i16_vals_expected
            .iter()
            .flat_map(|&v| (v as i16).to_le_bytes())
            .collect();
        let i16_be: Vec<u8> = i16_vals_expected
            .iter()
            .flat_map(|&v| (v as i16).to_be_bytes())
            .collect();
        for (raw, flags) in [(&i16_le, 0), (&i16_be, 1)] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, raw),
                    test_shape_list(arena, &[4]),
                    device::TENSOR_KIND_I16,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            let actual: Vec<i64> = (0..4)
                .map(|i| unsafe { tensor_get_rank1(arena, handle, i) })
                .collect();
            assert_eq!(actual, i16_vals_expected, "i16 flags={flags}");
        }

        let u16_vals_expected = vec![0_i64, 0x0102, 0x8001, 0xffff];
        let u16_le: Vec<u8> = u16_vals_expected
            .iter()
            .flat_map(|&v| (v as u16).to_le_bytes())
            .collect();
        let u16_be: Vec<u8> = u16_vals_expected
            .iter()
            .flat_map(|&v| (v as u16).to_be_bytes())
            .collect();
        for (raw, flags) in [(&u16_le, 0), (&u16_be, 1)] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, raw),
                    test_shape_list(arena, &[4]),
                    device::TENSOR_KIND_U16,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            let actual: Vec<i64> = (0..4)
                .map(|i| unsafe { tensor_get_rank1(arena, handle, i) })
                .collect();
            assert_eq!(actual, u16_vals_expected, "u16 flags={flags}");
        }

        // Recoverable length failures: BOTH short and long return zero handle on device bridge.
        for (raw, dims, kind, flags) in [
            (&u32_le[..15], &[4_i64][..], device::DENSE_KIND_U32, 0),
            (&u32_le[..], &[3_i64][..], device::DENSE_KIND_U32, 0),
            (&f32_le[..19], &[5_i64][..], device::DENSE_KIND_F32, 1),
            (&f32_le[..], &[4_i64][..], device::DENSE_KIND_F32, 1),
            (&[1_u8][..], &[0_i64, 4_i64][..], device::DENSE_KIND_U8, 0),
            (&i16_le[..7], &[4_i64][..], device::TENSOR_KIND_I16, 0),
            (&u16_be[..], &[3_i64][..], device::TENSOR_KIND_U16, 1),
            (&[1_u8, 2][..], &[1_i64][..], device::TENSOR_KIND_I8, 0),
        ] {
            let handle = unsafe {
                tensor_from_bytes(
                    arena,
                    test_byte_list(arena, raw),
                    test_shape_list(arena, dims),
                    kind,
                    flags,
                )
            };
            assert_eq!(handle, 0, "expected length failure for kind={kind}");
        }

        // Child arena allocation followed by detach/release and a device consumer (`tensor_sum`).
        let prev = unsafe { faber_rt_clif::__faber_clif_v1_arena_enter(arena) };
        let child_bytes = unsafe { test_byte_list(arena, &f32_le) };
        let child_shape = unsafe { test_shape_list(arena, &[5]) };
        let child_f32 = unsafe {
            tensor_from_bytes(arena, child_bytes, child_shape, device::DENSE_KIND_F32, 0)
        };
        let child_u32 = unsafe {
            tensor_from_bytes(
                arena,
                test_byte_list(arena, &u32_le),
                test_shape_list(arena, &[4]),
                device::DENSE_KIND_U32,
                0,
            )
        };
        let detached = unsafe { faber_rt_clif::__faber_clif_v1_arena_detach(arena, prev) };
        unsafe { faber_rt_clif::__faber_clif_v1_arena_release(arena, detached) };
        assert_ne!(child_f32, 0);
        assert_ne!(child_u32, 0);
        let got_f32_1 =
            f64::from_bits(unsafe { tensor_get_rank1(arena, child_f32, 1) } as u64) as f32;
        assert_eq!(got_f32_1.to_bits(), 1.5_f32.to_bits());
        let expected_u32_sum: i64 = u32_words.iter().map(|&w| i64::from(w)).sum();
        assert_eq!(
            unsafe { tensor_sum(arena, child_u32, device::DENSE_KIND_U32) },
            expected_u32_sum
        );

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_to_bytes_bridge_symbol_shadows_runtime() {
    let bridge = bridge_symbols();
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge.iter().copied());
    let name = device::TENSOR_TO_BYTES.name;
    assert_eq!(bridge.iter().filter(|(key, _)| *key == name).count(), 1);
    assert_eq!(
        symbols
            .iter()
            .rev()
            .find(|(key, _)| *key == name)
            .map(|(_, ptr)| *ptr),
        Some(tensor_to_bytes as *const u8)
    );

    let packed_name = device::TENSOR_TO_PACKED_BYTES.name;
    assert_eq!(
        bridge.iter().filter(|(key, _)| *key == packed_name).count(),
        1
    );
    assert_eq!(
        symbols
            .iter()
            .rev()
            .find(|(key, _)| *key == packed_name)
            .map(|(_, ptr)| *ptr),
        Some(tensor_to_packed_bytes as *const u8)
    );
}

#[test]
fn tensor_to_packed_bytes_matches_legacy_and_handles_views_deferred_and_device() {
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{DeviceToken, ElementRange, KernelDispatcher};
    use radix_mir_values::tensor_edge::{
        BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
    };
    use std::cell::Cell;

    struct DeviceState {
        data: std::sync::Arc<radix_mir_values::dense::DenseCell>,
        downloads: Rc<Cell<usize>>,
        generation: Rc<Cell<u32>>,
    }

    impl KernelDispatcher for DeviceState {
        fn dispatch(
            &mut self,
            _: radix_mir::MirFunctionId,
            _: &mut [Value],
            _: Span,
        ) -> Result<Option<Value>, radix_mir_values::RunnerError> {
            Ok(None)
        }

        fn make_host_current(
            &mut self,
            _: DeviceToken,
            _: ElementRange,
        ) -> Result<(), radix_mir_values::RunnerError> {
            let generation = self.generation.get();
            self.downloads.set(self.downloads.get() + 1);
            assert!(
                self.data
                    .set(0, &Value::Int(i64::from(0x1000 + generation)))
            );
            assert!(
                self.data
                    .set(1, &Value::Int(i64::from(0x2000 + generation)))
            );
            Ok(())
        }
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-to-packed-bytes-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let check_parity = |tensor: &TensorValue, width: i32, flags: i32, label: &str| {
            let handle = with_bridge(arena, |state| {
                tensor_handle(state, &Rc::new(RefCell::new(tensor.clone())))
            });
            let before_boxed = tensor.data.boxed_elements();
            let direct_packed = unsafe { tensor_to_packed_bytes(arena, handle, width, flags) };
            let after_boxed = tensor.data.boxed_elements();
            if tensor.data.is_deferred_zeros() {
                with_bridge(arena, |state| {
                    let actual = lookup_tensor(arena, state, handle);
                    assert!(actual.borrow().data.is_deferred_zeros(), "{label}");
                });
            }
            if tensor.is_dense_row_major() {
                assert_eq!(
                    after_boxed, before_boxed,
                    "{label}: contiguous fast path must not box elements"
                );
            }
            let direct = unsafe { faber_rt_clif::packed_bytes(direct_packed) }.to_vec();
            let legacy_list = unsafe { tensor_to_bytes(arena, handle, width, flags) };
            let legacy: Vec<u8> = unsafe { list_cells(arena, legacy_list) }
                .into_iter()
                .map(|(_, bits)| bits as u8)
                .collect();
            assert_eq!(direct, legacy, "{label}");
            direct
        };

        let u32_values = vec![0_u32, 1, 0x0102_0304, 0x8000_0000, 0xdead_beef, u32::MAX];
        let u32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::U32(u32_values.clone()), vec![2, 3])
                .expect("u32 tensor");
        for (big, flags) in [(false, 0), (true, 1)] {
            let actual = check_parity(&u32_tensor, 4, flags, "u32 contiguous");
            let expected: Vec<u8> = u32_values
                .iter()
                .flat_map(|&v| {
                    if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .collect();
            assert_eq!(actual, expected, "u32 exact bytes big={big}");
        }

        let i32_values = vec![i32::MIN, -0x0102_0304, -1, 0, 1, i32::MAX];
        let i32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::I32(i32_values.clone()), vec![2, 3])
                .expect("i32 tensor");
        let i32_transposed = i32_tensor.transposed_view().expect("transposed i32");
        for (big, flags) in [(false, 0), (true, 1)] {
            let actual = check_parity(&i32_tensor, 4, flags, "i32 contiguous");
            let expected: Vec<u8> = i32_values
                .iter()
                .flat_map(|&v| {
                    if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .collect();
            assert_eq!(actual, expected, "i32 exact bytes big={big}");
            check_parity(&i32_transposed, 4, flags, "transposed i32");
        }

        let f32_values = vec![
            0.0_f32,
            -0.0_f32,
            1.5_f32,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_0001),
            f32::from_bits(0x7f80_0001),
        ];
        let f32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::F32(f32_values), vec![3, 3])
                .expect("f32 tensor");
        for flags in [4, 5] {
            let actual = check_parity(&f32_tensor, 4, flags, "f32 contiguous");
            assert_eq!(actual.len(), 36);
        }

        // Empty shape, rank-0 scalar, prefix/offset/strided/transposed views, clamped edge shift.
        let empty = TensorValue::try_contiguous_typed(DenseStorage::U32(Vec::new()), vec![0, 3])
            .expect("empty u32");
        assert!(check_parity(&empty, 4, 0, "empty u32").is_empty());
        let scalar = TensorValue::try_contiguous_typed(DenseStorage::F32(vec![-0.0_f32]), vec![])
            .expect("scalar f32");
        assert_eq!(
            check_parity(&scalar, 4, 4, "scalar -0.0 f32"),
            vec![0, 0, 0, 0x80]
        );
        let prefix = u32_tensor.sliced_axis_zero(0, 1, 1).expect("prefix slice");
        assert_eq!(check_parity(&prefix, 4, 0, "prefix u32").len(), 12);
        let flat_u32 = TensorValue::try_contiguous_typed(
            DenseStorage::U32(vec![10, 20, 30, 40, 50, 60]),
            vec![6],
        )
        .expect("flat u32");
        check_parity(
            &flat_u32.sliced_axis_zero(0, 6, 2).expect("strided slice"),
            4,
            0,
            "strided u32",
        );
        check_parity(
            &flat_u32.sliced_axis_zero(1, 4, 1).expect("offset slice"),
            4,
            1,
            "offset u32 be",
        );
        let mut shifted = u32_tensor.clone();
        shifted.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0]));
        assert!(
            shifted.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Clamp))
        );
        check_parity(&shifted, 4, 0, "clamped shifted u32");

        // Deferred zeros stay unmaterialized on direct packed export.
        for kind in [DenseKind::U32, DenseKind::I32, DenseKind::F32] {
            let flags = if matches!(kind, DenseKind::F32) { 4 } else { 0 };
            let deferred =
                TensorValue::try_contiguous_typed(DenseStorage::fresh_zeros(kind, 4), vec![2, 2])
                    .expect("deferred zeros");
            assert_eq!(
                check_parity(&deferred, 4, flags, "deferred zeros"),
                vec![0; 16]
            );
            assert!(
                deferred.data.is_deferred_zeros(),
                "serialization must not materialize deferred zeros"
            );
        }

        // Repeated device writes trigger download without boxing elements.
        let device_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::U32(vec![0, 0]), vec![2])
                .expect("u32 device tensor");
        let downloads = Rc::new(Cell::new(0));
        let generation = Rc::new(Cell::new(1));
        let hook: radix_mir_values::kernel_dispatch::ResidencyHook =
            Rc::new(RefCell::new(DeviceState {
                data: device_tensor.data.clone(),
                downloads: Rc::clone(&downloads),
                generation: Rc::clone(&generation),
            }));
        let device_handle = with_bridge(arena, |state| {
            tensor_handle(state, &Rc::new(RefCell::new(device_tensor.clone())))
        });
        for expected_gen in [1_u32, 2_u32] {
            generation.set(expected_gen);
            device_tensor.mark_device_resident(
                DeviceToken(expected_gen.into()),
                Rc::clone(&hook),
                false,
            );
            let before_boxed = device_tensor.data.boxed_elements();
            let encoded = unsafe { tensor_to_packed_bytes(arena, device_handle, 4, 0) };
            assert_eq!(
                device_tensor.data.boxed_elements(),
                before_boxed,
                "generation {expected_gen}: device serialization must not box elements"
            );
            let expected: Vec<u8> = [0x1000 + expected_gen, 0x2000 + expected_gen]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                unsafe { faber_rt_clif::packed_bytes(encoded) },
                expected.as_slice(),
                "generation {expected_gen}"
            );
            assert_eq!(downloads.get(), expected_gen as usize);
        }

        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_to_bytes_matches_legacy_route_across_i32_u32_f32_views_edges_and_deferred() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        use radix_mir_values::dense::DenseStorage;
        use radix_mir_values::tensor_edge::{
            BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
        };
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-to-bytes-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let check_parity = |tensor: &TensorValue, tag: i64, width: i32, flags: i32, label: &str| {
            let handle = with_bridge(arena, |state| {
                tensor_handle(state, &Rc::new(RefCell::new(tensor.clone())))
            });
            let before_boxed = tensor.data.boxed_elements();
            let direct_list = unsafe { tensor_to_bytes(arena, handle, width, flags) };
            let after_boxed = tensor.data.boxed_elements();
            if tensor.data.is_deferred_zeros() {
                with_bridge(arena, |state| {
                    let actual = lookup_tensor(arena, state, handle);
                    assert!(actual.borrow().data.is_deferred_zeros(), "{label}");
                });
            }
            if tensor.is_dense_row_major() && !tensor.data.is_deferred_zeros() {
                assert_eq!(
                    after_boxed, before_boxed,
                    "{label}: contiguous fast path must not box elements"
                );
            }
            let direct = unsafe { list_cells(arena, direct_list) };
            let legacy_flat = unsafe { tensor_flatten(arena, handle, tag as i32) };
            let legacy = unsafe {
                list_cells(
                    arena,
                    faber_rt_clif::__faber_clif_v1_list_encode_bytes(
                        arena,
                        legacy_flat,
                        width,
                        flags,
                    ),
                )
            };
            assert_eq!(direct, legacy, "{label}");
            direct
        };

        let u32_values = vec![0_u32, 1, 0x0102_0304, 0x8000_0000, 0xdead_beef, u32::MAX];
        let u32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::U32(u32_values.clone()), vec![2, 3])
                .expect("u32 tensor");
        for (big, flags) in [(false, 0), (true, 1)] {
            let actual = check_parity(&u32_tensor, abi::TAG_INT, 4, flags, "u32 contiguous");
            let expected: Vec<(i32, i64)> = u32_values
                .iter()
                .flat_map(|&v| {
                    if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .map(|b| (abi::TAG_BITS as i32, i64::from(b)))
                .collect();
            assert_eq!(actual, expected, "u32 exact bytes big={big}");
        }

        let i32_values = vec![i32::MIN, -0x0102_0304, -1, 0, 1, i32::MAX];
        let i32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::I32(i32_values.clone()), vec![2, 3])
                .expect("i32 tensor");
        let i32_transposed = i32_tensor.transposed_view().expect("transposed i32");
        for (big, flags) in [(false, 0), (true, 1)] {
            let actual = check_parity(&i32_tensor, abi::TAG_INT, 4, flags, "i32 contiguous");
            let expected: Vec<(i32, i64)> = i32_values
                .iter()
                .flat_map(|&v| {
                    if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .map(|b| (abi::TAG_BITS as i32, i64::from(b)))
                .collect();
            assert_eq!(actual, expected, "i32 exact bytes big={big}");
            check_parity(&i32_transposed, abi::TAG_INT, 4, flags, "transposed i32");
        }
        let i32_prefix = i32_tensor.sliced_axis_zero(0, 1, 1).expect("i32 prefix");
        check_parity(&i32_prefix, abi::TAG_INT, 4, 0, "prefix i32");
        let i32_offset = i32_tensor.sliced_axis_zero(1, 2, 1).expect("i32 offset");
        check_parity(&i32_offset, abi::TAG_INT, 4, 1, "offset i32");

        let f32_values = vec![
            0.0_f32,
            -0.0_f32,
            1.5_f32,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_0001),
            f32::from_bits(0x7f80_0001),
        ];
        let f32_tensor =
            TensorValue::try_contiguous_typed(DenseStorage::F32(f32_values), vec![3, 3])
                .expect("f32 tensor");
        for flags in [4, 5] {
            let actual = check_parity(&f32_tensor, abi::TAG_FLOAT32, 4, flags, "f32 contiguous");
            assert_eq!(actual.len(), 36);
        }

        // Empty shape, rank-0 scalar, and contiguous partial prefix.
        let empty = TensorValue::try_contiguous_typed(DenseStorage::U32(Vec::new()), vec![0, 3])
            .expect("empty u32");
        assert!(check_parity(&empty, abi::TAG_INT, 4, 0, "empty u32").is_empty());
        let scalar = TensorValue::try_contiguous_typed(DenseStorage::F32(vec![-0.0_f32]), vec![])
            .expect("scalar f32");
        assert_eq!(
            check_parity(&scalar, abi::TAG_FLOAT32, 4, 4, "scalar -0.0 f32"),
            vec![
                (abi::TAG_BITS as i32, 0),
                (abi::TAG_BITS as i32, 0),
                (abi::TAG_BITS as i32, 0),
                (abi::TAG_BITS as i32, 0x80),
            ]
        );
        let prefix = u32_tensor.sliced_axis_zero(0, 1, 1).expect("prefix slice");
        assert!(prefix.is_dense_row_major());
        assert_eq!(
            check_parity(&prefix, abi::TAG_INT, 4, 0, "prefix u32").len(),
            12
        );

        // Strided, offset, and transposed non-contiguous views.
        let flat_u32 = TensorValue::try_contiguous_typed(
            DenseStorage::U32(vec![10, 20, 30, 40, 50, 60]),
            vec![6],
        )
        .expect("flat u32");
        let strided = flat_u32.sliced_axis_zero(0, 6, 2).expect("strided slice");
        check_parity(&strided, abi::TAG_INT, 4, 0, "strided u32");
        let offset = flat_u32.sliced_axis_zero(1, 4, 1).expect("offset slice");
        check_parity(&offset, abi::TAG_INT, 4, 1, "offset u32 be");
        let transposed = u32_tensor.transposed_view().expect("transposed u32");
        check_parity(&transposed, abi::TAG_INT, 4, 0, "transposed u32");

        // Shifted view with built-in clamp edge policy.
        let mut shifted = u32_tensor.clone();
        shifted.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0]));
        assert!(
            shifted.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Clamp))
        );
        check_parity(&shifted, abi::TAG_INT, 4, 0, "clamped shifted u32");

        // Deferred zeros stay unmaterialized on serialization.
        let deferred = TensorValue::try_contiguous_typed(
            DenseStorage::fresh_zeros(DenseKind::U32, 4),
            vec![2, 2],
        )
        .expect("deferred zeros u32");
        let deferred_bytes = check_parity(&deferred, abi::TAG_INT, 4, 0, "deferred zeros u32");
        assert_eq!(deferred_bytes.len(), 16);
        assert!(
            deferred_bytes
                .iter()
                .all(|&(tag, byte)| tag == abi::TAG_BITS as i32 && byte == 0),
            "deferred zeros encode as zero bytes"
        );
        assert!(
            deferred.data.is_deferred_zeros(),
            "serialization must not materialize deferred zeros"
        );

        let deferred_i32 = TensorValue::try_contiguous_typed(
            DenseStorage::fresh_zeros(DenseKind::I32, 4),
            vec![2, 2],
        )
        .expect("deferred zeros i32");
        assert!(deferred_i32.data.is_deferred_zeros());
        for flags in [0, 1] {
            let bytes = check_parity(&deferred_i32, abi::TAG_INT, 4, flags, "deferred zeros i32");
            assert_eq!(bytes, vec![(abi::TAG_BITS as i32, 0); 16]);
        }

        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_from_bytes_2mib_round_trip_matches_every_byte() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        unsafe { test_install_bridge() };

        const BYTES_LEN: usize = 2 * 1024 * 1024;
        const ELEMS: usize = BYTES_LEN / 4;
        let raw: Vec<u8> = (0..BYTES_LEN)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) ^ (i >> 8)) as u8)
            .collect();
        let byte_list = unsafe { test_byte_list(arena, &raw) };
        let shape = unsafe { test_shape_list(arena, &[ELEMS as i64]) };

        // U32 LE: check every single output byte.
        let t_start = std::time::Instant::now();
        let u32_handle =
            unsafe { tensor_from_bytes(arena, byte_list, shape, device::DENSE_KIND_U32, 0) };
        let u32_elapsed = t_start.elapsed();
        assert_ne!(u32_handle, 0);
        with_bridge(arena, |state| {
            let tensor = lookup_tensor(arena, state, u32_handle);
            let borrowed = tensor.borrow();
            let checked = borrowed.data.with_slice::<u32, _>(|words| {
                assert_eq!(words.len(), ELEMS);
                for (i, &word) in words.iter().enumerate() {
                    assert_eq!(word.to_le_bytes(), raw[i * 4..i * 4 + 4], "u32 elem {i}");
                }
            });
            assert!(checked.is_some(), "expected U32 dense storage");
        });

        // F32 BE: check every single output byte.
        let t_start = std::time::Instant::now();
        let f32_handle =
            unsafe { tensor_from_bytes(arena, byte_list, shape, device::DENSE_KIND_F32, 1) };
        let f32_elapsed = t_start.elapsed();
        assert_ne!(f32_handle, 0);
        with_bridge(arena, |state| {
            let tensor = lookup_tensor(arena, state, f32_handle);
            let borrowed = tensor.borrow();
            let checked = borrowed.data.with_slice::<f32, _>(|vals| {
                assert_eq!(vals.len(), ELEMS);
                for (i, &val) in vals.iter().enumerate() {
                    assert_eq!(val.to_be_bytes(), raw[i * 4..i * 4 + 4], "f32 elem {i}");
                }
            });
            assert!(checked.is_some(), "expected F32 dense storage");
        });

        eprintln!(
            "tensor_from_bytes 2MiB: u32_le={:.3}ms f32_be={:.3}ms",
            u32_elapsed.as_secs_f64() * 1000.0,
            f32_elapsed.as_secs_f64() * 1000.0
        );

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_to_bytes_downloads_repeated_device_writes_without_scalar_reads() {
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{DeviceToken, ElementRange, KernelDispatcher};
    use std::cell::Cell;

    struct DeviceState {
        data: std::sync::Arc<radix_mir_values::dense::DenseCell>,
        downloads: Rc<Cell<usize>>,
        generation: Rc<Cell<u32>>,
    }

    impl KernelDispatcher for DeviceState {
        fn dispatch(
            &mut self,
            _: radix_mir::MirFunctionId,
            _: &mut [Value],
            _: Span,
        ) -> Result<Option<Value>, radix_mir_values::RunnerError> {
            Ok(None)
        }

        fn make_host_current(
            &mut self,
            _: DeviceToken,
            _: ElementRange,
        ) -> Result<(), radix_mir_values::RunnerError> {
            let generation = self.generation.get();
            self.downloads.set(self.downloads.get() + 1);
            assert!(
                self.data
                    .set(0, &Value::Int(i64::from(0x1000 + generation)))
            );
            assert!(
                self.data
                    .set(1, &Value::Int(i64::from(0x2000 + generation)))
            );
            Ok(())
        }
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-to-bytes-residency"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let tensor = TensorValue::try_contiguous_typed(DenseStorage::U32(vec![0, 0]), vec![2])
            .expect("u32 tensor");
        let downloads = Rc::new(Cell::new(0));
        let generation = Rc::new(Cell::new(1));
        let hook: radix_mir_values::kernel_dispatch::ResidencyHook =
            Rc::new(RefCell::new(DeviceState {
                data: tensor.data.clone(),
                downloads: Rc::clone(&downloads),
                generation: Rc::clone(&generation),
            }));
        let handle = with_bridge(arena, |state| {
            tensor_handle(state, &Rc::new(RefCell::new(tensor.clone())))
        });
        for expected_gen in [1_u32, 2_u32] {
            generation.set(expected_gen);
            tensor.mark_device_resident(DeviceToken(expected_gen.into()), Rc::clone(&hook), false);
            let before_boxed = tensor.data.boxed_elements();
            let encoded_list = unsafe { tensor_to_bytes(arena, handle, 4, 0) };
            assert_eq!(
                tensor.data.boxed_elements(),
                before_boxed,
                "generation {expected_gen}: device serialization must not box elements"
            );
            let encoded = unsafe { list_cells(arena, encoded_list) };
            let expected: Vec<(i32, i64)> = [0x1000 + expected_gen, 0x2000 + expected_gen]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .map(|b| (abi::TAG_BITS as i32, i64::from(b)))
                .collect();
            assert_eq!(encoded, expected, "generation {expected_gen}");
            assert_eq!(downloads.get(), expected_gen as usize);
        }
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_from_bytes_traps_on_non_byte_and_bad_shape_elements() {
    use radix_runtime_contract::trap::{TrapKind, exit_status, trap_line};
    const PROBE: &str = "FABER_TEST_TENSOR_FROM_BYTES_TRAP";
    const TEST_PATH: &str = "package::clif_device::cells::b16_dense_tests::tensor_from_bytes_traps_on_non_byte_and_bad_shape_elements";
    if let Ok(case) = std::env::var(PROBE) {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            let arena = unsafe { &*pointer.cast::<Arena>() };
            unsafe { test_install_bridge() };
            let tag_b8 = abi::TAG_BITS as i32;
            let tag_int = abi::TAG_INT as i32;
            let case = std::env::var("FABER_TEST_TENSOR_FROM_BYTES_TRAP").unwrap_or_default();
            let (bytes, shape) = match case.as_str() {
                "neg-byte" => {
                    let b = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, b, tag_b8, -1) };
                    (b, unsafe { test_shape_list(arena, &[1]) })
                }
                "over-byte" => {
                    let b = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, b, tag_b8, 256) };
                    (b, unsafe { test_shape_list(arena, &[1]) })
                }
                "neg-shape" => (unsafe { test_byte_list(arena, &[]) }, unsafe {
                    test_shape_list(arena, &[-2])
                }),
                "bad-shape-tag" => {
                    let s = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    unsafe {
                        faber_rt_clif::__faber_clif_v1_list_push(arena, s, abi::TAG_BOOL as i32, 1)
                    };
                    (unsafe { test_byte_list(arena, &[]) }, s)
                }
                "int-tag-over-byte" => {
                    let b = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, b, tag_int, 256) };
                    (b, unsafe { test_shape_list(arena, &[1]) })
                }
                "invalid-byte-before-length" => {
                    let b = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena, b, tag_b8, 300) };
                    (b, unsafe { test_shape_list(arena, &[4]) })
                }
                "stride-overflow" => (unsafe { test_byte_list(arena, &[]) }, unsafe {
                    test_shape_list(arena, &[0, 1 << 32, 1 << 32])
                }),
                other => panic!("unknown probe case {other}"),
            };
            unsafe { tensor_from_bytes(arena, bytes, shape, device::DENSE_KIND_U8, 0) };
            eprintln!("expected trap for case {case}");
            std::process::exit(101);
        }
        let _ = case;
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("expected trap, entry returned {status}");
    }
    for (case, expected_msg) in [
        ("neg-byte", "list<b8> element is not a byte"),
        ("over-byte", "list<b8> element is not a byte"),
        ("int-tag-over-byte", "list<b8> element is not a byte"),
        (
            "invalid-byte-before-length",
            "list<b8> element is not a byte",
        ),
        ("neg-shape", "size lift must be non-negative: -2"),
        ("bad-shape-tag", "tensor shape element is not integer"),
        (
            "stride-overflow",
            "tensor shape has unrepresentable strides",
        ),
    ] {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", TEST_PATH, "--nocapture"])
            .env(PROBE, case)
            .output()
            .expect("spawn tensor_from_bytes trap probe");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(exit_status(TrapKind::ProgramLogic)),
            "case={case} stderr={stderr}"
        );
        let last_line = stderr.lines().last().unwrap_or_default();
        assert_eq!(
            last_line,
            trap_line(expected_msg),
            "case={case} stderr={stderr}"
        );
    }
}

#[test]
fn tensor_to_bytes_propagates_residency_download_failures() {
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{DeviceToken, ElementRange, KernelDispatcher};

    struct FailDownload;
    impl KernelDispatcher for FailDownload {
        fn dispatch(
            &mut self,
            _: radix_mir::MirFunctionId,
            _: &mut [Value],
            _: Span,
        ) -> Result<Option<Value>, radix_mir_values::RunnerError> {
            Ok(None)
        }

        fn make_host_current(
            &mut self,
            _: DeviceToken,
            _: ElementRange,
        ) -> Result<(), radix_mir_values::RunnerError> {
            Err(radix_mir_values::RunnerError::internal(
                Span::default(),
                "dense byte download failed",
            ))
        }
    }

    const PROBE: &str = "FABER_TEST_TENSOR_TO_BYTES_DOWNLOAD_FAILURE";
    const TEST_PATH: &str = "package::clif_device::cells::b16_dense_tests::tensor_to_bytes_propagates_residency_download_failures";
    if std::env::var_os(PROBE).is_some() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("tensor-to-bytes-download-failure"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let tensor =
                TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.0, 2.0]), vec![2])
                    .expect("f32 tensor");
            tensor.mark_device_resident(DeviceToken(9), Rc::new(RefCell::new(FailDownload)), false);
            let handle = with_bridge(arena, |state| {
                tensor_handle(state, &Rc::new(RefCell::new(tensor)))
            });
            let _ = unsafe { tensor_to_bytes(arena, handle, 4, 4) };
            eprintln!("failed download returned instead of failing the run");
            std::process::exit(101);
        }
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("failed download must exit nonzero, entry returned {status}");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", TEST_PATH, "--nocapture"])
        .env(PROBE, "1")
        .output()
        .expect("spawn tensor_to_bytes download failure probe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "expected failure exit: {stderr}");
    assert!(
        stderr.contains("dense byte download failed"),
        "missing download failure error in stderr: {stderr}"
    );
}

#[test]
fn half_precision_tensor_create_defers_zeros_and_from_bytes_decodes_directly() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("half-precision-dense-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: lists and arena are live for the duration of this entry.
        unsafe {
            faber_rt_clif::__faber_clif_v1_list_push(arena, shape, abi::TAG_INT as i32, 4);
            for (kind_code, dense_kind, half_bits) in [
                (device::TENSOR_KIND_F16, DenseKind::F16, 0x3800_u16),
                (device::TENSOR_KIND_BF16, DenseKind::BF16, 0x3f00_u16),
            ] {
                let zero_bits = i64::from_ne_bytes(0.0_f64.to_bits().to_ne_bytes());
                let zero_handle =
                    tensor_create(arena, abi::TAG_FLOAT as i32, zero_bits, shape, kind_code);
                with_bridge(arena, |state| {
                    let tensor = lookup_tensor(arena, state, zero_handle);
                    let borrow = tensor.borrow();
                    assert_eq!(borrow.data.kind(), Some(dense_kind));
                    assert!(borrow.data.is_deferred_zeros());
                    assert_eq!(borrow.data.backing_bytes(), 0);
                });

                let half_bits_f64 = i64::from_ne_bytes(0.5_f64.to_bits().to_ne_bytes());
                let filled_handle = tensor_create(
                    arena,
                    abi::TAG_FLOAT as i32,
                    half_bits_f64,
                    shape,
                    kind_code,
                );
                with_bridge(arena, |state| {
                    let tensor = lookup_tensor(arena, state, filled_handle);
                    let borrow = tensor.borrow();
                    assert_eq!(borrow.data.kind(), Some(dense_kind));
                    assert!(!borrow.data.is_deferred_zeros());
                    assert_eq!(borrow.data.backing_bytes(), 8);
                    assert_eq!(borrow.data.get(3), Some(Value::Float(0.5)));
                });

                let patterns = [0x0000_u16, half_bits, 0xc000_u16, half_bits];
                let le_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                let be_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for pattern in patterns {
                    for b in pattern.to_le_bytes() {
                        faber_rt_clif::__faber_clif_v1_list_push(
                            arena,
                            le_list,
                            abi::TAG_INT as i32,
                            i64::from(b),
                        );
                    }
                    for b in pattern.to_be_bytes() {
                        faber_rt_clif::__faber_clif_v1_list_push(
                            arena,
                            be_list,
                            abi::TAG_INT as i32,
                            i64::from(b),
                        );
                    }
                }
                let le_handle = tensor_from_bytes(arena, le_list, shape, kind_code, 0);
                let be_handle = tensor_from_bytes(arena, be_list, shape, kind_code, 1);
                assert_ne!(le_handle, 0);
                assert_ne!(be_handle, 0);
                with_bridge(arena, |state| {
                    let le = lookup_tensor(arena, state, le_handle);
                    let be = lookup_tensor(arena, state, be_handle);
                    assert_eq!(le.borrow().data.kind(), Some(dense_kind));
                    assert_eq!(le.borrow().data.backing_bytes(), 8);
                    assert_eq!(le.borrow().data, be.borrow().data);
                    assert_eq!(le.borrow().data.get(1), Some(Value::Float(0.5)));
                    assert_eq!(le.borrow().data.get(2), Some(Value::Float(-2.0)));
                });
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
