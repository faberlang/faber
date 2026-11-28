//! The bridge's packed element kinds: construction builds the runner's packed word backing,
//! cell reads and writes cross the same symbols generated code calls, and the widened
//! carriers agree with the interpreter's own packed codec.

use super::*;

/// One packed-kind cell exercise over the bridge symbols: construction, boundary widths,
/// signed sign-extension, zero extents, and the K-bit write refusal.
#[test]
fn packed_tensor_cells_build_packed_storage_and_agree_with_the_packed_codec() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("packed-tensor-cell-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: fresh arena-owned lists and tensors belong to this run's registry.
        unsafe {
            // Sparse codes stay untouched: a packed code never collides with one, and the
            // decode refuses the encoding gap (width 0) and every sparse code.
            for sparse in 0..=device::TENSOR_KIND_F16 {
                assert_eq!(device::packed_kind_of(sparse), None);
            }
            assert_eq!(device::packed_kind_of(device::PACKED_KIND_BASE), None);
            assert_eq!(device::packed_kind_of(device::PACKED_KIND_BASE + 1), None);
            assert_eq!(device::packed_kind_code(1, true), None);
            assert_eq!(device::packed_kind_code(0, false), None);
            assert_eq!(device::packed_kind_code(64, false), None);
            for (bits, signed) in [
                (1_u8, false),
                (2, true),
                (12, true),
                (63, false),
                (63, true),
            ] {
                let code = device::packed_kind_code(bits, signed).expect("admitted width");
                assert!(code > device::TENSOR_KIND_F16, "above every sparse code");
                assert_eq!(device::packed_kind_of(code), Some((bits, signed)));
            }

            let shape = |dims: &[i64]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for dim in dims {
                    push_cell(arena, list, abi::TAG_INT as i32, *dim);
                }
                list
            };
            let index = |coords: &[i64]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for coordinate in coords {
                    push_cell(arena, list, abi::TAG_INT as i32, *coordinate);
                }
                list
            };
            let create = |dims: &[i64], kind: i64| {
                tensor_create(arena, abi::TAG_INT as i32, 0, shape(dims), kind)
            };
            let u4 = device::packed_kind_code(4, false).expect("u4");
            let i12 = device::packed_kind_code(12, true).expect("i12");

            // Boundary widths at the signed and unsigned extremes: the carriers the bridge
            // reads back equal the interpreter codec's widened values for the same cells.
            let u63 = device::packed_kind_code(63, false).expect("u63");
            let i63 = device::packed_kind_code(63, true).expect("i63");
            let wide = create(&[2], u63);
            let i_wide = create(&[2], i63);
            let top = 9_223_372_036_854_775_807_i64;
            let i63_min = -4_611_686_018_427_387_904_i64;
            tensor_set(arena, wide, index(&[0]), abi::TAG_INT as i32, top);
            tensor_set(arena, i_wide, index(&[0]), abi::TAG_INT as i32, i63_min);
            let codec = |bits: u8, signed: bool, dims: &[i64], writes: &[(usize, i64)]| {
                let u64_dims: Vec<u64> = dims.iter().map(|dim| *dim as u64).collect();
                let storage = DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed");
                let mut tensor =
                    TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("typed");
                for (at, value) in writes {
                    tensor.set_value_at(*at, Value::Int(*value)).expect("store");
                }
                (0..dims.iter().product::<i64>() as usize)
                    .map(|at| tensor.value_at(at))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                [
                    tensor_get(arena, wide, index(&[0])),
                    tensor_get(arena, wide, index(&[1]))
                ],
                [top, 0],
                "u63 boundary cell and unwritten zero, as the codec widens them"
            );
            assert_eq!(
                codec(63, false, &[2], &[(0, top)]),
                [Some(Value::Int(top)), Some(Value::Int(0))],
            );
            assert_eq!(
                [
                    tensor_get(arena, i_wide, index(&[0])),
                    tensor_get(arena, i_wide, index(&[1]))
                ],
                [i63_min, 0],
                "i63 boundary cell and unwritten zero, as the codec sign-extends them"
            );
            assert_eq!(
                codec(63, true, &[2], &[(0, i63_min)]),
                [Some(Value::Int(i63_min)), Some(Value::Int(0))],
            );

            // Signed sign-extension, rank-two coordinate reads and the linear ordinal read.
            let signed = create(&[2, 2], i12);
            tensor_set(arena, signed, index(&[0, 1]), abi::TAG_INT as i32, -2048);
            tensor_set(arena, signed, index(&[1, 1]), abi::TAG_INT as i32, 2047);
            assert_eq!(tensor_get(arena, signed, index(&[0, 1])), -2048);
            assert_eq!(tensor_get(arena, signed, index(&[1, 1])), 2047);
            assert_eq!(
                tensor_get(arena, signed, index(&[0, 0])),
                0,
                "a packed zero construct reads zero before any write"
            );
            assert_eq!(tensor_index(arena, signed, 1), -2048, "row-major ordinal");

            // A rank-one projection without a coordinate list on a rank-one tensor.
            let narrow = create(&[3], u4);
            tensor_set(arena, narrow, index(&[1]), abi::TAG_INT as i32, 15);
            assert_eq!(tensor_get_rank1(arena, narrow, 1), 15);
            assert_eq!(tensor_get_rank1(arena, narrow, 0), 0);

            // A zero extent builds a real handle with zero cells.
            let empty = create(&[0, 8], u4);
            assert_ne!(empty, 0, "a zero-extent packed tensor is a real handle");
            assert_eq!(tensor_length(arena, empty), 0);

            // The K-bit write refusal: the bridge storage refuses an out-of-range carrier
            // and keeps the cell unchanged, exactly as the interpreter's checked store does
            // (the run-level trap is the interpreter's TensorStoreOutOfBounds identity).
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, narrow);
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(16)), None);
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(-1)), None);
                assert_eq!(tensor.borrow().value_at(2), Some(Value::Int(0)));
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(15)), Some(()));
                assert_eq!(tensor.borrow().value_at(2), Some(Value::Int(15)));
            });
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
