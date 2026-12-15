//! The dense-float matmul fast path agrees with the boxed path bit for bit: for both float
//! kinds, matrix, vector, batched and broadcast-batch shapes, and the 1e16 cancellation
//! case. Each comparison runs the same logical operands twice — dense operands take the
//! `float_prefix` fast path, and a transposed (non-row-major) view of the left operand
//! declines it, so the boxed path computes the identical matmul. Integer matmuls still
//! take the boxed path and keep their exact results.

use super::*;

#[test]
fn dense_float_matmul_matches_the_boxed_path_bit_for_bit() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("dense-float-matmul-test"),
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
            // The same logical left operand as a transposed view: `transposed_view`
            // swaps the last two axes, so the base holds the operand with those axes
            // swapped, and the view's layout is not row-major — `float_prefix` declines
            // and the boxed path runs.
            let boxed_left = |values: &[f64], dimensions: &[i64], kind: i64| {
                let rank = dimensions.len();
                let mut base_dims = dimensions.to_vec();
                base_dims.swap(rank - 2, rank - 1);
                let strides: Vec<usize> = {
                    let mut strides = vec![1_usize; rank];
                    for axis in (0..rank - 1).rev() {
                        strides[axis] = strides[axis + 1] * dimensions[axis + 1] as usize;
                    }
                    strides
                };
                let mut base = vec![0.0_f64; values.len()];
                let mut index = vec![0_usize; rank];
                for cell in &mut base {
                    let mut source_index = index.clone();
                    source_index.swap(rank - 2, rank - 1);
                    let source: usize = source_index
                        .iter()
                        .zip(strides.iter())
                        .map(|(index, stride)| index * stride)
                        .sum();
                    *cell = values[source];
                    for axis in (0..rank).rev() {
                        index[axis] += 1;
                        if index[axis] < base_dims[axis] as usize {
                            break;
                        }
                        index[axis] = 0;
                    }
                }
                let handle = tensor_with_shape(&base, &base_dims, kind);
                tensor_transpose(arena, handle)
            };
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
            let tensor_tag = abi::TAG_TENSOR as i32;
            // (left, left dims, right, right dims, kind, expected cells or None to skip
            // the literal check, expected result kind)
            let cases: Vec<(
                &[f64],
                &[i64],
                &[f64],
                &[i64],
                i64,
                Option<&[f64]>,
                DenseKind,
            )> = vec![
                // Binary64 matrix, vector, plain batch, and broadcast batch.
                (
                    &[1.5, 2.0, 3.5, 4.0, 0.5, 1.0],
                    &[2, 3],
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    &[3, 2],
                    device::DENSE_KIND_F64,
                    Some(&[25.0, 32.0, 10.5, 16.0]),
                    DenseKind::F64,
                ),
                (
                    &[1.5, 2.0, 3.5, 4.0, 0.5, 1.0],
                    &[2, 3],
                    &[2.0, 0.5, 4.0],
                    &[3],
                    device::DENSE_KIND_F64,
                    Some(&[18.0, 12.25]),
                    DenseKind::F64,
                ),
                (
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    &[2, 2, 2],
                    &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
                    &[2, 2, 2],
                    device::DENSE_KIND_F64,
                    Some(&[1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]),
                    DenseKind::F64,
                ),
                (
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    &[2, 2, 2],
                    &[2.0, 0.0, 0.0, 2.0],
                    &[2, 2],
                    device::DENSE_KIND_F64,
                    Some(&[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]),
                    DenseKind::F64,
                ),
                // K ascending: 1e16 absorbs the 1, and 1e16 - 1e16 restores +0.0.
                (
                    &[1e16, 1.0, -1e16],
                    &[1, 3],
                    &[1.0, 1.0, 1.0],
                    &[3, 1],
                    device::DENSE_KIND_F64,
                    Some(&[0.0]),
                    DenseKind::F64,
                ),
                // Binary32 matrix: every product is dyadic, so the cells are exact.
                (
                    &[1.5, 2.5, 3.5, 4.5],
                    &[2, 2],
                    &[2.0, 0.5, 1.0, 3.0],
                    &[2, 2],
                    device::DENSE_KIND_F32,
                    Some(&[5.5, 8.25, 11.5, 15.25]),
                    DenseKind::F32,
                ),
                // Binary32 results narrow once from the binary64 accumulation; the
                // binary64 sum 0.1*3 + 0.2*3 is not binary32-representable.
                (
                    &[0.1, 0.2],
                    &[1, 2],
                    &[3.0, 3.0],
                    &[2],
                    device::DENSE_KIND_F32,
                    None,
                    DenseKind::F32,
                ),
            ];
            let mut failures = 0;
            for (left, left_dims, right, right_dims, kind, expected, result_kind) in cases {
                let dense_left = tensor_with_shape(left, left_dims, kind);
                let dense_right = tensor_with_shape(right, right_dims, kind);
                let dense = tensor_matmul(arena, dense_left, dense_right, kind);
                // Read before the next call's collection can free the result.
                let dense_values = flattened(dense);
                let dense_kind = kind_of(dense);
                let view_left = boxed_left(left, left_dims, kind);
                let view_right = tensor_with_shape(right, right_dims, kind);
                let boxed = tensor_matmul(arena, view_left, view_right, kind);
                let boxed_values = flattened(boxed);
                let boxed_kind = kind_of(boxed);
                if dense_values != boxed_values {
                    failures += 1;
                }
                if dense_kind != Some(result_kind) || boxed_kind != Some(result_kind) {
                    failures += 1;
                }
                if let Some(expected) = expected {
                    if dense_values != expected.to_vec() {
                        failures += 1;
                    }
                }
            }
            // A product larger than one tile crosses both row and column blocks;
            // the tiled binary64 kernel must still store the boxed path's cells.
            let tile_left = vec![1.0_f64; 65 * 67];
            let tile_right = vec![1.0_f64; 67 * 66];
            let tile_dense = flattened(tensor_matmul(
                arena,
                tensor_with_shape(&tile_left, &[65, 67], device::DENSE_KIND_F64),
                tensor_with_shape(&tile_right, &[67, 66], device::DENSE_KIND_F64),
                device::DENSE_KIND_F64,
            ));
            let tile_boxed = flattened(tensor_matmul(
                arena,
                boxed_left(&tile_left, &[65, 67], device::DENSE_KIND_F64),
                tensor_with_shape(&tile_right, &[67, 66], device::DENSE_KIND_F64),
                device::DENSE_KIND_F64,
            ));
            if tile_dense != tile_boxed
                || tile_dense.len() != 65 * 66
                || tile_dense.iter().any(|cell| *cell != 67.0)
            {
                failures += 1;
            }
            // The f32 narrowing case stores the boxed path's rounded bits.
            let narrowed = flattened(tensor_matmul(
                arena,
                tensor_with_shape(&[0.1, 0.2], &[1, 2], device::DENSE_KIND_F32),
                tensor_with_shape(&[3.0, 3.0], &[2], device::DENSE_KIND_F32),
                device::DENSE_KIND_F32,
            ));
            if narrowed != [f64::from(narrow_f64(0.1 * 3.0 + 0.2 * 3.0))] {
                failures += 1;
            }
            // Integer matmuls keep the boxed path: the fast path declines the integer
            // result kind, and the exact identity result is unchanged.
            let int_tensor = |values: &[i64], dimensions: &[i64]| {
                let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
                let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for value in values {
                    push_cell(arena, flat, abi::TAG_INT as i32, *value);
                }
                for dimension in dimensions {
                    push_cell(arena, shape, abi::TAG_INT as i32, *dimension);
                }
                tensor_from_flat(arena, flat, shape, device::DENSE_KIND_I64, 0, 0, 0)
            };
            let int_left = int_tensor(&[2, 3, 4, 5], &[2, 2]);
            let int_right = int_tensor(&[1, 0, 0, 1], &[2, 2]);
            let product = tensor_matmul(arena, int_left, int_right, device::DENSE_KIND_I64);
            let product_kind = kind_of(product);
            let int_flat = tensor_flatten(arena, product, abi::TAG_INT as i32);
            if list_cells(arena, int_flat)
                != vec![
                    (abi::TAG_INT as i32, 2),
                    (abi::TAG_INT as i32, 3),
                    (abi::TAG_INT as i32, 4),
                    (abi::TAG_INT as i32, 5),
                ]
                || product_kind != Some(DenseKind::I64)
            {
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
