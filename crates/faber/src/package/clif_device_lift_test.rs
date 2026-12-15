//! Companion unit and bridge tests for [`super`] (`clif_device_lift`), locking matmul planning,
//! batch slicing, checked accumulation, arithmetic dispatch, and trap behavior across float,
//! unsigned-64, and signed-integer paths.

use super::*;

#[test]
fn plan_matmul_accepts_matrix_vector_batched_and_broadcast_shapes() {
    let mat = plan_matmul(&[2, 3], &[3, 4]).expect("2D x 2D");
    assert_eq!(
        mat,
        MatmulPlan {
            vector_rhs: false,
            rows: 2,
            inner: 3,
            columns: 4,
            matrices: 1,
            trailing_repeat: 1,
            leading_repeat: 1,
            result_batch: [1, 1],
            result_batch_len: 0,
        }
    );
    assert_eq!(mat.left_stride(), 6);
    assert_eq!(mat.right_stride(), 12);
    assert_eq!(mat.matrix_cells(), 8);
    assert_eq!(mat.output_shape(&[2, 3]), vec![2, 4]);

    let vec_rhs = plan_matmul(&[2, 3], &[3]).expect("2D x 1D");
    assert_eq!(
        vec_rhs,
        MatmulPlan {
            vector_rhs: true,
            rows: 2,
            inner: 3,
            columns: 1,
            matrices: 1,
            trailing_repeat: 1,
            leading_repeat: 1,
            result_batch: [1, 1],
            result_batch_len: 0,
        }
    );
    assert_eq!(vec_rhs.left_stride(), 6);
    assert_eq!(vec_rhs.right_stride(), 3);
    assert_eq!(vec_rhs.matrix_cells(), 2);
    assert_eq!(vec_rhs.output_shape(&[2, 3]), vec![2]);

    let batched = plan_matmul(&[2, 3, 4, 5], &[2, 3, 5, 6]).expect("4D x 4D");
    assert_eq!(batched.matrices, 6);
    assert_eq!(batched.trailing_repeat, 1);
    assert_eq!(batched.output_shape(&[2, 3, 4, 5]), vec![2, 3, 4, 6]);

    let broadcast = plan_matmul(&[2, 3, 4, 5], &[2, 5, 6]).expect("4D x 3D broadcast");
    assert_eq!(broadcast.matrices, 6);
    assert_eq!(broadcast.trailing_repeat, 3);
    assert_eq!(broadcast.output_shape(&[2, 3, 4, 5]), vec![2, 3, 4, 6]);

    // A shorter left prefix repeats over the right's trailing batch axes.
    let symmetric = plan_matmul(&[4, 4], &[256, 4, 512]).expect("2D x 3D symmetric");
    assert_eq!(symmetric.matrices, 256);
    assert_eq!(symmetric.trailing_repeat, 1);
    assert_eq!(symmetric.leading_repeat, 256);
    assert_eq!(symmetric.output_shape(&[4, 4]), vec![256, 4, 512]);
    assert!(
        plan_matmul(&[2, 3, 4], &[4, 3, 4, 5]).is_err(),
        "prefix mismatch"
    );
    assert!(plan_matmul(&[2, 3], &[2, 2, 3, 4, 5]).is_err(), "rank five");

    let zero_inner = plan_matmul(&[2, 0], &[0, 3]).expect("zero inner");
    assert_eq!(zero_inner.left_stride(), 0);
    assert_eq!(zero_inner.right_stride(), 0);
    assert_eq!(zero_inner.matrix_cells(), 6);
}

#[test]
fn plan_matmul_rejects_invalid_ranks_batches_inner_dims_and_overflow() {
    assert_eq!(
        plan_matmul(&[3], &[3]),
        Err("tensor matmul requires rank-2..4 tensor receiver")
    );
    assert_eq!(
        plan_matmul(&[1, 1, 1, 2, 3], &[3, 2]),
        Err("tensor matmul requires rank-2..4 tensor receiver")
    );
    assert_eq!(
        plan_matmul(&[2, 3, 4], &[4]),
        Err("tensor matmul requires rank-2..4 tensor argument")
    );
    assert_eq!(
        plan_matmul(&[2, 3], &[2, 3, 4]),
        Err("tensor matmul requires rank-2..4 tensor argument")
    );
    assert_eq!(
        plan_matmul(&[2, 3, 4], &[5, 4, 2]),
        Err(radix_runtime_contract::tensor::ERR_MATMUL_BATCH_DIMENSION)
    );
    assert_eq!(
        plan_matmul(&[2, 3], &[4, 2]),
        Err("tensor matmul inner dimension mismatch")
    );
    assert_eq!(
        plan_matmul(&[2, 3], &[4]),
        Err("tensor matmul inner dimension mismatch")
    );
    assert_eq!(
        plan_matmul(&[i64::MAX, 2, 1, 1], &[1, 1]),
        Err("tensor element count overflows")
    );
}

#[test]
fn batch_slices_broadcasts_right_prefix_and_guards_short_backings() {
    let plan = plan_matmul(&[2, 2, 1, 2], &[2, 2, 1]).expect("4D x 3D broadcast");
    let left = [1, 2, 3, 4, 5, 6, 7, 8];
    let right = [10, 20, 30, 40];
    assert_eq!(
        plan.batch_slices(0, &left, &right),
        Ok((&[1, 2][..], &[10, 20][..]))
    );
    assert_eq!(
        plan.batch_slices(1, &left, &right),
        Ok((&[3, 4][..], &[10, 20][..]))
    );
    assert_eq!(
        plan.batch_slices(2, &left, &right),
        Ok((&[5, 6][..], &[30, 40][..]))
    );
    assert_eq!(
        plan.batch_slices(3, &left, &right),
        Ok((&[7, 8][..], &[30, 40][..]))
    );
    assert_eq!(
        plan.batch_slices(2, &left, &[10, 20]),
        Err("tensor matmul inner dimension mismatch")
    );
}

#[test]
fn matmul_arithmetic_selects_float_unsigned64_and_signed_domains() {
    let ints = [Value::Int(1)];
    let uints = [Value::UInt(1)];
    let floats = [Value::Float(1.0)];

    assert_eq!(
        matmul_arithmetic(DenseKind::F32, &ints, &ints),
        MatmulArithmetic::Float
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::F64, &ints, &ints),
        MatmulArithmetic::Float
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::I64, &floats, &ints),
        MatmulArithmetic::Float
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::U64, &ints, &floats),
        MatmulArithmetic::Float
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::U64, &uints, &ints),
        MatmulArithmetic::Unsigned64
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::I64, &ints, &ints),
        MatmulArithmetic::Signed
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::U8, &ints, &ints),
        MatmulArithmetic::Signed
    );
    assert_eq!(
        matmul_arithmetic(DenseKind::I32, &[], &[]),
        MatmulArithmetic::Signed
    );
}

#[test]
fn checked_integer_conversions_and_mac_enforce_width_bounds() {
    let overflow = radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;

    assert_eq!(
        value_as_u128(&Value::UInt(u64::MAX)),
        Ok(u128::from(u64::MAX))
    );
    assert_eq!(value_as_u128(&Value::Int(0)), Ok(0));
    assert_eq!(value_as_u128(&Value::Int(42)), Ok(42));
    assert_eq!(
        value_as_u128(&Value::Int(-1)),
        Err("tensor matmul element type mismatch")
    );
    assert_eq!(
        value_as_u128(&Value::Float(1.0)),
        Err("tensor matmul element type mismatch")
    );

    assert_eq!(
        checked_u64_mac(u128::from(u64::MAX) - 6, 2, 3),
        Ok(u128::from(u64::MAX))
    );
    assert_eq!(checked_u64_mac(u128::from(u64::MAX), 1, 1), Err(overflow));
    assert_eq!(checked_u64_mac(0, u128::from(u64::MAX), 2), Err(overflow));

    assert_eq!(
        checked_i64_mac(i128::from(i64::MAX) - 6, 2, 3),
        Ok(i128::from(i64::MAX))
    );
    assert_eq!(
        checked_i64_mac(i128::from(i64::MIN) + 6, -2, 3),
        Ok(i128::from(i64::MIN))
    );
    assert_eq!(checked_i64_mac(i128::from(i64::MAX), 1, 1), Err(overflow));
    assert_eq!(checked_i64_mac(i128::from(i64::MIN), -1, 1), Err(overflow));
    assert_eq!(checked_i64_mac(0, i128::from(i64::MIN), -1), Err(overflow));
}

#[test]
fn matmul_batch_into_preserves_ascending_k_accumulation_order() {
    let vec_plan = plan_matmul(&[1, 3], &[3]).expect("1x3 * 3");
    let mut vec_out = [0.0_f64; 1];
    matmul_batch_into(
        &vec_plan,
        &[1e16, 1.0, -1e16],
        &[1.0, 1.0, 1.0],
        &mut vec_out,
        |acc, factor, rhs| Ok::<_, &'static str>(acc + factor * rhs),
    )
    .expect("vector matmul");
    assert_eq!(vec_out, [0.0]);

    let mat_plan = plan_matmul(&[2, 3], &[3, 2]).expect("2x3 * 3x2");
    let mut mat_out = [0_i128; 4];
    matmul_batch_into(
        &mat_plan,
        &[1, -2, 3, 4, 5, -6],
        &[7, 8, 9, -10, 11, 12],
        &mut mat_out,
        checked_i64_mac,
    )
    .expect("matrix matmul");
    assert_eq!(mat_out, [22, 64, 7, -90]);
}

/// Build an integer tensor inside a live bridge arena.
///
/// # Safety
///
/// `arena` is the run's live root arena with an installed host-tensor bridge.
unsafe fn make_int_tensor(arena: &Arena, values: &[i64], dimensions: &[i64], kind: i64) -> i64 {
    // SAFETY: lists are populated and immediately consumed by `tensor_from_flat`.
    unsafe {
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        for value in values {
            push_cell(arena, flat, abi::TAG_INT as i32, *value);
        }
        for dimension in dimensions {
            push_cell(arena, shape, abi::TAG_INT as i32, *dimension);
        }
        tensor_from_flat(arena, flat, shape, kind, 0, 0, 0)
    }
}

/// Build a `u64` tensor inside a live bridge arena by registering typed `DenseStorage::U64`.
fn make_u64_tensor(arena: &Arena, values: Vec<u64>, shape: Vec<i64>) -> i64 {
    with_bridge(arena, |state| {
        let tensor = TensorValue::try_contiguous_typed(DenseStorage::U64(values), shape)
            .expect("contiguous u64 tensor");
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

fn read_tensor_values_and_shape(
    arena: &Arena,
    handle: i64,
) -> (Vec<i64>, Vec<Value>, Option<DenseKind>) {
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let shape = borrow.shape.clone();
        let values = borrow.logical_values().expect("logical values");
        let kind = borrow.data.kind();
        (shape, values, kind)
    })
}

#[test]
fn tensor_matmul_handles_u64_signed_and_mixed_boxed_paths() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: `run_program` supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("clif-device-lift-matmul-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: every tensor handle belongs to this run's installed bridge registry.
        let status = unsafe {
            let mut failures = 0;

            // 1. U64 matrix * matrix with result > i64::MAX (impossible in signed i64).
            let half_max = (u64::MAX / 2) - 1;
            let u_left = make_u64_tensor(arena, vec![half_max, 1, 2, 3], vec![2, 2]);
            let u_right = make_u64_tensor(arena, vec![2, 0, 1, 4], vec![2, 2]);
            let u_mat = tensor_matmul(arena, u_left, u_right, device::DENSE_KIND_U64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, u_mat);
            if shape != vec![2, 2]
                || kind != Some(DenseKind::U64)
                || values
                    != vec![
                        Value::UInt(half_max * 2 + 1),
                        Value::UInt(4),
                        Value::UInt(7),
                        Value::UInt(12),
                    ]
            {
                failures += 1;
            }

            // 2. U64 matrix * vector.
            let uv_left = make_u64_tensor(arena, vec![3, 4, 5, 6], vec![2, 2]);
            let uv_right = make_u64_tensor(arena, vec![10, 20], vec![2]);
            let u_vec = tensor_matmul(arena, uv_left, uv_right, device::DENSE_KIND_U64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, u_vec);
            if shape != vec![2]
                || kind != Some(DenseKind::U64)
                || values != vec![Value::UInt(110), Value::UInt(170)]
            {
                failures += 1;
            }

            // 3. U64 3D * 2D broadcast batch.
            let ub_left = make_u64_tensor(arena, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![2, 2, 2]);
            let ub_right = make_u64_tensor(arena, vec![2, 0, 0, 3], vec![2, 2]);
            let u_batched = tensor_matmul(arena, ub_left, ub_right, device::DENSE_KIND_U64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, u_batched);
            if shape != vec![2, 2, 2]
                || kind != Some(DenseKind::U64)
                || values
                    != vec![
                        Value::UInt(2),
                        Value::UInt(6),
                        Value::UInt(6),
                        Value::UInt(12),
                        Value::UInt(10),
                        Value::UInt(18),
                        Value::UInt(14),
                        Value::UInt(24),
                    ]
            {
                failures += 1;
            }

            // 4. Signed i64 matrix * vector with negative values.
            let i_left = make_int_tensor(
                arena,
                &[1, -2, 3, 4, -5, 6],
                &[2, 3],
                device::DENSE_KIND_I64,
            );
            let i_right = make_int_tensor(arena, &[2, -1, 3], &[3], device::DENSE_KIND_I64);
            let i_vec = tensor_matmul(arena, i_left, i_right, device::DENSE_KIND_I64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, i_vec);
            if shape != vec![2]
                || kind != Some(DenseKind::I64)
                || values != vec![Value::Int(13), Value::Int(31)]
            {
                failures += 1;
            }

            // 5. U8 result uses signed accumulation + finished-cell u8 store check.
            let u8_left = make_int_tensor(arena, &[10, 20, 5, 15], &[2, 2], device::DENSE_KIND_U8);
            let u8_right = make_int_tensor(arena, &[2, 3, 4, 5], &[2, 2], device::DENSE_KIND_U8);
            let u8_mat = tensor_matmul(arena, u8_left, u8_right, device::DENSE_KIND_U8);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, u8_mat);
            if shape != vec![2, 2]
                || kind != Some(DenseKind::U8)
                || values
                    != vec![
                        Value::Int(100),
                        Value::Int(130),
                        Value::Int(70),
                        Value::Int(90),
                    ]
            {
                failures += 1;
            }

            // 6. Boxed float path when integer operands request an f64 result.
            let m_left = make_int_tensor(arena, &[1, 2, 3, 4], &[2, 2], device::DENSE_KIND_I64);
            let m_right = make_int_tensor(arena, &[2, 0, 0, 2], &[2, 2], device::DENSE_KIND_I64);
            let m_float = tensor_matmul(arena, m_left, m_right, device::DENSE_KIND_F64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, m_float);
            if shape != vec![2, 2]
                || kind != Some(DenseKind::F64)
                || values
                    != vec![
                        Value::Float(2.0),
                        Value::Float(4.0),
                        Value::Float(6.0),
                        Value::Float(8.0),
                    ]
            {
                failures += 1;
            }

            // 7. Zero inner dimension produces zero-filled output of shape [2, 2].
            let z_left = make_int_tensor(arena, &[], &[2, 0], device::DENSE_KIND_I64);
            let z_right = make_int_tensor(arena, &[], &[0, 2], device::DENSE_KIND_I64);
            let z_mat = tensor_matmul(arena, z_left, z_right, device::DENSE_KIND_I64);
            let (shape, values, kind) = read_tensor_values_and_shape(arena, z_mat);
            if shape != vec![2, 2]
                || kind != Some(DenseKind::I64)
                || values != vec![Value::Int(0); 4]
            {
                failures += 1;
            }

            failures
        };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }
    // SAFETY: `entry` obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_matmul_trap_probes_match_existing_diagnostics() {
    const PROBE_ENV: &str = "FABER_MATMUL_TRAP_PROBE_CASE";
    if let Ok(case) = std::env::var(PROBE_ENV) {
        unsafe extern "C" fn run_probe(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: `run_program` supplies its live arena to this entry.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("clif-device-lift-matmul-trap-probe"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let case = std::env::var("FABER_MATMUL_TRAP_PROBE_CASE").unwrap_or_default();
            // SAFETY: handles belong to the installed bridge registry.
            unsafe {
                match case.as_str() {
                    "u64_overflow" => {
                        let l = make_u64_tensor(arena, vec![u64::MAX], vec![1, 1]);
                        let r = make_u64_tensor(arena, vec![2], vec![1, 1]);
                        let _ = tensor_matmul(arena, l, r, device::DENSE_KIND_U64);
                    }
                    "i64_overflow" => {
                        let l =
                            make_int_tensor(arena, &[i64::MAX], &[1, 1], device::DENSE_KIND_I64);
                        let r = make_int_tensor(arena, &[2], &[1, 1], device::DENSE_KIND_I64);
                        let _ = tensor_matmul(arena, l, r, device::DENSE_KIND_I64);
                    }
                    "u8_store_narrow" => {
                        let l = make_int_tensor(arena, &[20], &[1, 1], device::DENSE_KIND_U8);
                        let r = make_int_tensor(arena, &[20], &[1, 1], device::DENSE_KIND_U8);
                        let _ = tensor_matmul(arena, l, r, device::DENSE_KIND_U8);
                    }
                    "u64_negative_element" => {
                        let l = make_int_tensor(arena, &[-1], &[1, 1], device::DENSE_KIND_I64);
                        let r = make_int_tensor(arena, &[1], &[1, 1], device::DENSE_KIND_I64);
                        let _ = tensor_matmul(arena, l, r, device::DENSE_KIND_U64);
                    }
                    "batch_mismatch" => {
                        let l = make_int_tensor(
                            arena,
                            &[1, 2, 3, 4],
                            &[2, 1, 2],
                            device::DENSE_KIND_I64,
                        );
                        let r = make_int_tensor(
                            arena,
                            &[1, 2, 3, 4, 5, 6],
                            &[3, 2, 1],
                            device::DENSE_KIND_I64,
                        );
                        let _ = tensor_matmul(arena, l, r, device::DENSE_KIND_I64);
                    }
                    _ => panic!("unknown probe case: {case}"),
                }
            }
            0
        }
        // SAFETY: `run_probe` obeys the runtime C ABI; traps exit before returning.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), run_probe) };
        panic!("probe case `{case}` must trap, entry returned {status}");
    }

    let cases = [
        (
            "u64_overflow",
            radix_runtime_contract::trap::text::NUMERUS_OVERFLOW,
        ),
        (
            "i64_overflow",
            radix_runtime_contract::trap::text::NUMERUS_OVERFLOW,
        ),
        (
            "u8_store_narrow",
            "400 does not fit in `u8` (tensor element)",
        ),
        (
            "u64_negative_element",
            "tensor matmul element type mismatch",
        ),
        (
            "batch_mismatch",
            radix_runtime_contract::tensor::ERR_MATMUL_BATCH_DIMENSION,
        ),
    ];

    for (case, expected) in cases {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "package::clif_device::lift::clif_device_lift_test::tensor_matmul_trap_probes_match_existing_diagnostics",
                "--nocapture",
            ])
            .env(PROBE_ENV, case)
            .output()
            .expect("spawn matmul trap probe");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(70),
            "case={case} stderr={stderr}"
        );
        assert!(
            stderr.contains(expected),
            "case={case} expected `{expected}` in stderr:\n{stderr}"
        );
    }
}

#[test]
fn tensor_lift_bridge_keeps_wide_scalar_for_f32_arithmetic() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies the live arena for this invocation.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("clif-device-lift-wide-scalar-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let tensor = with_bridge(arena, |state| {
            let value = TensorValue::try_contiguous_typed(
                DenseStorage::F32(vec![-1.0, 1.0, 1.5, 1.0]),
                vec![4],
            )
            .expect("contiguous tensor");
            tensor_handle(state, &Rc::new(RefCell::new(value)))
        });
        let scalar = 1.0_f64 + 2.0_f64.powi(-24);
        let bits = i64::from_ne_bytes(scalar.to_bits().to_ne_bytes());
        let tensor_tag = abi::TAG_TENSOR as i32;
        let float_tag = abi::TAG_FLOAT as i32;
        let mut failures = 0;
        // SAFETY: the arena and tensor handle belong to this installed bridge.
        unsafe {
            // The host rule widens the `f32` operands into `f64`, so a scalar one ulp above 1.0
            // survives the add instead of rounding to 1.0 before the operation.
            let unit = 2.0_f64.powi(-24);
            for (op, index, expected) in [
                (0, 0, unit),
                (1, 1, -unit),
                (2, 2, 1.5 * scalar),
                (3, 3, f64::from(f32::from_bits(0x3f7f_ffff))),
            ] {
                let result = tensor_lift(
                    arena,
                    op,
                    tensor_tag,
                    tensor,
                    float_tag,
                    bits,
                    device::DENSE_KIND_F32,
                );
                let (shape, values, _) = read_tensor_values_and_shape(arena, result);
                if shape != [4] || values.get(index) != Some(&Value::Float(expected)) {
                    failures += 1;
                }
            }
            // Division also reaches the bridge's arithmetic ABI.
            for op in [3, 6] {
                let result = tensor_arithmetic(
                    arena,
                    op,
                    tensor_tag,
                    tensor,
                    float_tag,
                    bits,
                    device::DENSE_KIND_F32,
                );
                let (shape, values, _) = read_tensor_values_and_shape(arena, result);
                if shape != [4]
                    || values.get(3) != Some(&Value::Float(f64::from(f32::from_bits(0x3f7f_ffff))))
                {
                    failures += 1;
                }
            }
            // Also exercise scalar-on-left dispatch and preserve the wider value for f64. An
            // inexact f32 cell stays boxed on the f64 carrier, while binary64 keeps its dense kind.
            for (kind_code, expected, expected_kind) in [
                (device::DENSE_KIND_F32, unit, None),
                (device::DENSE_KIND_F64, scalar - 1.0, Some(DenseKind::F64)),
            ] {
                let result = tensor_lift(arena, 1, float_tag, bits, tensor_tag, tensor, kind_code);
                let (shape, values, kind) = read_tensor_values_and_shape(arena, result);
                if shape != [4]
                    || kind != expected_kind
                    || values.get(1) != Some(&Value::Float(expected))
                {
                    failures += 1;
                }
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }
    // SAFETY: entry obeys the runtime ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_map_tanh_keeps_mir_unary_carrier_and_tensor_math_rounds() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies the live arena for this invocation.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("clif-device-lift-tanh-carrier-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let tensor = with_bridge(arena, |state| {
            let value = TensorValue::try_contiguous_typed(DenseStorage::F32(vec![0.5]), vec![1])
                .expect("contiguous tensor");
            tensor_handle(state, &Rc::new(RefCell::new(value)))
        });
        let expected = 0.5_f64.tanh();
        let narrowed = f64::from(narrow_f64(expected));
        let mut failures = 0;
        // SAFETY: the tensor handle belongs to the installed bridge.
        for (op, want) in [(14, narrowed), (107, expected)] {
            let mapped = unsafe { tensor_map(arena, tensor, op, device::DENSE_KIND_F32) };
            let (shape, values, _) = read_tensor_values_and_shape(arena, mapped);
            if shape != [1] || values.first() != Some(&Value::Float(want)) {
                failures += 1;
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }
    // SAFETY: entry obeys the runtime ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn complex_tensor_lift_bridge_multiplies_divides_and_broadcasts_a_complex_scalar() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies the live arena for this invocation.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("clif-device-lift-complex-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let tensor = with_bridge(arena, |state| {
            let value = TensorValue::try_contiguous_typed(
                DenseStorage::from_values_exact(
                    vec![Value::Complex(1.0, 2.0), Value::Complex(3.0, -1.0)],
                    None,
                ),
                vec![2],
            )
            .expect("contiguous tensor");
            tensor_handle(state, &Rc::new(RefCell::new(value)))
        });
        // SAFETY: the arena is live for this entry; the pair is the runtime's own layout.
        let scalar = unsafe {
            faber_rt_clif::__faber_clif_v1_complex_new(
                arena,
                1.0,
                1.0,
                // The lowering's packed format for `f64`: sign, exponent, mantissa bits.
                (1 << 16) | (11 << 8) | 52,
            )
        };
        let tensor_tag = abi::TAG_TENSOR as i32;
        let complex_tag = i32::try_from(abi::TAG_COMPLEX).expect("complex tag fits i32");
        let scalar_bits = scalar as i64;
        let mut failures = 0;
        // SAFETY: the arena and tensor handle belong to this installed bridge.
        unsafe {
            let quotient = tensor_arithmetic(
                arena,
                3,
                tensor_tag,
                tensor,
                complex_tag,
                scalar_bits,
                device::TENSOR_KIND_CF64,
            );
            let (shape, values, _) = read_tensor_values_and_shape(arena, quotient);
            if shape != [2] || values != vec![Value::Complex(1.5, 0.5), Value::Complex(1.0, -2.0)] {
                failures += 1;
            }
            let negated =
                tensor_arithmetic(arena, 5, tensor_tag, tensor, 0, 0, device::TENSOR_KIND_CF64);
            let (shape, values, _) = read_tensor_values_and_shape(arena, negated);
            if shape != [2] || values != vec![Value::Complex(-1.0, -2.0), Value::Complex(-3.0, 1.0)]
            {
                failures += 1;
            }
            let product = tensor_lift(
                arena,
                2,
                tensor_tag,
                tensor,
                complex_tag,
                scalar_bits,
                device::TENSOR_KIND_CF64,
            );
            let (shape, values, kind) = read_tensor_values_and_shape(arena, product);
            if shape != [2]
                || kind.is_some()
                || values != vec![Value::Complex(-1.0, 3.0), Value::Complex(4.0, 2.0)]
            {
                failures += 1;
            }
            let quotient = tensor_method(
                arena,
                3,
                tensor_tag,
                tensor,
                complex_tag,
                scalar_bits,
                device::TENSOR_KIND_CF64,
            );
            let (shape, values, _) = read_tensor_values_and_shape(arena, quotient);
            if shape != [2] || values != vec![Value::Complex(1.5, 0.5), Value::Complex(1.0, -2.0)] {
                failures += 1;
            }
            let scale = tensor_method(
                arena,
                2,
                complex_tag,
                scalar_bits,
                tensor_tag,
                tensor,
                device::TENSOR_KIND_CF64,
            );
            let (shape, values, _) = read_tensor_values_and_shape(arena, scale);
            if shape != [2] || values != vec![Value::Complex(-1.0, 3.0), Value::Complex(4.0, 2.0)] {
                failures += 1;
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }
    // SAFETY: entry obeys the runtime ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn complex_tensor_matmul_bridge_matrix_and_vector() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies the live arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("clif-complex-matmul-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let make = |values: Vec<Value>, shape: Vec<i64>| {
            with_bridge(arena, |state| {
                let tensor = TensorValue::try_contiguous_typed(
                    DenseStorage::from_values_exact(values, None),
                    shape,
                )
                .expect("tensor");
                tensor_handle(state, &Rc::new(RefCell::new(tensor)))
            })
        };
        let left = make(
            vec![
                Value::Complex(1.0, 1.0),
                Value::Complex(2.0, 0.0),
                Value::Complex(0.0, 1.0),
                Value::Complex(1.0, -1.0),
            ],
            vec![2, 2],
        );
        let right = make(
            vec![
                Value::Complex(1.0, -1.0),
                Value::Complex(0.0, 1.0),
                Value::Complex(2.0, 0.0),
                Value::Complex(1.0, 1.0),
            ],
            vec![2, 2],
        );
        let vector = make(
            vec![Value::Complex(1.0, -1.0), Value::Complex(2.0, 0.0)],
            vec![2],
        );
        let mut failures = 0;
        for kind in [device::TENSOR_KIND_CF32, device::TENSOR_KIND_CF64] {
            // SAFETY: the handles and arena belong to this bridge.
            let matrix = unsafe { tensor_matmul(arena, left, right, kind) };
            let (shape, values, backing) = read_tensor_values_and_shape(arena, matrix);
            if shape != [2, 2]
                || backing.is_some()
                || values
                    != vec![
                        Value::Complex(6.0, 0.0),
                        Value::Complex(1.0, 3.0),
                        Value::Complex(3.0, -1.0),
                        Value::Complex(1.0, 0.0),
                    ]
            {
                failures += 1;
            }
            // SAFETY: the handles and arena belong to this bridge.
            let result = unsafe { tensor_matmul(arena, left, vector, kind) };
            let (shape, values, backing) = read_tensor_values_and_shape(arena, result);
            if shape != [2]
                || backing.is_some()
                || values != vec![Value::Complex(6.0, 0.0), Value::Complex(3.0, -1.0)]
            {
                failures += 1;
            }
        }
        // A narrow accumulation must round after each addition, not only at the end.
        let wide_values = make(
            vec![
                Value::Complex(16777216.0, 0.0),
                Value::Complex(1.0, 0.0),
                Value::Complex(-16777216.0, 0.0),
            ],
            vec![1, 3],
        );
        let ones = make(vec![Value::Complex(1.0, 0.0); 3], vec![3]);
        for (kind, expected) in [
            (device::TENSOR_KIND_CF32, 0.0),
            (device::TENSOR_KIND_CF64, 1.0),
        ] {
            // SAFETY: the handles and arena belong to this bridge.
            let result = unsafe { tensor_matmul(arena, wide_values, ones, kind) };
            let (shape, values, _) = read_tensor_values_and_shape(arena, result);
            if shape != [1] || values != vec![Value::Complex(expected, 0.0)] {
                failures += 1;
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }
    // SAFETY: entry obeys the runtime ABI.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
