use radix_kir::{ScalarType, Target, validate};
use radix_kir_lower::crux_entropia_int::build_row_losses;
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn integer_cross_entropy_row_losses() {
    let target = Target::cranelift();
    for ty in [ScalarType::I32, ScalarType::U32] {
        let program = build_row_losses(3, 3, ty, &target).unwrap();
        validate(&program, &target).unwrap();
        let ids = if ty == ScalarType::I32 {
            Buffer::from_i32(&[0, 2, 1])
        } else {
            Buffer::from_u32(&[0, 2, 1])
        };
        let mut memory = Memory::new()
            .with_buffer(
                "logits",
                Buffer::from_f32(&[
                    1000.,
                    1000.,
                    999.,
                    -1000.,
                    -1001.,
                    -1002.,
                    f32::MAX,
                    f32::MAX,
                    f32::MAX,
                ]),
            )
            .with_buffer("ids", ids)
            .with_buffer("output", Buffer::zeroed(ScalarType::F32, 3));
        run(&program, &mut memory).unwrap();
        let out = memory.buffer("output").unwrap().f32s();
        assert!((out[0] - (2.0_f32 + (-1.0_f32).exp()).ln()).abs() < 1e-6);
        assert!(
            (out[1] - (2.0 + (1.0_f32 + (-1.0_f32).exp() + (-2.0_f32).exp()).ln())).abs() < 1e-6
        );
        assert!((out[2] - 3.0_f32.ln()).abs() < 1e-6);
    }
}

#[test]
fn integer_cross_entropy_row_losses_refuse_bad_shapes_and_types() {
    let mut target = Target::cranelift();
    assert!(build_row_losses(0, 1, ScalarType::I32, &target).is_err());
    assert!(build_row_losses(1, 0, ScalarType::I32, &target).is_err());
    assert!(build_row_losses(1, 1, ScalarType::F32, &target).is_err());
    target.max_workgroup = 0;
    assert!(build_row_losses(1, 1, ScalarType::U32, &target).is_err());
}

#[test]
fn integer_cross_entropy_row_losses_fault_invalid_ids() {
    let target = Target::cranelift();
    for (ty, ids) in [
        (ScalarType::I32, Buffer::from_i32(&[-1])),
        (ScalarType::I32, Buffer::from_i32(&[2])),
        (ScalarType::U32, Buffer::from_u32(&[u32::MAX])),
        (ScalarType::U32, Buffer::from_u32(&[2])),
    ] {
        let program = build_row_losses(1, 2, ty, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("logits", Buffer::from_f32(&[1., 2.]))
            .with_buffer("ids", ids)
            .with_buffer("output", Buffer::from_f32(&[123.]));
        let execution = run(&program, &mut memory).unwrap();
        assert!(matches!(
            execution.fault.unwrap().kind,
            radix_kir_oracle::FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_BOUNDS,
                ..
            }
        ));
        assert_eq!(memory.buffer("output").unwrap().f32s(), [123.]);
    }
}

#[test]
fn integer_cross_entropy_row_losses_validate_devices() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for weighted in [false, true] {
            let weights =
                radix_kir_lower::crux_entropia_int::build_validated_weights(2, weighted, &target)
                    .unwrap();
            validate(&weights, &target).unwrap();
        }
        for ty in [ScalarType::I32, ScalarType::U32] {
            let program = build_row_losses(2, 3, ty, &target).unwrap();
            validate(&program, &target).unwrap();
            let stats = radix_kir_lower::crux_entropia_int::build_row_statistics(2, 3, ty, &target)
                .unwrap();
            validate(&stats, &target).unwrap();
        }
    }
}

#[test]
fn integer_cross_entropy_row_statistics_extreme_and_invalid_ids() {
    use radix_kir_lower::crux_entropia_int::build_row_statistics;
    let target = Target::cranelift();
    for ty in [ScalarType::I32, ScalarType::U32] {
        let program = build_row_statistics(1, 2, ty, &target).unwrap();
        validate(&program, &target).unwrap();
        let ids = if ty == ScalarType::I32 {
            Buffer::from_i32(&[1])
        } else {
            Buffer::from_u32(&[1])
        };
        let mut memory = Memory::new()
            .with_buffer("logits", Buffer::from_f32(&[f32::MAX, -f32::MAX]))
            .with_buffer("ids", ids)
            .with_buffer("output", Buffer::from_f32(&[0.]))
            .with_buffer("log_s", Buffer::from_f32(&[1.]));
        run(&program, &mut memory).unwrap();
        assert_eq!(memory.buffer("output").unwrap().f32s(), [f32::MAX]);
        assert_eq!(memory.buffer("log_s").unwrap().f32s(), [0.]);
        let ids = if ty == ScalarType::I32 {
            Buffer::from_i32(&[-1])
        } else {
            Buffer::from_u32(&[u32::MAX])
        };
        let mut memory = Memory::new()
            .with_buffer("logits", Buffer::from_f32(&[1., 2.]))
            .with_buffer("ids", ids)
            .with_buffer("output", Buffer::from_f32(&[123.]))
            .with_buffer("log_s", Buffer::from_f32(&[456.]));
        let execution = run(&program, &mut memory).unwrap();
        assert!(matches!(
            execution.fault.unwrap().kind,
            radix_kir_oracle::FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_BOUNDS,
                ..
            }
        ));
        assert_eq!(memory.buffer("output").unwrap().f32s(), [123.]);
        assert_eq!(memory.buffer("log_s").unwrap().f32s(), [456.]);
    }
}

#[test]
fn integer_cross_entropy_validate_weights() {
    use radix_kir_lower::crux_entropia_int::build_validated_weights;
    let target = Target::cranelift();
    for weighted in [false, true] {
        let program = build_validated_weights(3, weighted, &target).unwrap();
        validate(&program, &target).unwrap();
        let mut memory = Memory::new().with_buffer("output", Buffer::zeroed(ScalarType::F32, 3));
        if weighted {
            memory = memory.with_buffer("weights", Buffer::from_f32(&[0., f32::MAX, 0.25]));
        }
        assert!(run(&program, &mut memory).unwrap().fault.is_none());
        assert_eq!(
            memory.buffer("output").unwrap().f32s(),
            if weighted {
                vec![0., f32::MAX, 0.25]
            } else {
                vec![1., 1., 1.]
            }
        );
    }
    let program = build_validated_weights(1, true, &target).unwrap();
    for weight in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.] {
        let mut memory = Memory::new()
            .with_buffer("weights", Buffer::from_f32(&[weight]))
            .with_buffer("output", Buffer::from_f32(&[123.]));
        let execution = run(&program, &mut memory).unwrap();
        assert!(matches!(
            execution.fault.unwrap().kind,
            radix_kir_oracle::FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_ARITHMETIC,
                ..
            }
        ));
        assert_eq!(memory.buffer("output").unwrap().f32s(), [123.]);
    }
    assert!(build_validated_weights(0, true, &target).is_err());
    let mut no_workgroup = target.clone();
    no_workgroup.max_workgroup = 0;
    assert!(build_validated_weights(1, false, &no_workgroup).is_err());
}
