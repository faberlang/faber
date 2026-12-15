use radix_kir::{ScalarType, Target, validate};
use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
use radix_kir_lower::crux_entropia_int::{
    IntegerCrossEntropyParam as Param, build_bound, build_vjp_bound,
};

fn read<T>(data: &[T]) -> PackedArgRepr {
    PackedArgRepr {
        read: data.as_ptr().cast(),
        scratch: std::ptr::null_mut(),
        len: std::mem::size_of_val(data),
        element: 0,
    }
}

#[test]
fn integer_cross_entropy_ordered_bindings_execute_on_clif() {
    let target = Target::cranelift();
    for id_type in [ScalarType::I32, ScalarType::U32] {
        for vjp in [false, true] {
            for weighted in [false, true] {
                // Deliberately not canonical order: the output is the first ABI
                // parameter, followed by IDs, upstream, logits, and weights.
                let mut params = vec![Param::Output("b9".into()), Param::Ids("b3".into())];
                if vjp {
                    params.push(Param::Upstream("b6".into()));
                }
                params.push(Param::Logits("b2".into()));
                if weighted {
                    params.push(Param::Weights("b8".into()));
                }
                let program = if vjp {
                    build_vjp_bound(2, 2, id_type, &params, &target)
                } else {
                    build_bound(2, 2, id_type, &params, &target)
                }
                .unwrap();
                validate(&program, &target).unwrap();
                let code = compile_lane_stage(&program, &target, 0).unwrap();
                let logits = [1_f32, 0., 0., 1.];
                let ids = [0_u32, 0];
                let weights = [3_f32, 1.];
                let upstream = [2_f32];
                let mut output = [123_f32; 4];
                let mut args = vec![
                    PackedArgRepr {
                        read: output.as_ptr().cast(),
                        scratch: output.as_mut_ptr().cast(),
                        len: std::mem::size_of_val(&output),
                        element: 4,
                    },
                    read(&ids),
                ];
                if vjp {
                    args.push(read(&upstream));
                }
                args.push(read(&logits));
                if weighted {
                    args.push(read(&weights));
                }
                let mut status = [0; 4];
                unsafe {
                    (code.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
                }
                assert_eq!(
                    status[0], 0,
                    "{id_type:?} vjp={vjp} weighted={weighted}: {status:?}"
                );
                let p = 1. / (1. + 1_f32.exp());
                if vjp {
                    let a = if weighted { 1.5 } else { 1. };
                    let b = if weighted { 0.5 } else { 1. };
                    for (actual, expected) in
                        output
                            .into_iter()
                            .zip([-a * p, a * p, -b * (1. - p), b * (1. - p)])
                    {
                        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
                    }
                } else {
                    let expected = (1. + (-1_f32).exp()).ln() + if weighted { 0.25 } else { 0.5 };
                    assert!(
                        (output[0] - expected).abs() < 1e-6,
                        "{} != {expected}",
                        output[0]
                    );
                }
            }
        }
    }
}

#[test]
fn integer_cross_entropy_ordered_bindings_refuse_invalid_roles() {
    let target = Target::cranelift();
    let logits = Param::Logits("b0".into());
    let ids = Param::Ids("b1".into());
    let output = Param::Output("b2".into());
    for params in [
        vec![ids.clone(), output.clone()],
        vec![logits.clone(), output.clone()],
        vec![logits.clone(), ids.clone()],
        vec![logits.clone(), ids.clone(), output.clone(), output.clone()],
        vec![logits.clone(), ids.clone(), Param::Output("b0".into())],
        vec![
            Param::Logits("same-name".into()),
            ids.clone(),
            Param::Output("same_name".into()),
        ],
        vec![
            logits.clone(),
            ids.clone(),
            Param::Weights("".into()),
            output.clone(),
        ],
        vec![
            logits.clone(),
            ids.clone(),
            Param::Upstream("b3".into()),
            output.clone(),
        ],
    ] {
        assert!(
            build_bound(1, 2, ScalarType::I32, &params, &target).is_err(),
            "{params:?}"
        );
    }
    assert!(build_vjp_bound(1, 2, ScalarType::I32, &[logits, ids, output], &target).is_err());
}

#[test]
fn integer_cross_entropy_ordered_bindings_faults_and_mask() {
    use radix_kir_clif::abi::{
        FATAL_ARITHMETIC, FATAL_BOUNDS, FATAL_CROSS_ENTROPY_ZERO_WEIGHT, STATUS_FATAL, STATUS_OK,
    };
    let target = Target::cranelift();
    let params = [
        Param::Weights("b8".into()),
        Param::Output("b9".into()),
        Param::Ids("b3".into()),
        Param::Logits("b2".into()),
    ];
    for id_type in [ScalarType::I32, ScalarType::U32] {
        let program = build_bound(2, 2, id_type, &params, &target).unwrap();
        let code = compile_lane_stage(&program, &target, 0).unwrap();
        for (ids, weights, expected) in [
            ([0_u32, u32::MAX], [1_f32, 0.], (STATUS_OK, 0)),
            ([0_u32, u32::MAX], [1_f32, 1.], (STATUS_FATAL, FATAL_BOUNDS)),
            (
                [u32::MAX, u32::MAX],
                [0_f32, 0.],
                (STATUS_FATAL, FATAL_CROSS_ENTROPY_ZERO_WEIGHT),
            ),
            ([0_u32, 1], [1_f32, -1.], (STATUS_FATAL, FATAL_ARITHMETIC)),
        ] {
            let logits = [0_f32, 0., f32::NAN, f32::NAN];
            let mut output = [123_f32];
            let args = [
                read(&weights),
                PackedArgRepr {
                    read: output.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(&output),
                    element: 4,
                },
                read(&ids),
                read(&logits),
            ];
            let mut status = [0; 4];
            unsafe {
                (code.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
            }
            assert_eq!(
                (status[0], status[2]),
                expected,
                "{id_type:?} {ids:?} {weights:?}"
            );
            if expected.0 == STATUS_OK {
                assert!((output[0] - 2_f32.ln()).abs() < 1e-6, "{output:?}");
            } else {
                assert_eq!(output, [123.]);
            }
        }
    }
}

#[test]
fn integer_cross_entropy_ordered_bindings_validate_for_devices() {
    let params = [
        Param::Output("b9".into()),
        Param::Ids("b3".into()),
        Param::Upstream("b6".into()),
        Param::Logits("b2".into()),
        Param::Weights("b8".into()),
    ];
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program = build_vjp_bound(2, 2, ScalarType::U32, &params, &target).unwrap();
        validate(&program, &target).unwrap();
        let names: Vec<_> = program.stages[0]
            .kernel()
            .unwrap()
            .params
            .iter()
            .filter_map(|param| match param {
                radix_kir::Param::Buffer { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["b9", "b3", "b6", "b2", "b8"]);
    }
}

#[test]
fn integer_cross_entropy_ordered_vjp_faults_and_mask() {
    use radix_kir_clif::abi::{
        FATAL_ARITHMETIC, FATAL_BOUNDS, FATAL_CROSS_ENTROPY_ZERO_WEIGHT, STATUS_FATAL, STATUS_OK,
    };
    let target = Target::cranelift();
    let params = [
        Param::Weights("b8".into()),
        Param::Output("b9".into()),
        Param::Upstream("b6".into()),
        Param::Ids("b3".into()),
        Param::Logits("b2".into()),
    ];
    for id_type in [ScalarType::I32, ScalarType::U32] {
        let program = build_vjp_bound(2, 2, id_type, &params, &target).unwrap();
        let code = compile_lane_stage(&program, &target, 0).unwrap();
        for (ids, weights, expected) in [
            ([0_u32, u32::MAX], [1_f32, 0.], (STATUS_OK, 0)),
            ([u32::MAX, 0], [1_f32, 1.], (STATUS_FATAL, FATAL_BOUNDS)),
            (
                [u32::MAX, u32::MAX],
                [0_f32, 0.],
                (STATUS_FATAL, FATAL_CROSS_ENTROPY_ZERO_WEIGHT),
            ),
            (
                [0_u32, 1],
                [1_f32, f32::NAN],
                (STATUS_FATAL, FATAL_ARITHMETIC),
            ),
        ] {
            let logits = [0_f32, 0., f32::NAN, f32::NAN];
            let upstream = [2_f32];
            let mut output = [123_f32; 4];
            let args = [
                read(&weights),
                PackedArgRepr {
                    read: output.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(&output),
                    element: 4,
                },
                read(&upstream),
                read(&ids),
                read(&logits),
            ];
            let mut status = [0; 4];
            unsafe {
                (code.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
            }
            assert_eq!(
                (status[0], status[2]),
                expected,
                "{id_type:?} {ids:?} {weights:?}"
            );
            if expected.0 == STATUS_OK {
                assert_eq!(output, [-1., 1., 0., 0.]);
            } else {
                assert_eq!(output, [123.; 4]);
            }
        }
    }
}
