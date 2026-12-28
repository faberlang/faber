//! The pointwise materialization control governs both construction routes.
use super::constructor_tests::{
    collection_statement, device_function, fixture_metadata, rank2_tensor_ty, validated,
};
use crate::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_lexer::Interner;
use radix_mir::MirCollectionOp;
use radix_mir::device::MirCompanionMap;
use radix_mir::{MirLocalId, MirOperand, MirPlace};
use radix_types::TypeTable;

fn pointwise_program(
    policy: crate::pointwise_fusion::PointwiseFusionPolicy,
) -> (usize, Option<usize>) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = rank2_tensor_ty(&mut types, [4, 4]);
    let b = rank2_tensor_ty(&mut types, [4, 4]);
    let function = device_function(
        1,
        &mut interner,
        "pointwise_pair",
        &[
            (0, "a", a.clone()),
            (1, "b", b.clone()),
            (2, "t", a.clone()),
            (3, "u", a.clone()),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, a.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 0], 3, a.clone()),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        a,
        true,
    );
    let validated = validated(&types, vec![function]);
    let options = DeviceProgramBuildOptions {
        pointwise_fusion: policy,
        ..Default::default()
    };
    let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &options,
        None,
    )
    .unwrap();
    // The stage carrying the producer's result as a published input buffer.
    let producer_buffer_stage = emissions.iter().position(|emission| {
        std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .any(|resource| resource.source_local == Some(MirLocalId(2)))
    });
    (program.kernels.len(), producer_buffer_stage)
}

#[test]
fn companion_pointwise_optimized_pair_is_one_whole_function_stage() {
    let (stages, buffer) =
        pointwise_program(crate::pointwise_fusion::PointwiseFusionPolicy::Optimized);
    assert_eq!(stages, 1, "the pair shares one stage");
    assert_eq!(buffer, None, "no producer buffer is published");
}

#[test]
fn companion_pointwise_forced_materialization_bypasses_the_whole_function() {
    let (stages, buffer) =
        pointwise_program(crate::pointwise_fusion::PointwiseFusionPolicy::ForceMaterialized);
    assert_eq!(stages, 2, "the producer gets its own stage");
    assert_eq!(
        buffer,
        Some(1),
        "the consumer stage reads the producer's published buffer"
    );
}

#[test]
fn companion_pointwise_native_clif_contraction_sensitive_and_recipe_body() {
    use radix_kir::Target;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a_ty = rank2_tensor_ty(&mut types, [4, 4]);
    let function = device_function(
        1,
        &mut interner,
        "contraction_sensitive",
        &[
            (0, "a", a_ty.clone()),
            (1, "b", a_ty.clone()),
            (2, "c", a_ty.clone()),
            (3, "t", a_ty.clone()),
            (4, "u", a_ty.clone()),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 3, a_ty.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[3, 2], 4, a_ty.clone()),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        Vec::new(),
        a_ty,
        true,
    );
    let validated = validated(&types, vec![function]);

    let a_val = 1.0_f32 + f32::from_bits(0x3400_0000);
    let b_val = 1.0_f32 - f32::from_bits(0x3400_0000);
    let c_val = -1.0_f32;
    let separate = (a_val * b_val) + c_val;
    assert_ne!(
        a_val.mul_add(b_val, c_val).to_bits(),
        separate.to_bits(),
        "inputs must distinguish separate-op f32 rounding from FMA"
    );

    let a_buf = [a_val; 16];
    let b_buf = [b_val; 16];
    let c_buf = [c_val; 16];

    let run_policy = |policy| {
        let options = DeviceProgramBuildOptions {
            pointwise_fusion: policy,
            ..Default::default()
        };
        let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .unwrap();

        let mut producer_out = [0.0_f32; 16];
        let mut final_out = [0.0_f32; 16];
        for index in 0..program.kernels.len() {
            let kernel = crate::lane::LaneKernel {
                name: &program.kernels[index].entry,
                function: &emissions[index].function,
                signature: &emissions[index].signature,
                context: validated.validation(),
                domain: Some(0),
                rank: 2,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let kir_program = crate::lane::lower_tensor_kernel(
                &kernel,
                &program.kernels[index].plan,
                &Target::cranelift(),
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .unwrap();
            let compiled =
                radix_kir_clif::kir::compile_lane_stage(&kir_program, &Target::cranelift(), 0)
                    .expect("Cranelift stage compiles");
            let mut inline: Vec<Vec<u8>> = compiled
                .stage
                .bindings
                .iter()
                .map(|binding| match &binding.source {
                    radix_kir::BindingSource::FaultRecord => vec![0; 16],
                    radix_kir::BindingSource::Constants(block) => block
                        .pack(|value| match value {
                            radix_kir::ConstantValue::Window(_) => Ok::<_, String>(
                                [0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
                            ),
                            radix_kir::ConstantValue::Extent { .. } => {
                                Ok(4u32.to_le_bytes().to_vec())
                            }
                            other => panic!("unexpected constant {other:?}"),
                        })
                        .unwrap(),
                    _ => Vec::new(),
                })
                .collect();
            let sig = &emissions[index].signature;
            let resources: Vec<_> = std::iter::once(&sig.input)
                .chain(&sig.extra_inputs)
                .chain(std::iter::once(&sig.output))
                .chain(&sig.extra_outputs)
                .collect();
            let mut rows = Vec::with_capacity(compiled.stage.bindings.len());
            for (i, binding) in compiled.stage.bindings.iter().enumerate() {
                match &binding.source {
                    radix_kir::BindingSource::Param(param) => {
                        let slot: usize = param
                            .name()
                            .strip_prefix('b')
                            .and_then(|s| s.parse().ok())
                            .unwrap_or_else(|| panic!("unexpected param {}", param.name()));
                        let resource = resources[slot];
                        let is_output = slot >= 1 + sig.extra_inputs.len();
                        match resource.source_local {
                            Some(MirLocalId(0)) => rows.push(radix_kir_clif::abi::PackedArgRepr {
                                read: a_buf.as_ptr().cast(),
                                scratch: std::ptr::null_mut(),
                                len: std::mem::size_of_val(&a_buf),
                                element: 0,
                            }),
                            Some(MirLocalId(1)) => rows.push(radix_kir_clif::abi::PackedArgRepr {
                                read: b_buf.as_ptr().cast(),
                                scratch: std::ptr::null_mut(),
                                len: std::mem::size_of_val(&b_buf),
                                element: 0,
                            }),
                            Some(MirLocalId(2)) => rows.push(radix_kir_clif::abi::PackedArgRepr {
                                read: c_buf.as_ptr().cast(),
                                scratch: std::ptr::null_mut(),
                                len: std::mem::size_of_val(&c_buf),
                                element: 0,
                            }),
                            Some(MirLocalId(3)) => rows.push(radix_kir_clif::abi::PackedArgRepr {
                                read: producer_out.as_ptr().cast(),
                                scratch: if is_output {
                                    producer_out.as_mut_ptr().cast()
                                } else {
                                    std::ptr::null_mut()
                                },
                                len: std::mem::size_of_val(&producer_out),
                                element: if is_output {
                                    std::mem::size_of::<f32>() as u32
                                } else {
                                    0
                                },
                            }),
                            Some(MirLocalId(4)) | None if is_output => {
                                rows.push(radix_kir_clif::abi::PackedArgRepr {
                                    read: final_out.as_ptr().cast(),
                                    scratch: final_out.as_mut_ptr().cast(),
                                    len: std::mem::size_of_val(&final_out),
                                    element: std::mem::size_of::<f32>() as u32,
                                })
                            }
                            other => {
                                panic!("unexpected resource local {other:?} for {}", param.name())
                            }
                        }
                    }
                    radix_kir::BindingSource::FaultRecord
                    | radix_kir::BindingSource::Constants(_) => {
                        rows.push(radix_kir_clif::abi::PackedArgRepr {
                            read: inline[i].as_ptr().cast(),
                            scratch: inline[i].as_mut_ptr().cast(),
                            len: inline[i].len(),
                            element: 0,
                        });
                    }
                    other => panic!("unexpected binding {other:?}"),
                }
            }
            let mut status = [0u32; 4];
            unsafe {
                compiled.entry()(0, 16, rows.as_ptr(), rows.len(), status.as_mut_ptr());
            }
            assert_eq!(
                status[radix_kir_clif::abi::STATUS_KIND],
                radix_kir_clif::abi::STATUS_OK,
                "status={status:?} index={index} kernels={}",
                program.kernels.len()
            );
        }
        let producer_buffer_stage = emissions.iter().position(|emission| {
            std::iter::once(&emission.signature.input)
                .chain(&emission.signature.extra_inputs)
                .any(|resource| resource.source_local == Some(MirLocalId(3)))
        });
        (program.kernels.len(), producer_buffer_stage, final_out)
    };

    let (opt_stages, opt_buffer, opt_out) =
        run_policy(crate::pointwise_fusion::PointwiseFusionPolicy::Optimized);
    let (mat_stages, mat_buffer, mat_out) =
        run_policy(crate::pointwise_fusion::PointwiseFusionPolicy::ForceMaterialized);
    assert_eq!(opt_stages, 1);
    assert_eq!(opt_buffer, None, "optimized removes producer buffer");
    assert_eq!(mat_stages, 2);
    assert_eq!(
        mat_buffer,
        Some(1),
        "forced materialization publishes producer buffer to consumer stage"
    );
    for (o, m) in opt_out.iter().zip(mat_out.iter()) {
        assert_eq!(o.to_bits(), separate.to_bits());
        assert_eq!(m.to_bits(), separate.to_bits());
    }
}

#[test]
fn companion_pointwise_repeated_operand_materializes_in_both_policies() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = rank2_tensor_ty(&mut types, [4, 4]);
    let function = device_function(
        1,
        &mut interner,
        "repeated_operand",
        &[
            (0, "a", a.clone()),
            (1, "b", a.clone()),
            (2, "t", a.clone()),
            (3, "u", a.clone()),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, a.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 2], 3, a.clone()),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        a,
        true,
    );
    let validated = validated(&types, vec![function]);
    for policy in [
        crate::pointwise_fusion::PointwiseFusionPolicy::Optimized,
        crate::pointwise_fusion::PointwiseFusionPolicy::ForceMaterialized,
    ] {
        let options = DeviceProgramBuildOptions {
            pointwise_fusion: policy,
            ..Default::default()
        };
        let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .unwrap();
        assert_eq!(
            program.kernels.len(),
            2,
            "repeated operand t + t must materialize under {policy:?}"
        );
        let producer_buffer_stage = emissions.iter().position(|emission| {
            std::iter::once(&emission.signature.input)
                .chain(&emission.signature.extra_inputs)
                .any(|resource| resource.source_local == Some(MirLocalId(2)))
        });
        assert_eq!(
            producer_buffer_stage,
            Some(1),
            "consumer stage reads producer buffer under {policy:?}"
        );
    }
}

#[test]
fn companion_pointwise_recipe_containing_body_respects_policy() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let f32_id = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let dim4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape1 = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim4]));
    let r1 = radix_mir::MirType::semantic(types.intern(radix_types::Type::Tensor(f32_id, shape1)));
    let axis_sum = radix_mir::MirStatement {
        kind: radix_mir::MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(5))),
            call: radix_mir::MirRuntimeCall {
                intrinsic: radix_mir::MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(4))),
                    MirOperand::Constant(radix_mir::MirConstant::Int(1)),
                ],
                return_ty: r1.clone(),
            },
        },
        span: radix_lexer::Span::default(),
    };
    let function = device_function(
        1,
        &mut interner,
        "pointwise_then_axis_sum",
        &[
            (0, "a", r2.clone()),
            (1, "b", r2.clone()),
            (2, "c", r2.clone()),
            (3, "t", r2.clone()),
            (4, "u", r2.clone()),
            (5, "s", r1.clone()),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 3, r2.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[3, 2], 4, r2),
            axis_sum,
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
        Vec::new(),
        r1,
        true,
    );
    let validated = validated(&types, vec![function]);
    let run_recipe = |policy| {
        let options = DeviceProgramBuildOptions {
            pointwise_fusion: policy,
            ..Default::default()
        };
        let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .unwrap();
        let producer_buffer_stage = emissions.iter().position(|emission| {
            std::iter::once(&emission.signature.input)
                .chain(&emission.signature.extra_inputs)
                .any(|resource| resource.source_local == Some(MirLocalId(3)))
        });
        (program.kernels.len(), producer_buffer_stage)
    };
    let (opt_stages, opt_buffer) =
        run_recipe(crate::pointwise_fusion::PointwiseFusionPolicy::Optimized);
    let (mat_stages, mat_buffer) =
        run_recipe(crate::pointwise_fusion::PointwiseFusionPolicy::ForceMaterialized);
    assert_eq!(opt_buffer, None, "optimized removes producer buffer");
    assert_eq!(mat_buffer, Some(1), "consumer stage reads producer buffer");
    assert!(
        opt_stages < mat_stages,
        "optimized ({opt_stages}) has fewer stages than forced materialized ({mat_stages})"
    );
}
