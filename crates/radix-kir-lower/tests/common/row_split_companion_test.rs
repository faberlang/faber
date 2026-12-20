use super::*;

/// Fused generated companions execute the computed product, two shared-weight steps, and scaled mean.
#[test]
fn generated_computed_matmul_companion_lowers() {
    lower_companion(false, false);
    lower_companion(false, true);
    scaled_companion_test::scaled_mean_companion();
}

/// The RMS VJP includes a row-vector square root followed by an unrelated scalar constant.
#[test]
fn generated_rms_matmul_companion_lowers() {
    lower_companion(true, false);
}

fn lower_companion(rms: bool, shared: bool) {
    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
        AirParam, AirProgram, AirTensorOp, AirValueId,
    };
    let mut types = TypeTable::new();
    let x = rank2_tensor_ty(&mut types, if rms { [2, 4] } else { [2, 3] }).semantic_id();
    let w = rank2_tensor_ty(&mut types, if rms { [4, 2] } else { [3, 2] }).semantic_id();
    let gamma = rank1_tensor_ty(&mut types, 4).semantic_id();
    if rms {
        rank1_tensor_ty(&mut types, 2);
    }

    let product = rank2_tensor_ty(&mut types, [2, 2]).semantic_id();
    let scalar = f32(&mut types).semantic_id();
    types.unit();
    types.tuple(if rms { vec![x, gamma, w] } else { vec![x, w] });
    let mut interner = Interner::new();
    let name = interner.intern("computed_loss");
    let backward = interner.intern("computed_loss_backward");
    let binding = |id, op, args: &[u32], ty| AirBinding {
        value: AirValueId(id),
        expr: AirExpr::TensorOp {
            op,
            args: args.iter().map(|id| AirValueId(*id)).collect(),
        },
        ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: radix_hir::DefId(1),
        name,
        params: (if rms { vec![x, gamma, w] } else { vec![x, w] })
            .into_iter()
            .enumerate()
            .map(|(id, ty)| AirParam {
                value: AirValueId(id as u32),
                source: radix_hir::DefId(id as u32 + 2),
                name: Some(name),
                ty,
                mode: radix_hir::HirParamMode::Owned,
                span: span(),
            })
            .collect(),
        body: if rms {
            AirBlock::new(
                vec![
                    binding(
                        3,
                        AirTensorOp::RmsNorm {
                            axis: 1,
                            epsilon_bits: Some((1e-5f64).to_bits()),
                        },
                        &[0, 1],
                        x,
                    ),
                    binding(4, AirTensorOp::MatMul, &[3, 2], product),
                    binding(5, AirTensorOp::Mean, &[4], scalar),
                ],
                Some(AirValueId(5)),
                span(),
            )
        } else if shared {
            AirBlock::new(
                vec![
                    binding(2, AirTensorOp::MatMul, &[0, 1], product),
                    binding(3, AirTensorOp::Mean, &[2], scalar),
                ],
                Some(AirValueId(3)),
                span(),
            )
        } else {
            AirBlock::new(
                vec![
                    binding(2, AirTensorOp::Add, &[1, 1], w),
                    binding(3, AirTensorOp::MatMul, &[0, 2], product),
                    binding(4, AirTensorOp::Mean, &[3], scalar),
                ],
                Some(AirValueId(4)),
                span(),
            )
        },
        return_ty: scalar,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let transpose_types = radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &transpose_types,
        radix_hir::DefId(0x8000_0001),
        backward,
        &handroll::FxHashMap::default(),
    )
    .unwrap();
    let (body, fusion) = radix_air::fusion::fuse_companion(companion.body, false);
    let companion = radix_air::AirFunction { body, ..companion };
    let context = radix_air_bridge::AirToMirContext {
        interner: Some(&interner),
        types: Some(&types),
        fusion_table: (!fusion.is_empty()).then_some(&fusion),
    };
    let mut mir = radix_air_bridge::to_mir_program(
        &AirProgram {
            functions: vec![companion],
        },
        &context,
    )
    .unwrap();
    mir.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);
    let decomposition = radix_kir_lower::kernel_decomposition::decompose_kernel_function_split(
        &mir.functions[0],
        &MirValidationContext::new(&types),
        radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
        false,
        true,
    )
    .unwrap();
    let fields = decomposition
        .return_tuple_fields(&mir.functions[0])
        .unwrap();
    let params: Vec<_> = mir.functions[0].params.iter().map(|p| p.local).collect();
    let validated = validated(&types, mir.functions);
    let metadata = fixture_metadata(&validated.program().functions);
    let options = DeviceProgramBuildOptions {
        split_recipes: true,
        resident_transposes: radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
        ..Default::default()
    };
    let (program, _, emissions) = build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
        &options,
        None,
    )
    .unwrap();
    let mut device = BTreeMap::new();
    for unit in &program.kernels {
        for r in &unit.resources {
            device
                .entry(r.buffer.id)
                .or_insert_with(|| vec![0; r.version.element_count as usize * 4]);
        }
    }
    let inputs = if rms {
        vec![
            vec![1., 2., 3., 4., 1., 1., 1., 1.],
            vec![1.; 4],
            vec![1., 2., 3., 4., 5., 6., 7., 8.],
            vec![1.],
        ]
    } else {
        vec![
            vec![1., 2., 3., 4., 5., 6.],
            vec![1., 2., 3., 4., 5., 6.],
            vec![1.],
        ]
    };
    for (local, values) in params.iter().zip(inputs) {
        for (unit, emission) in program.kernels.iter().zip(&emissions) {
            for r in emission.signature.resources().filter(|r| {
                r.source_local == Some(*local)
                    && r.access == radix_mir::MirKernelResourceAccess::Read
            }) {
                device.insert(bound_buffer(unit, r.binding), bytes(&values));
            }
        }
    }
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let programs = radix_kir_lower::profile::lower_kernel(
            &validated,
            &metadata,
            unit,
            emission,
            &Target::cranelift(),
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| {
            panic!(
                "{}: {error:?}\n{:#?}\n{:#?}",
                unit.entry, emission.signature, emission.function.blocks
            )
        });
        for program in programs {
            validate(&program, &Target::cranelift()).unwrap();
            let bindings = unit
                .resources
                .iter()
                .map(|r| {
                    (
                        format!("b{}", r.binding.binding),
                        device[&r.buffer.id].clone(),
                    )
                })
                .collect();
            let actual = run_clif(&program, bindings);
            for r in &unit.resources {
                if r.access != radix_mir::MirKernelResourceAccess::Read {
                    device.insert(
                        r.buffer.id,
                        actual[&format!("b{}", r.binding.binding)].clone(),
                    );
                }
            }
        }
    }
    assert_eq!(fields.len(), if rms { 3 } else { 2 });
    let mut first_gradients = Vec::new();
    {
        let expected = if rms {
            vec![
                vec![
                    -0.060858, -0.030428, 0.000001, 0.030431, -1.49997, -0.499975, 0.50002,
                    1.500015,
                ],
                vec![1.023857, 3.02801, 5.762458, 9.227203],
                vec![
                    0.341286, 0.341286, 0.432573, 0.432573, 0.52386, 0.52386, 0.615147, 0.615147,
                ],
            ]
        } else if shared {
            vec![
                vec![0.75, 1.75, 2.75, 0.75, 1.75, 2.75],
                vec![1.25, 1.25, 1.75, 1.75, 2.25, 2.25],
            ]
        } else {
            vec![
                vec![1.5, 3.5, 5.5, 1.5, 3.5, 5.5],
                vec![2.5, 2.5, 3.5, 3.5, 4.5, 4.5],
            ]
        };
        for (field, expected) in fields.iter().zip(expected) {
            let (unit, r) = program
                .kernels
                .iter()
                .zip(&emissions)
                .find_map(|(unit, e)| {
                    e.signature
                        .resources()
                        .find(|r| {
                            r.source_local == Some(*field)
                                && r.access != radix_mir::MirKernelResourceAccess::Read
                        })
                        .map(|r| (unit, r))
                })
                .expect("gradient output");
            let got: Vec<_> = device[&bound_buffer(unit, r.binding)]
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            close(&got, &expected, "companion gradient");
            first_gradients.push(got);
        }
    }
    if shared {
        let updated_weight: Vec<_> = [1., 2., 3., 4., 5., 6.]
            .iter()
            .zip(&first_gradients[1])
            .map(|(w, dw)| w - dw)
            .collect();
        let new_inputs = [
            vec![6., 5., 4., 3., 2., 1.],
            updated_weight.clone(),
            vec![2.],
        ];
        for (local, values) in params.iter().zip(new_inputs) {
            for (unit, emission) in program.kernels.iter().zip(&emissions) {
                for r in emission.signature.resources().filter(|r| {
                    r.source_local == Some(*local)
                        && r.access == radix_mir::MirKernelResourceAccess::Read
                }) {
                    device.insert(bound_buffer(unit, r.binding), bytes(&values));
                }
            }
        }
        // The second launch uses the weight computed from the first gradient, as the host loop does.
        for (unit, emission) in program.kernels.iter().zip(&emissions) {
            let programs = radix_kir_lower::profile::lower_kernel(
                &validated,
                &metadata,
                unit,
                emission,
                &Target::cranelift(),
                Determinism::Bounded,
            )
            .unwrap();
            for stage in programs {
                let bindings = unit
                    .resources
                    .iter()
                    .map(|r| {
                        (
                            format!("b{}", r.binding.binding),
                            device[&r.buffer.id].clone(),
                        )
                    })
                    .collect();
                let actual = run_clif(&stage, bindings);
                for r in &unit.resources {
                    if r.access != radix_mir::MirKernelResourceAccess::Read {
                        device.insert(
                            r.buffer.id,
                            actual[&format!("b{}", r.binding.binding)].clone(),
                        );
                    }
                }
            }
        }
        for (slot, (field, expected)) in fields
            .iter()
            .zip([
                vec![0.25, 1.75, 3.25, 0.25, 1.75, 3.25],
                vec![4.5, 4.5, 3.5, 3.5, 2.5, 2.5],
            ])
            .enumerate()
        {
            let (unit, r) = program
                .kernels
                .iter()
                .zip(&emissions)
                .find_map(|(unit, e)| {
                    e.signature
                        .resources()
                        .find(|r| {
                            r.source_local == Some(*field)
                                && r.access != radix_mir::MirKernelResourceAccess::Read
                        })
                        .map(|r| (unit, r))
                })
                .unwrap();
            let got: Vec<_> = device[&bound_buffer(unit, r.binding)]
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            close(&got, &expected, "second shared-weight step");
            if slot == 1 {
                let total: Vec<_> = got
                    .iter()
                    .zip(&first_gradients[1])
                    .map(|(a, b)| a + b)
                    .collect();
                let final_weight: Vec<_> = updated_weight
                    .iter()
                    .zip(&got)
                    .map(|(w, dw)| w - dw)
                    .collect();
                close(
                    &total,
                    &[5.75, 5.75, 5.25, 5.25, 4.75, 4.75],
                    "accumulated gradient",
                );
                close(
                    &final_weight,
                    &[-4.75, -3.75, -2.25, -1.25, 0.25, 1.25],
                    "updated weight",
                );
            }
        }
    }
}

#[path = "row_split_scaled_companion_test.rs"]
mod scaled_companion_test;
