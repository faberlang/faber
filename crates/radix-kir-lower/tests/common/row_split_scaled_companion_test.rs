use super::*;

pub(super) fn scaled_mean_companion() {
    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
        AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId,
    };
    let mut types = TypeTable::new();
    let tensor = rank2_tensor_ty(&mut types, [2, 2]).semantic_id();
    let scalar = f32(&mut types).semantic_id();
    types.unit();
    types.tuple(vec![tensor, tensor]);
    let mut interner = Interner::new();
    let name = interner.intern("scaled_loss");
    let backward = interner.intern("scaled_loss_backward");
    let binding = |id, expr, ty| AirBinding {
        value: AirValueId(id),
        expr,
        ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: radix_hir::DefId(1),
        name,
        params: (0..2)
            .map(|id| AirParam {
                value: AirValueId(id),
                source: radix_hir::DefId(id + 2),
                name: Some(name),
                ty: tensor,
                mode: radix_hir::HirParamMode::Owned,
                span: span(),
            })
            .collect(),
        body: AirBlock::new(
            vec![
                binding(
                    2,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    tensor,
                ),
                binding(
                    3,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    scalar,
                ),
                binding(4, AirExpr::Literal(AirLiteral::Float(0.5)), scalar),
                binding(
                    5,
                    AirExpr::Binary {
                        op: radix_air::AirBinOp::Mul,
                        lhs: AirValueId(3),
                        rhs: AirValueId(4),
                    },
                    scalar,
                ),
            ],
            Some(AirValueId(5)),
            span(),
        ),
        return_ty: scalar,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    // The corpus also launches the rank-two primal reduction before its companion.
    let primal_context = radix_air_bridge::AirToMirContext {
        interner: Some(&interner),
        types: Some(&types),
        fusion_table: None,
    };
    let mut primal_mir = radix_air_bridge::to_mir_program(
        &AirProgram {
            functions: vec![primal.clone()],
        },
        &primal_context,
    )
    .unwrap();
    primal_mir.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);
    let (primal_program, primal_emissions) = build(&types, &interner, primal_mir.functions, false);
    let emission = &primal_emissions[0];
    let validation = MirValidationContext::new(&types);
    let restored = emission
        .types
        .clone()
        .map(TypeTable::from_snapshot)
        .transpose()
        .unwrap();
    let scoped = restored.as_ref().map(|t| validation.with_types(t));
    let lowered = lower_tensor_kernel(
        &LaneKernel {
            name: &primal_program.kernels[0].entry,
            function: &emission.function,
            signature: &emission.signature,
            context: scoped.as_ref().unwrap_or(&validation),
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &primal_program.kernels[0].plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    validate(&lowered, &Target::cranelift()).unwrap();
    let mut bindings = BTreeMap::new();
    for resource in emission.signature.resources() {
        let values = match resource.source_local {
            Some(MirLocalId(0)) => vec![1., 2., 3., 4.],
            Some(MirLocalId(1)) => vec![2., 3., 4., 5.],
            _ => vec![0.],
        };
        bindings.insert(format!("b{}", resource.binding), bytes(&values));
    }
    let actual = run_clif(&lowered, bindings);
    let output = &actual[&format!("b{}", emission.signature.output.binding)];
    close(
        &[f32::from_le_bytes(output[..4].try_into().unwrap())],
        &[5.],
        "scaled mean primal",
    );
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &handroll::FxHashMap::default(),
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
    for (local, values) in params
        .iter()
        .zip([vec![1., 2., 3., 4.], vec![2., 3., 4., 5.], vec![1.]])
    {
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
        .unwrap_or_else(|e| panic!("{}: {e:?}", unit.entry));
        for stage in programs {
            validate(&stage, &Target::cranelift()).unwrap();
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
    assert_eq!(fields.len(), 2);
    for (field, expected) in fields
        .iter()
        .zip([vec![0.25, 0.375, 0.5, 0.625], vec![0.125, 0.25, 0.375, 0.5]])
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
        close(&got, &expected, "scaled mean gradient");
    }
}
