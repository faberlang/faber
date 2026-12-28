use super::*;

#[test]
fn generated_mse_companion() {
    run_generated_mse(false);
}

/// The pipeline fuses the companion body before AIR→MIR.
#[test]
fn fused_generated_mse_companion() {
    run_generated_mse(true);
}

#[test]
fn generated_scaled_mean_primal_tail() {
    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirOriginRole,
        AirParam, AirProgram, AirTensorOp, AirValueId,
    };
    let mut types = TypeTable::new();
    let tensor = rank1_tensor_ty(&mut types, 4).semantic_id();
    let scalar = f32(&mut types).semantic_id();
    types.unit();
    let mut interner = Interner::new();
    let name = interner.intern("scaled_mean");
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
    let context = radix_air_bridge::AirToMirContext {
        interner: Some(&interner),
        types: Some(&types),
        fusion_table: None,
    };
    let mut mir = radix_air_bridge::to_mir_program(
        &AirProgram {
            functions: vec![primal],
        },
        &context,
    )
    .unwrap();
    mir.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);
    let (program, emissions) = build(&types, &interner, mir.functions, false);
    let emission = &emissions[0];
    let validation = MirValidationContext::new(&types);
    let restored = emission
        .types
        .clone()
        .map(TypeTable::from_snapshot)
        .transpose()
        .unwrap();
    let scoped = restored.as_ref().map(|types| validation.with_types(types));
    let lowered = lower_tensor_kernel(
        &LaneKernel {
            name: &program.kernels[0].entry,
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
        &program.kernels[0].plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    validate(&lowered, &Target::cranelift()).unwrap();
    let mut memory = Memory::new();
    for resource in emission.signature.resources() {
        let data = match resource.source_local {
            Some(MirLocalId(0)) => Buffer::from_f32(&[1., 2., 3., 4.]),
            Some(MirLocalId(1)) => Buffer::from_f32(&[2., 3., 4., 5.]),
            _ => Buffer::zeroed(ScalarType::F32, 1),
        };
        memory = memory.with_buffer(&format!("b{}", resource.binding), data);
    }
    run(&lowered, &mut memory).unwrap();
    assert_eq!(
        memory
            .buffer(&format!("b{}", emission.signature.output.binding))
            .unwrap()
            .f32s(),
        &[5.]
    );
}

/// Lower the actual reverse-AD companion of the scalar MSE expression.
fn run_generated_mse(fused: bool) {
    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
        AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId,
    };
    let mut types = TypeTable::new();
    let tensor = rank1_tensor_ty(&mut types, 4).semantic_id();
    let scalar = f32(&mut types).semantic_id();
    types.unit();
    types.tuple(vec![tensor, tensor]);
    let mut interner = Interner::new();
    let name = interner.intern("mse");
    let backward = interner.intern("mse_backward");
    let binding = |id, expr, ty| AirBinding {
        value: AirValueId(id),
        expr,
        ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    let op = |op, args: &[u32]| AirExpr::TensorOp {
        op,
        args: args.iter().map(|id| AirValueId(*id)).collect(),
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
                binding(2, op(AirTensorOp::Sub, &[0, 1]), tensor),
                binding(3, op(AirTensorOp::Mul, &[2, 2]), tensor),
                binding(4, op(AirTensorOp::Mean, &[3]), scalar),
                binding(5, AirExpr::Literal(AirLiteral::Float(0.5)), scalar),
                binding(
                    6,
                    AirExpr::Binary {
                        op: radix_air::AirBinOp::Mul,
                        lhs: AirValueId(4),
                        rhs: AirValueId(5),
                    },
                    scalar,
                ),
            ],
            Some(AirValueId(6)),
            span(),
        ),
        return_ty: scalar,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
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
    let (body, fusion) = if fused {
        radix_air::fusion::fuse_companion(companion.body, false)
    } else {
        (companion.body, radix_air::fusion::FusionTable::default())
    };
    let air = AirProgram {
        functions: vec![radix_air::AirFunction { body, ..companion }],
    };
    let context = radix_air_bridge::AirToMirContext {
        interner: Some(&interner),
        types: Some(&types),
        fusion_table: (!fusion.is_empty()).then_some(&fusion),
    };
    let mut mir = radix_air_bridge::to_mir_program(&air, &context).unwrap();
    mir.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);
    let (fused, fused_emissions) = build(&types, &interner, mir.functions.clone(), false);
    let emission = &fused_emissions[0];
    let restored = emission
        .types
        .clone()
        .map(TypeTable::from_snapshot)
        .transpose()
        .unwrap();
    let validation = MirValidationContext::new(&types);
    let scoped = restored.as_ref().map(|types| validation.with_types(types));
    let refusal = lower_tensor_kernel(
        &LaneKernel {
            name: &fused.kernels[0].entry,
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
        &fused.kernels[0].plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("the unsplit reduction and tensor tail are not silently dropped");
    assert!(
        matches!(refusal, LowerError::Unsupported { ref form, .. } if form == "a computed tree reduction tail over something that is not its reduction result")
    );
    let (program, emissions) = build(&types, &interner, mir.functions, true);
    assert_eq!(program.kernels.len(), 3);
    let producer = bound_buffer(&program.kernels[1], emissions[1].signature.output.binding);
    let consumer = &emissions[2].signature.input;
    assert_eq!(
        consumer.source_local,
        emissions[1].signature.output.source_local
    );
    assert_eq!(
        bound_buffer(&program.kernels[2], consumer.binding),
        producer
    );
    // Every read of a computed value names its producer: the reading slot
    // carries the producer's source local and binds the buffer the producer
    // wrote, whichever earlier subchain produced it. The companion's own
    // parameters are the only reads without a producer.
    let parameters = [MirLocalId(0), MirLocalId(1), MirLocalId(3)];
    let mut producers = BTreeMap::new();
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let slots: Vec<_> = emission
            .signature
            .resources()
            .zip(&unit.resources)
            .map(|(resource, slot)| (resource, slot.buffer.id, slot.access))
            .collect();
        for (resource, buffer, _) in slots
            .iter()
            .filter(|(_, _, access)| *access != radix_mir::MirKernelResourceAccess::Read)
        {
            producers.insert(*buffer, resource.source_local);
        }
        for (resource, buffer, _) in slots
            .iter()
            .filter(|(_, _, access)| *access == radix_mir::MirKernelResourceAccess::Read)
        {
            let local = resource.source_local.expect("a read names its value");
            if parameters.contains(&local) {
                continue;
            }
            assert_eq!(
                producers[buffer],
                Some(local),
                "a read is bound to the buffer its producer wrote"
            );
        }
    }
    let mut device = BTreeMap::new();
    for unit in &program.kernels {
        for resource in &unit.resources {
            device
                .entry(resource.buffer.id)
                .or_insert_with(|| vec![0; resource.version.element_count as usize * 4]);
        }
    }
    device.insert(
        bound_buffer(&program.kernels[0], emissions[0].signature.input.binding),
        bytes(&[1., 3., -2., 4.]),
    );
    device.insert(
        bound_buffer(
            &program.kernels[0],
            emissions[0].signature.extra_inputs[0].binding,
        ),
        bytes(&[0., 1., 2., 3.]),
    );
    let seed = emissions[2]
        .signature
        .extra_inputs
        .iter()
        .find(|input| input.source_local == Some(MirLocalId(3)))
        .unwrap();
    device.insert(
        bound_buffer(&program.kernels[2], seed.binding),
        bytes(&[2.]),
    );
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let validation = MirValidationContext::new(&types);
        let restored = emission
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .unwrap();
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        let lowered = lower_tensor_kernel(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            &unit.plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        validate(&lowered, &Target::cranelift()).unwrap();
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
        let actual = run_clif(&lowered, bindings);
        for resource in &unit.resources {
            if resource.access != radix_mir::MirKernelResourceAccess::Read {
                device.insert(
                    resource.buffer.id,
                    actual[&format!("b{}", resource.binding.binding)].clone(),
                );
            }
        }
    }
    let mean = f32::from_le_bytes(device[&producer][..4].try_into().unwrap());
    close(&[mean], &[5.5], "generated MSE mean");
    let last = &program.kernels[2];
    for (resource, expected) in [
        (&emissions[2].signature.output, vec![0.5, 1., -2., 0.5]),
        (
            &emissions[2].signature.extra_outputs[0],
            vec![-0.5, -1., 2., -0.5],
        ),
    ] {
        let buffer = bound_buffer(last, resource.binding);
        let floats: Vec<_> = device[&buffer]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        close(&floats, &expected, "generated MSE gradient");
    }
}
