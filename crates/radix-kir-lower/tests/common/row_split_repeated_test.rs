use super::*;

#[test]
fn generated_unequal_reduction_gradients() {
    run_generated_unequal(false);
}

#[test]
fn looped_generated_unequal_reduction_gradients() {
    run_generated_unequal(true);
}

fn run_generated_unequal(looped: bool) {
    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
        AirParam, AirProgram, AirTensorOp, AirValueId,
    };
    let mut types = TypeTable::new();
    let a = rank1_tensor_ty(&mut types, 4).semantic_id();
    let b = rank1_tensor_ty(&mut types, 2).semantic_id();
    let scalar = f32(&mut types).semantic_id();
    types.unit();
    types.tuple(vec![a, b]);
    let mut interner = Interner::new();
    let name = interner.intern("loss");
    let backward = interner.intern("loss_backward");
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
        params: [a, b]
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
        body: AirBlock::new(
            vec![
                binding(2, op(AirTensorOp::Mul, &[0, 0]), a),
                binding(3, op(AirTensorOp::Mean, &[2]), scalar),
                binding(4, op(AirTensorOp::Mul, &[1, 1]), b),
                binding(5, op(AirTensorOp::Mean, &[4]), scalar),
                binding(
                    6,
                    AirExpr::Binary {
                        op: radix_air::AirBinOp::Add,
                        lhs: AirValueId(3),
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
    let context = radix_air_bridge::AirToMirContext {
        interner: Some(&interner),
        types: Some(&types),
        fusion_table: None,
    };
    let mut mir = radix_air_bridge::to_mir_program(
        &AirProgram {
            functions: vec![companion],
        },
        &context,
    )
    .unwrap();
    mir.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);
    if looped {
        let integer = MirType::semantic(types.primitive(Primitive::Int));
        let boolean = MirType::semantic(types.primitive(Primitive::Bool));
        let function = &mut mir.functions[0];
        let id = function.locals.iter().map(|l| l.id.0).max().unwrap() + 1;
        for (local, ty) in [(id, integer), (id + 1, boolean)] {
            function.locals.push(MirLocal {
                id: MirLocalId(local),
                name: None,
                ty,
                mutable: true,
                span: span(),
            });
        }
        let assign = |local, value, ty| MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(local)),
                value: MirValue {
                    id: MirValueId(local),
                    kind: value,
                    ty,
                    span: span(),
                },
            },
            span: span(),
        };
        let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
        let original = function.blocks.remove(0);
        let block = |id, statements, kind| MirBlock {
            id: MirBlockId(id),
            statements,
            terminator: MirTerminator { kind, span: span() },
            span: span(),
        };
        let mut body = original.statements;
        body.push(assign(
            id,
            MirValueKind::Binary {
                op: radix_mir::MirBinOp::Add,
                lhs: local(id),
                rhs: MirOperand::Constant(MirConstant::Int(1)),
            },
            integer,
        ));
        function.blocks = vec![
            block(
                0,
                vec![assign(
                    id,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    integer,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![assign(
                    id + 1,
                    MirValueKind::Binary {
                        op: radix_mir::MirBinOp::Lt,
                        lhs: local(id),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    boolean,
                )],
                MirTerminatorKind::Branch {
                    condition: local(id + 1),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
            ),
            block(2, body, MirTerminatorKind::Goto(MirBlockId(1))),
            block(3, vec![], original.terminator.kind),
        ];
    }
    let decomposition = |split| {
        radix_kir_lower::kernel_decomposition::decompose_kernel_function_split(
            &mir.functions[0],
            &MirValidationContext::new(&types),
            radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
            false,
            split,
        )
        .unwrap()
    };
    let plain = decomposition(false);
    let split = decomposition(true);
    if !looped {
        assert_eq!(plain.subchains.len(), split.subchains.len());
        assert_ne!(plain.subchains[0].statements, split.subchains[0].statements);
    }
    let params: Vec<_> = mir.functions[0]
        .params
        .iter()
        .map(|param| param.local)
        .collect();
    let fields = split.return_tuple_fields(&mir.functions[0]).unwrap();
    let (program, emissions) = build(&types, &interner, mir.functions, true);
    let reduction_counts: Vec<_> = program
        .kernels
        .iter()
        .filter_map(|unit| {
            if let CollectionKernelPlan::TreeReduction(plan) = &unit.plan {
                Some(plan.length)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        reduction_counts,
        if looped { vec![4, 2, 4, 2] } else { vec![4, 2] }
    );
    let mut available = BTreeMap::new();
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        for resource in emission.signature.resources_by_binding() {
            if resource.kind != radix_mir::MirKernelResourceKind::StorageBuffer {
                continue;
            }
            let slot = unit
                .resources
                .iter()
                .find(|slot| slot.binding.binding == resource.binding)
                .unwrap();
            if resource.access == radix_mir::MirKernelResourceAccess::Read {
                let local = resource
                    .source_local
                    .expect("every data read names its source");
                assert!(
                    params.contains(&local) || available.get(&local) == Some(&slot.buffer.id),
                    "unseeded read {local:?} in {}",
                    unit.entry
                );
            } else if let Some(local) = resource.source_local {
                available.insert(local, slot.buffer.id);
            }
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
    for (local, values) in [(0, vec![1., 2., 3., 4.]), (1, vec![5., 6.]), (2, vec![3.])] {
        let (unit, resource) = program
            .kernels
            .iter()
            .zip(&emissions)
            .find_map(|(unit, e)| {
                e.signature
                    .resources()
                    .find(|r| {
                        r.source_local == Some(MirLocalId(local))
                            && r.access == radix_mir::MirKernelResourceAccess::Read
                    })
                    .map(|r| (unit, r))
            })
            .unwrap();
        device.insert(bound_buffer(unit, resource.binding), bytes(&values));
    }
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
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
                name: &unit.entry,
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
        if let CollectionKernelPlan::TreeReduction(plan) = &unit.plan {
            let name = format!("b{}", emission.signature.output.binding);
            let mean = f32::from_le_bytes(actual[&name][..4].try_into().unwrap());
            close(
                &[mean],
                &[if plan.length == 4 { 7.5 } else { 30.5 }],
                "loop reduction mean",
            );
        }
        for resource in &unit.resources {
            if resource.access != radix_mir::MirKernelResourceAccess::Read {
                device.insert(
                    resource.buffer.id,
                    actual[&format!("b{}", resource.binding.binding)].clone(),
                );
            }
        }
    }
    assert_eq!(fields.len(), 2, "both gradient results are returned");
    for (local, expected) in fields.iter().zip([vec![1.5, 3., 4.5, 6.], vec![15., 18.]]) {
        let buffer = available[local];
        let floats: Vec<_> = device[&buffer]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        close(&floats, &expected, "unequal generated gradients");
    }
}
