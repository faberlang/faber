use super::*;

#[test]
fn empty_projection_contract_reaches_signature_and_valid_plan() {
    use crate::device_program::launch_geometry::{LaunchStages, launch_stages_for_call};
    for kind in 0..=2 {
        let mut types = TypeTable::new();
        let input = rank2_tensor_ty(&mut types, [0, 24]);
        let width = if kind == 0 { 24 } else { 8 };
        let weights = rank2_tensor_ty(&mut types, [24, width]);
        let output_shape = if kind == 0 {
            vec![2, 3, 0, 4]
        } else {
            vec![2, 0, 4]
        };
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let dims = output_shape
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        let output = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let mut function = matmul_function_over(input, weights, output);
        function.locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: output,
            mutable: true,
            span: test_span(),
        });
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention);
        call.args.extend(
            [6, kind, 2, 3, 0, 4, 24]
                .into_iter()
                .map(|n| MirOperand::Constant(MirConstant::Int(n))),
        );
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
        assert_eq!(signature.input.element_count, 0);
        assert_eq!(signature.output.element_count, 0);
        let plan = kernel_plan_for_function(&function, &signature, &validation)
            .unwrap()
            .unwrap();
        plan.validate().unwrap();
        let CollectionKernelPlan::BatchedAttention(plan) = plan else {
            panic!("attention plan")
        };
        assert_eq!(plan.seq, 0);
        if kind == 2 {
            assert_eq!(plan.output_strides, [4, 4, 1, 1]);
        }
        let shapes = [vec![0, 24], vec![24, width], output_shape];
        let resources = shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let access = if i == 2 {
                    MirKernelResourceAccess::Write
                } else {
                    MirKernelResourceAccess::Read
                };
                let role = if i == 2 {
                    BufferRole::Output
                } else {
                    BufferRole::Input
                };
                let mut v = version(1, signature.input.element_ty, shape.iter().product());
                v.shape = Some(shape.clone());
                resource(identity(i as u32, "attention", role), v, i as u32, access)
            })
            .collect();
        let kernel = KernelUnit {
            function: function.id,
            entry: "attention".into(),
            library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
            plan: CollectionKernelPlan::BatchedAttention(plan),
            resources,
            launch: KernelLaunchPlan {
                workgroup: signature.workgroup,
                dispatch_size: signature.dispatch_size,
                workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        };
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        for slot in 0..3 {
            let mut bad = shapes.clone();
            bad[slot][0] += 1;
            assert!(launch_stages_for_call(&kernel, &bad).is_err());
        }
        let mut missing_layout = kernel.clone();
        if let CollectionKernelPlan::BatchedAttention(plan) = &mut missing_layout.plan {
            plan.layout = None;
        }
        assert!(launch_stages_for_call(&missing_layout, &shapes).is_err());
        let mut invalid_weight = kernel.clone();
        let mut bad_weight_shapes = shapes.clone();
        bad_weight_shapes[1] = vec![24, width + 1];
        invalid_weight.resources[1].version.shape = Some(bad_weight_shapes[1].clone());
        invalid_weight.resources[1].version.element_count = 24 * (width + 1);
        assert!(launch_stages_for_call(&invalid_weight, &bad_weight_shapes).is_err());
        let mut invalid = kernel.clone();
        invalid.launch.workgroup.x = 0;
        assert!(launch_stages_for_call(&invalid, &shapes).is_err());
        let CollectionKernelPlan::BatchedAttention(invalid_plan) = &mut invalid.plan else {
            unreachable!()
        };
        invalid_plan.head_dim = 0;
        assert!(invalid.plan.validate().is_err());
        let element64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let dims64 = shapes[2]
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape64 = types.intern_index(IndexExpr::Tuple(dims64));
        let output64 = MirType::semantic(types.intern(Type::Tensor(element64, shape64)));
        let mut mixed = function.clone();
        mixed.locals.last_mut().unwrap().ty = output64;
        let MirStatementKind::RuntimeCall { call, .. } = &mut mixed.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.return_ty = output64;
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&mixed, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&mixed, &contract, &validation).unwrap();
        assert_eq!(signature.output.element_ty, MirType::semantic(element64));
        assert_ne!(signature.output.element_ty, signature.input.element_ty);
        let mut invalid = plan;
        invalid.output_strides[0] = 0;
        assert!(
            CollectionKernelPlan::BatchedAttention(invalid)
                .validate()
                .is_err()
        );
        invalid = plan;
        invalid.kv_heads = u64::MAX;
        invalid.q_per_kv = 2;
        assert!(
            CollectionKernelPlan::BatchedAttention(invalid)
                .validate()
                .is_err()
        );
    }
}

#[test]
fn empty_scores_and_softmax_follow_attention_shape_laws() {
    use crate::device_program::launch_geometry::{LaunchStages, launch_stages_for_call};
    for scores in [true, false] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let q_dims = if scores { [2, 3, 0, 4] } else { [2, 3, 0, 0] };
        let q_dims = q_dims
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let q_shape = types.intern_index(IndexExpr::Tuple(q_dims));
        let q = MirType::semantic(types.intern(Type::Tensor(element, q_shape)));
        let k = rank3_tensor_ty(&mut types, [2, 0, 4]);
        let dims = [2, 3, 0, 0]
            .into_iter()
            .map(|d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        let output = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let mut function = matmul_function_over(q, k, output);
        function.locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: output,
            mutable: true,
            span: test_span(),
        });
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention);
        if scores {
            call.args
                .push(MirOperand::Constant(MirConstant::Float(1.0)));
        } else {
            call.args.remove(1);
        }
        call.args.extend(
            [if scores { 3 } else { 4 }, 2, 3, 0, 4, 24]
                .into_iter()
                .map(|n| MirOperand::Constant(MirConstant::Int(n))),
        );
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
        let plan = kernel_plan_for_function(&function, &signature, &validation)
            .unwrap()
            .unwrap();
        let shapes = if scores {
            vec![vec![2, 3, 0, 4], vec![2, 0, 4], vec![2, 3, 0, 0]]
        } else {
            vec![vec![2, 3, 0, 0], vec![2, 3, 0, 0]]
        };
        let resources = shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let last = i + 1 == shapes.len();
                let access = if last {
                    MirKernelResourceAccess::Write
                } else {
                    MirKernelResourceAccess::Read
                };
                let role = if last {
                    BufferRole::Output
                } else {
                    BufferRole::Input
                };
                let mut v = version(1, signature.input.element_ty, shape.iter().product());
                v.shape = Some(shape.clone());
                resource(identity(i as u32, "attention", role), v, i as u32, access)
            })
            .collect();
        let kernel = KernelUnit {
            function: function.id,
            entry: "attention".into(),
            library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
            plan,
            resources,
            launch: KernelLaunchPlan {
                workgroup: signature.workgroup,
                dispatch_size: signature.dispatch_size,
                workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        };
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        let mut unexpected_layout = kernel.clone();
        if let CollectionKernelPlan::BatchedAttention(plan) = &mut unexpected_layout.plan {
            plan.layout = Some(radix_mir::abi::PackedStorageLayout::F32);
        }
        assert!(launch_stages_for_call(&unexpected_layout, &shapes).is_err());
        for slot in 0..shapes.len() {
            let mut bad = shapes.clone();
            bad[slot][0] += 1;
            assert!(launch_stages_for_call(&kernel, &bad).is_err());
        }
        let element64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let dims64 = [2, 3, 0, 0]
            .into_iter()
            .map(|d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape64 = types.intern_index(IndexExpr::Tuple(dims64));
        let output64 = MirType::semantic(types.intern(Type::Tensor(element64, shape64)));
        function.locals.last_mut().unwrap().ty = output64;
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.return_ty = output64;
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
        assert_eq!(signature.output.element_ty, MirType::semantic(element64));
        assert_ne!(signature.output.element_ty, signature.input.element_ty);
    }
}
