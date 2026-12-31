use super::*;

// Exercise the actual MIR ABI and subchain signature path, including the layout constant.
#[test]
fn empty_contracts_keep_their_storage_operands() {
    for op in [
        MirCollectionOp::TensorGroupedMatMul,
        MirCollectionOp::TensorSsmConv1d,
        MirCollectionOp::TensorSsmScan,
    ] {
        let mut types = TypeTable::new();
        let left = rank2_tensor_ty(&mut types, [0, 4]);
        let right = if op == MirCollectionOp::TensorGroupedMatMul {
            rank3_tensor_ty(&mut types, [2, 4, 3])
        } else {
            rank2_tensor_ty(&mut types, [2, 4])
        };
        let output = if op == MirCollectionOp::TensorGroupedMatMul {
            rank3_tensor_ty(&mut types, [2, 0, 3])
        } else {
            left
        };
        let mut function = matmul_function_over(left, right, output);
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.intrinsic = MirIntrinsic::Collection(op);
        if op == MirCollectionOp::TensorSsmScan {
            call.args.pop();
            function.params.pop();
        }
        call.args.push(MirOperand::Constant(MirConstant::Int(0)));
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature =
            subchain_signature_for_emission(&function, &contract, &validation, &[]).unwrap();
        assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
        assert_eq!(signature.output.element_count, 0);
        if op == MirCollectionOp::TensorSsmScan {
            assert!(signature.extra_inputs.is_empty());
        } else {
            assert_eq!(signature.extra_inputs.len(), 1);
            assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(1)));
        }
        let plan =
            CollectionKernelPlan::from_contract(&signature, &contract, op, None).expect("plan");
        assert!(plan.validate().is_ok());
        let launch =
            KernelLaunchPlan::from_signature_plan_and_function(&signature, &plan, &function);
        let resources: Vec<_> = signature
            .resources_by_binding()
            .map(|slot| {
                let shape = radix_mir::abi::kernel_resource_shape(
                    slot.source_local,
                    None,
                    &function,
                    &validation,
                )
                .or_else(|| {
                    (slot.role == MirKernelResourceRole::Output)
                        .then(|| radix_mir::abi::kernel_result_shape(&function, &validation))
                        .flatten()
                });
                let mut value = version(1, slot.element_ty, slot.element_count);
                value.shape = shape;
                let role = if slot.access == MirKernelResourceAccess::Read {
                    BufferRole::Input
                } else {
                    BufferRole::Output
                };
                resource(
                    identity(slot.binding, "operand", role),
                    value,
                    slot.binding,
                    slot.access,
                )
            })
            .collect();
        let shapes = resources
            .iter()
            .map(|resource| {
                resource
                    .version
                    .shape
                    .clone()
                    .expect("literal resource shape")
            })
            .collect::<Vec<_>>();
        let kernel = KernelUnit {
            function: function.id,
            entry: "empty".into(),
            library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
            plan,
            resources,
            launch,
        };
        assert_eq!(
            crate::device_program::launch_geometry::launch_stages_for_call(&kernel, &shapes),
            Ok(crate::device_program::launch_geometry::LaunchStages::Empty)
        );
    }
}

#[test]
fn empty_contracts_preserve_declared_resource_encodings() {
    for op in [
        MirCollectionOp::TensorGroupedMatMul,
        MirCollectionOp::TensorSsmConv1d,
        MirCollectionOp::TensorSsmScan,
    ] {
        let mut types = TypeTable::new();
        let left = rank2_tensor_ty(&mut types, [0, 4]);
        let float64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let dims = if op == MirCollectionOp::TensorGroupedMatMul {
            vec![2, 4, 3]
        } else {
            vec![2, 4]
        };
        let indices = dims
            .into_iter()
            .map(|d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(indices));
        let right = MirType::semantic(types.intern(Type::Tensor(float64, shape)));
        let dims = if op == MirCollectionOp::TensorGroupedMatMul {
            vec![2, 0, 3]
        } else {
            vec![0, 4]
        };
        let indices = dims
            .into_iter()
            .map(|d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(indices));
        let output = MirType::semantic(types.intern(Type::Tensor(float64, shape)));
        let mut function = matmul_function_over(left, right, output);
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.intrinsic = MirIntrinsic::Collection(op);
        if op == MirCollectionOp::TensorSsmScan {
            call.args.pop();
        }
        call.args.push(MirOperand::Constant(MirConstant::Int(0)));
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
        assert_eq!(signature.output.element_ty, MirType::semantic(float64));
        if op != MirCollectionOp::TensorSsmScan {
            assert_eq!(
                signature.extra_inputs[0].element_ty,
                MirType::semantic(float64)
            );
        }
        assert_ne!(signature.input.element_ty, signature.output.element_ty);

        let output_alias = MirType::semantic(
            types.intern(Type::Alias(radix_types::DefId(123), output.semantic_id())),
        );
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[0].kind
        {
            call.return_ty = output_alias;
        }
        let validation = MirValidationContext::new(&types);
        let contract = collection_op_contract(&function, &validation)
            .unwrap()
            .unwrap();
        let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
        assert_eq!(signature.output.element_ty, MirType::semantic(float64));
    }
}

#[test]
fn empty_conv_still_refuses_a_zero_width_kernel() {
    let mut types = TypeTable::new();
    let input = rank2_tensor_ty(&mut types, [0, 4]);
    let kernel = rank2_tensor_ty(&mut types, [0, 4]);
    let mut function = matmul_function_over(input, kernel, input);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorSsmConv1d);
    call.args.push(MirOperand::Constant(MirConstant::Int(0)));
    let validation = MirValidationContext::new(&types);
    assert!(collection_op_contract(&function, &validation).is_err());
}

#[test]
fn grouped_zero_contraction_signature_retains_every_group_output() {
    let mut types = TypeTable::new();
    let left = rank2_tensor_ty(&mut types, [3, 0]);
    let right = rank3_tensor_ty(&mut types, [2, 0, 4]);
    let output = rank3_tensor_ty(&mut types, [2, 3, 4]);
    let mut function = matmul_function_over(left, right, output);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorGroupedMatMul);
    call.args.push(MirOperand::Constant(MirConstant::Int(0)));
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .unwrap()
        .unwrap();
    let signature =
        subchain_signature_for_emission(&function, &contract, &validation, &[]).unwrap();
    assert_eq!(signature.output.element_count, 24);
    let plan = CollectionKernelPlan::from_contract(
        &signature,
        &contract,
        MirCollectionOp::TensorGroupedMatMul,
        None,
    )
    .unwrap();
    assert!(plan.validate().is_ok());
}
