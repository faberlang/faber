use super::*;

#[test]
fn scalar_sqrt_buffer_normalization_lowers_and_runs() {
    let (mut function, mut signature, mut types) = elementwise_neg_fixture(4);
    let span = radix_lexer::Span::default();
    let scalar_ty = signature.input.element_ty;
    let f32_id = scalar_ty.semantic_id();
    let shape = types.intern_index(IndexExpr::Literal(1));
    let ss_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    function.params.push(MirParam {
        local: MirLocalId(2),
        name: None,
        ty: ss_ty,
        mode: MirParamMode::Owned,
        span,
    });
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: ss_ty,
        mutable: false,
        span,
    });
    let mut ss_resource = signature.input.clone();
    ss_resource.binding = 2;
    ss_resource.element_count = 1;
    ss_resource.source_local = Some(MirLocalId(2));
    ss_resource.source_name = Some("b2".into());
    signature.extra_inputs.push(ss_resource);
    for id in 0..3 {
        function.temps.push(MirTemp {
            id: MirTempId(id),
            ty: scalar_ty,
            span,
        });
    }
    let indexed = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(2)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };
    let binary = |id, op, lhs, rhs| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: scalar_ty,
                span,
            },
        },
        span,
    };
    function.blocks[0].statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(
                        MirMathFunction::Sqrt,
                    )),
                    args: vec![MirOperand::Place(indexed)],
                    return_ty: scalar_ty,
                },
            },
            span,
        },
        binary(
            1,
            MirBinOp::Add,
            MirOperand::Temp(MirTempId(0)),
            MirOperand::Constant(MirConstant::Float(1.0)),
        ),
        binary(
            2,
            MirBinOp::Div,
            MirOperand::Constant(MirConstant::Float(1.0)),
            MirOperand::Temp(MirTempId(1)),
        ),
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Mul),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(2)),
                    ],
                    return_ty: function.params[0].ty,
                },
            },
            span,
        },
    ];
    let validated = radix_mir::validate::ValidatedMir::new(
        radix_mir::MirProgram {
            functions: vec![function.clone()],
        },
        MirValidationContext::new(&types),
    )
    .expect("scalar receiver and normalization MIR validate");
    let context = MirValidationContext::new(&types);
    let decomposition = crate::kernel_decomposition::decompose_kernel_function(&function, &context)
        .expect("scalar sqrt stays with its tensor consumer");
    assert_eq!(decomposition.subchains.len(), 1);
    assert!(matches!(
        decomposition.subchains[0].plan,
        CollectionKernelPlan::Elementwise
    ));
    let mut unsupported = validated.program().functions[0].clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut unsupported.blocks[0].statements[0].kind
    else {
        panic!("sqrt call")
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::ScalarMath(MirMathFunction::Sin));
    assert!(matches!(
        crate::device_program_plans::resolve_subchain_plan(&function, &function, &context).unwrap(),
        CollectionKernelPlan::Elementwise
    ));
    assert!(
        crate::device_program_plans::kernel_plan_for_function(&function, &signature, &context)
            .is_ok()
    );
    assert!(
        crate::device_program_plans::resolve_subchain_plan(&unsupported, &unsupported, &context)
            .is_err()
    );
    assert!(
        crate::device_program_plans::kernel_plan_for_function(&unsupported, &signature, &context)
            .is_err()
    );
    assert!(
        crate::kernel_decomposition::decompose_kernel_function(&unsupported, &context).is_err()
    );
    let kernel = LaneKernel {
        name: "scalar_sqrt",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    for (input, ss, expected) in [
        ([3.0, 4.0, 3.0, 4.0], 25.0, [0.5, 2.0 / 3.0, 0.5, 2.0 / 3.0]),
        ([0.0, 0.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0, 0.0]),
    ] {
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 4))
            .with_buffer("b2", Buffer::from_f32(&[ss]));
        run(&program, &mut memory).unwrap();
        for (got, want) in memory.buffer("b1").unwrap().f32s().iter().zip(expected) {
            assert!((got - want).abs() < 0.00001, "{got} != {want}");
        }
    }
}
