use super::*;

#[test]
fn constructor_static_resident_view_reuses_input() {
    use radix_mir::{MirConstant, MirTemp, MirTempId};
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let source = rank1_tensor_ty(&mut types, 4);
    let view = rank2_tensor_ty(&mut types, [2, 2]);
    let list = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list,
                    fields: MirAggregateFields::Ordered(
                        vec![2, 2]
                            .into_iter()
                            .map(|n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                            })
                            .collect(),
                    ),
                },
            },
            span: span(),
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    return_ty: view,
                },
            },
            span: span(),
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: radix_mir::MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                    ty: view,
                    span: span(),
                },
            },
            span: span(),
        },
        collection_statement(MirCollectionOp::TensorNeg, &[1], 2, view),
    ];
    let function = device_function(
        1,
        &mut interner,
        "view",
        &[(0, "x", source), (1, "v", view), (2, "out", view)],
        &[0],
        statements,
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![
            MirTemp {
                id: MirTempId(0),
                ty: list,
                span: span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: view,
                span: span(),
            },
        ],
        view,
        true,
    );
    let baseline = device_function(
        2,
        &mut interner,
        "baseline",
        &[(0, "x", view), (2, "out", view)],
        &[0],
        vec![collection_statement(
            MirCollectionOp::TensorNeg,
            &[0],
            2,
            view,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        Vec::new(),
        view,
        true,
    );
    let mut runtime_literal = function.clone();
    runtime_literal.blocks[0].statements[0].span = Span::new(4, 5);
    let mut repeated_runtime = runtime_literal.clone();
    repeated_runtime.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: view,
        mutable: false,
        span: span(),
    });
    repeated_runtime.blocks[0]
        .statements
        .push(collection_statement(
            MirCollectionOp::TensorNeg,
            &[1],
            3,
            view,
        ));
    // A second use of the physical input needs a distinct logical binding.
    let mut shared_source = function.clone();
    shared_source.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: source,
        mutable: false,
        span: span(),
    });
    shared_source.blocks[0]
        .statements
        .push(collection_statement(
            MirCollectionOp::TensorNeg,
            &[0],
            3,
            source,
        ));
    let build = |functions| {
        let validated = validated(&types, functions);
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &crate::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
    };
    let (program, _, emissions) =
        build(vec![function]).expect("static view uses the resident input");
    let (baseline, _, _) = build(vec![baseline]).expect("plain consumer builds");
    assert_eq!(program.kernels.len(), baseline.kernels.len());
    assert_eq!(program.launches.len(), baseline.launches.len());
    assert_eq!(
        program.kernels[0].resources.len(),
        baseline.kernels[0].resources.len()
    );
    let input = &emissions[0].signature.input;
    assert_eq!(input.source_local, Some(MirLocalId(0)));
    let physical = program.kernels[0]
        .resources
        .iter()
        .find(|resource| {
            resource.binding.binding == input.binding && resource.binding.group == input.group
        })
        .expect("input resource");
    assert_eq!(physical.version.shape, Some(vec![4]));
    assert_eq!(physical.access, MirKernelResourceAccess::Read);
    assert!(
        emissions[0].types.is_some(),
        "the view uses a private subchain emission"
    );
    assert!(
        build(vec![runtime_literal]).is_err(),
        "a literal runtime reshape remains refused"
    );
    assert!(
        build(vec![repeated_runtime]).is_err(),
        "repeated literal runtime reshape reads remain refused"
    );
    assert!(
        build(vec![shared_source]).is_err(),
        "a source needing two logical shapes remains refused"
    );
}
