//! Matrix dynamic coordinates must be lists before any list runtime helper is used.

use super::*;

#[test]
fn matrix_coordinates_reject_scalar_carriers_for_reads_and_writes() {
    for op in [MirCollectionOp::TensorGet, MirCollectionOp::TensorSet] {
        let (mut program, types) = matrix_access_fixture(1, 1);
        let number = ty(&types, Primitive::Int);
        let mut arguments = vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(0)),
        ];
        if op == MirCollectionOp::TensorSet {
            arguments.push(MirOperand::Constant(MirConstant::Int(7)));
        }
        let destination =
            (op == MirCollectionOp::TensorGet).then(|| MirPlace::local(MirLocalId(1)));
        program.functions[0].blocks[0].statements.push(runtime_call(
            MirIntrinsic::Collection(op),
            arguments,
            destination,
            number,
        ));
        let error = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect_err("scalar coordinate must not reach a list helper");
        assert!(format!("{error:?}").contains("matrix coordinate list representation"));
    }
}

#[test]
fn matrix_coordinates_accept_list_carriers_for_reads_and_writes() {
    let (mut program, mut types) = matrix_access_fixture(1, 1);
    let number = ty(&types, Primitive::Int);
    let index = MirType::semantic(types.array(number.semantic_id()));
    program.functions[0].locals.push(local(2, index));
    let place = |id| MirPlace::local(MirLocalId(id));
    let operand = |id| MirOperand::Place(place(id));
    let statements = &mut program.functions[0].blocks[0].statements;
    statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: place(2),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: index,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ]),
            },
        },
        span: sample_span(),
    });
    statements.push(runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![operand(0), operand(2)],
        Some(place(1)),
        number,
    ));
    statements.push(runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![operand(0), operand(2), operand(1)],
        None,
        ty(&types, Primitive::Void),
    ));
    emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("coordinate lists remain supported");
}

#[test]
fn matrix_conversion_copies_register_cells_individually() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let vector = types.intern(Type::Vector(number, axis));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let inner_matrix = types.intern(Type::Matrix(number, shape));
    for element in [vector, inner_matrix] {
        let matrix = MirType::semantic(types.intern(Type::Matrix(element, shape)));
        let flat = types.array(element);
        let nested = types.array(flat);
        for source in [flat, nested] {
            let source = MirType::semantic(source);
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, source), local(1, matrix)],
                temps: Vec::new(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: source,
                                fields: MirAggregateFields::Ordered(Vec::new()),
                            },
                        },
                        span: sample_span(),
                    },
                    runtime_call(
                        MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: source,
                            target_ty: matrix,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        Some(MirPlace::local(MirLocalId(1))),
                        matrix,
                    ),
                ],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let object = emit_program(
                &program,
                &types,
                &Interner::new(),
                Some(MirFunctionId(0)),
                ["true", "false", "none", "tuple"].map(str::to_owned),
                &StructMeta::default(),
            )
            .expect("matrix conversion lowers");
            assert!(names(&object.bytes, crate::abi::DUPLICATE.name));
            assert!(!names(&object.bytes, crate::abi::LIST_EXTEND.name));
        }
    }
}
