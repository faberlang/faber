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
