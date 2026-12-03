//! Fail-closed CLIF lowering tests for complex tensor operations before #5166.

use super::*;

#[test]
fn complex_tensor_glyph_lifts_decline_by_name() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(IndexExpr::Literal(2));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = types.complex(float);
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    for op in [MirCollectionOp::TensorMul, MirCollectionOp::TensorDiv] {
        let mut program = single_function(FunctionShape {
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: tensor,
                    mode: MirParamMode::Owned,
                    span: sample_span(),
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: tensor,
                    mode: MirParamMode::Owned,
                    span: sample_span(),
                },
            ],
            locals: vec![local(0, tensor), local(1, tensor), local(2, tensor)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(op),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                tensor,
            )],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(2),
            )))),
            return_ty: tensor,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let mut entry = program.functions[0].clone();
        entry.id = MirFunctionId(1);
        entry.params.clear();
        entry.return_ty = ty(&types, Primitive::Void);
        entry.blocks[0].statements.clear();
        entry.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        program.functions.push(entry);
        let interner = Interner::new();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(1)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let error = lower_program(&input).expect_err("complex tensor glyph lift must fail closed");
        assert_eq!(error.slug, Some("clif_complex_tensor_carrier_not_yet"));
        assert!(!crate::capability::classify_with_types(&program, &types).is_capable());
    }
}
