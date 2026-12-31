use super::*;

fn rank4_ty(types: &mut TypeTable, dims: [u64; 4]) -> MirType {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dims = dims
        .into_iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

#[test]
fn empty_attention_contract_accepts_each_kind_and_rejects_zero_axes() {
    for kind in 0..=4 {
        let mut types = TypeTable::new();
        let mut function = v_projection_function(&mut types, 0, 0, 2, 3, 4, 24);
        let output = if kind == 0 {
            rank4_ty(&mut types, [2, 3, 0, 4])
        } else if kind >= 3 {
            rank4_ty(&mut types, [2, 3, 0, 0])
        } else {
            rank3_ty(&mut types, [2, 0, 4])
        };
        function.params[2].ty = output;
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.return_ty = output;
        call.args[3] = MirOperand::Constant(MirConstant::Int(kind));
        if kind == 3 {
            call.args[2] = MirOperand::Constant(MirConstant::Float(0.5));
        }
        let contract = collection_op_contract(&function, &MirValidationContext::new(&types))
            .expect("zero sequence is a valid ABI constant")
            .expect("attention contract");
        assert!(matches!(
            contract,
            CollectionOpContract::BatchedAttention {
                seq: 0,
                output_elements: 0,
                ..
            }
        ));
    }
    for (heads, groups, dim, hidden) in [(0, 3, 4, 24), (2, 0, 4, 24), (2, 3, 0, 24), (2, 3, 4, 0)]
    {
        let mut types = TypeTable::new();
        let function = v_projection_function(&mut types, 0, 0, heads, groups, dim, hidden);
        assert!(collection_op_contract(&function, &MirValidationContext::new(&types)).is_err());
    }
    for (rows, seq) in [(0, 1), (1, 0)] {
        let mut types = TypeTable::new();
        let function = v_projection_function(&mut types, rows, seq, 2, 3, 4, 24);
        assert!(collection_op_contract(&function, &MirValidationContext::new(&types)).is_err());
    }
}
