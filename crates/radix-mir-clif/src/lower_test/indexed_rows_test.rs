//! CLIF lowering tests for the indexed gather/scatter row bridge.

use super::*;
use crate::lower::Decline;
use radix_types::IndexId;

fn f32_tensor(types: &mut TypeTable, extents: Vec<IndexId>) -> MirType {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Tuple(extents));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

fn i32_tensor(types: &mut TypeTable, extent: IndexId) -> MirType {
    let element = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

fn lower_single_statement(
    types: &TypeTable,
    locals: Vec<MirLocal>,
    statement: MirStatement,
) -> Result<Vec<u8>, Decline> {
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        statements: vec![statement],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    lower_program(&input)
}

#[test]
fn indexed_row_calls_lower_through_the_tensor_rows_bridge() {
    let mut types = TypeTable::new();
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let table = f32_tensor(&mut types, vec![two, three]);
    let updates = f32_tensor(&mut types, vec![two, two]);
    let ids = i32_tensor(&mut types, two);
    let gather = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Constant(MirConstant::Int(1)),
        ],
        Some(MirPlace::local(MirLocalId(2))),
        updates,
    );
    let object = lower_single_statement(
        &types,
        vec![local(0, table), local(1, ids), local(2, updates)],
        gather,
    )
    .expect("indexed gather lowers through the row bridge");
    assert!(names(&object, crate::abi::device::TENSOR_ROWS.name,));

    let scatter = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(3)),
        ],
        Some(MirPlace::local(MirLocalId(3))),
        table,
    );
    let object = lower_single_statement(
        &types,
        vec![
            local(0, table),
            local(1, ids),
            local(2, updates),
            local(3, table),
        ],
        scatter,
    )
    .expect("indexed scatter lowers through the row bridge");
    assert!(names(&object, crate::abi::device::TENSOR_ROWS.name,));
}

#[test]
fn indexed_row_calls_refuse_nonconstant_axis_out_of_band_policy_and_scalar_ids() {
    let mut types = TypeTable::new();
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let table = f32_tensor(&mut types, vec![two, three]);
    let updates = f32_tensor(&mut types, vec![two, two]);
    let ids = i32_tensor(&mut types, two);
    let int = ty(&types, Primitive::Int);
    let mut case_index = 0;
    for (args, expected) in [
        (
            // A runtime axis operand is not a compile-time constant.
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                MirOperand::Place(MirPlace::local(MirLocalId(2))),
            ],
            "tensor indexed axis or policy",
        ),
        (
            // The ids operand must be a tensor, not a scalar.
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
            "tensor indexed ids",
        ),
    ] {
        case_index += 1;
        let gather = runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather),
            args.clone(),
            Some(MirPlace::local(MirLocalId(2))),
            updates,
        );
        let error = match lower_single_statement(
            &types,
            vec![
                local(0, table),
                local(1, ids),
                local(2, updates),
                local(3, int),
            ],
            gather,
        ) {
            Err(error) => error,
            Ok(_) => panic!("gather refusal case {case_index} lowered instead of refusing"),
        };
        assert!(
            error.shape.contains(expected),
            "expected {expected} in {:?}",
            error.shape
        );
    }
    // The scatter policy code must stay inside the packed 0..=4 band; a gather axis of 5
    // would only fail its runtime range check, so this refusal is scatter-specific.
    let scatter = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(5)),
        ],
        Some(MirPlace::local(MirLocalId(3))),
        table,
    );
    let error = lower_single_statement(
        &types,
        vec![
            local(0, table),
            local(1, ids),
            local(2, updates),
            local(3, table),
        ],
        scatter,
    )
    .expect_err("out-of-band scatter policy refuses");
    assert!(
        error.shape.contains("tensor indexed axis or policy"),
        "expected the policy refusal in {:?}",
        error.shape
    );
}

#[test]
fn indexed_gather_copies_complex_cells_while_complex_scatter_declines() {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = types.complex(float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let table = MirType::semantic(types.intern(Type::Tensor(complex, table_shape)));
    let result = MirType::semantic(types.intern(Type::Tensor(complex, gather_shape)));
    let ids = i32_tensor(&mut types, two);
    let gather = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Constant(MirConstant::Int(1)),
        ],
        Some(MirPlace::local(MirLocalId(2))),
        result,
    );
    let object = lower_single_statement(
        &types,
        vec![local(0, table), local(1, ids), local(2, result)],
        gather,
    )
    .expect("complex indexed gather copies cells like the rank-2 gather");
    assert!(names(&object, crate::abi::device::TENSOR_ROWS.name,));

    let scatter = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(1)),
        ],
        Some(MirPlace::local(MirLocalId(3))),
        table,
    );
    let error = lower_single_statement(
        &types,
        vec![
            local(0, table),
            local(1, ids),
            local(2, result),
            local(3, table),
        ],
        scatter,
    )
    .expect_err("complex indexed scatter declines");
    assert_eq!(
        error.slug,
        Some("clif_complex_tensor_row_operation_not_yet")
    );
}
