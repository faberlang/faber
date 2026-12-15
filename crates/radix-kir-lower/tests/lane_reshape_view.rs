//! A statically proven, element-count-preserving reshape inside a lane body is
//! a zero-copy view: reads through it address the source buffer in the source's
//! flat element order. Unproven or retyping reshapes stay refused by name.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ScalarType;
use radix_mir::{MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirTempId};
use radix_types::{IndexExpr, TypeId};

/// A tensor type whose axes are the literal `dims`.
fn tensor_of_shape(types: &mut Types, element: TypeId, dims: &[i64]) -> TypeId {
    let axes: Vec<_> = dims
        .iter()
        .map(|dim| {
            types
                .table
                .intern_index(IndexExpr::Literal(u64::try_from(*dim).unwrap()))
        })
        .collect();
    let shape = match axes.as_slice() {
        [one] => *one,
        _ => types.table.intern_index(IndexExpr::Tuple(axes)),
    };
    types.table.tensor_with_shape(element, shape)
}

/// Cell `index` of the tensor local `local`.
fn local_cell(local: u32, index: i64) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local)),
        projections: vec![MirProjection::Index(int(index))],
    }
}

/// Cell `index` of the tensor temporary `temp`.
fn temp_cell(temp: u32, index: i64) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Temp(MirTempId(temp)),
        projections: vec![MirProjection::Index(int(index))],
    }
}

/// Lower a body whose input is `[8] i64` and run it over `input`.
fn run(types: &mut Types, body: Body, input: &[i64]) -> Vec<i64> {
    let program = lower_kernel(types, types.int(), types.int(), body)
        .unwrap_or_else(|error| panic!("the reshape view lowers: {error:?}"));
    let text = format!("{program:?}");
    assert!(
        !text.contains("Reshape"),
        "the view leaves no reshape call behind: {text}"
    );
    let outcome = run_program(&program, ScalarType::I64, input, ScalarType::I64);
    assert_eq!(outcome.fault, None, "no bounds fault over the view");
    outcome.out
}

#[test]
fn a_static_reshape_reads_the_source_buffer_in_flat_order() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let view = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let reshaped = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(reshaped)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(view)), view_ty, temp(reshaped));
    // The multidim index `[[row, col]]` is one row-major flat index by the
    // time MIR reaches here, so every cell names the same element as the
    // source's linear order.
    for index in 0..8 {
        body.copy(
            cell(OUTPUT, index),
            int,
            MirOperand::Place(local_cell(view, index)),
        );
    }
    let input = [10i64, 11, 12, 13, 14, 15, 16, 17];
    assert_eq!(run(&mut types, body, &input), input);
}

#[test]
fn a_reshape_temp_read_without_a_forward_reads_the_source_buffer() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[2, 2, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[2, 2, 2]);
    let reshaped = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(reshaped)),
        local(INPUT),
        shape,
        view_ty,
    );
    for (out, index) in [0usize, 3, 4, 7].into_iter().enumerate() {
        body.copy(
            cell(OUTPUT, i64::try_from(out).unwrap()),
            int,
            MirOperand::Place(temp_cell(reshaped, i64::try_from(index).unwrap())),
        );
    }
    let input = [20i64, 21, 22, 23, 24, 25, 26, 27];
    assert_eq!(run(&mut types, body, &input)[..4], [20, 23, 24, 27]);
}

#[test]
fn a_reshape_of_a_reshape_view_reads_the_original_buffer() {
    let mut types = Types::new();
    let int = types.int();
    let rank_two = tensor_of_shape(&mut types, int, &[4, 2]);
    let rank_one = tensor_of_shape(&mut types, int, &[8]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let first = body.local(rank_two);
    let first_shape = body.int_list(shape_ty, &[4, 2]);
    let first_temp = body.temp(rank_two);
    body.reshape(
        MirPlace::temp(MirTempId(first_temp)),
        local(INPUT),
        first_shape,
        rank_two,
    );
    body.copy(
        MirPlace::local(MirLocalId(first)),
        rank_two,
        temp(first_temp),
    );
    let second = body.local(rank_one);
    let second_shape = body.int_list(shape_ty, &[8]);
    let second_temp = body.temp(rank_one);
    body.reshape(
        MirPlace::temp(MirTempId(second_temp)),
        local(first),
        second_shape,
        rank_one,
    );
    body.copy(
        MirPlace::local(MirLocalId(second)),
        rank_one,
        temp(second_temp),
    );
    body.copy(
        cell(OUTPUT, 0),
        int,
        MirOperand::Place(local_cell(second, 5)),
    );
    let input = [30i64, 31, 32, 33, 34, 35, 36, 37];
    assert_eq!(run(&mut types, body, &input)[0], 35);
}

fn refusal(types: &mut Types, body: Body, form: &str) {
    let error =
        lower_kernel(types, types.int(), types.int(), body).expect_err("the reshape is refused");
    let radix_kir_lower::LowerError::Unsupported { form: reason, .. } = &error else {
        panic!("a reshape refusal is Unsupported: {error:?}");
    };
    assert!(reason.contains(form), "refusal names the form: {reason}");
}

#[test]
fn a_reshape_that_changes_the_element_count_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[3, 3]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[3, 3]);
    let reshaped = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(reshaped)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(cell(OUTPUT, 0), int, temp(reshaped));
    refusal(&mut types, body, "cannot prove");
}

#[test]
fn a_reshape_that_changes_the_element_type_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let f32_ty = types.table.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let view_ty = tensor_of_shape(&mut types, f32_ty, &[8]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[8]);
    let reshaped = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(reshaped)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(cell(OUTPUT, 0), int, temp(reshaped));
    refusal(&mut types, body, "changes the element type");
}

#[test]
fn a_reshape_with_a_different_literal_shape_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[2, 4]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    refusal(&mut types, body, "shape operand");
}

#[test]
fn a_reshape_with_a_rewritten_shape_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[4, 2]);
    let MirOperand::Temp(shape_id) = shape else {
        unreachable!()
    };
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        MirOperand::Temp(shape_id),
        view_ty,
    );
    body.copy(
        temp_cell(shape_id.0, 0),
        int,
        MirOperand::Constant(radix_mir::MirConstant::Int(2)),
    );
    refusal(&mut types, body, "shape operand");
}

#[test]
fn a_view_cannot_be_rebound_to_another_view() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let first = body.local(view_ty);
    let second = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(first)), view_ty, temp(result));
    let shape2 = body.int_list(shape_ty, &[4, 2]);
    let result2 = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result2)),
        local(OUTPUT),
        shape2,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(second)), view_ty, temp(result2));
    body.copy(MirPlace::local(MirLocalId(first)), view_ty, local(second));
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_conditional_view_rebinding_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let first = body.local(view_ty);
    let second = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(first)), view_ty, temp(result));
    let shape2 = body.int_list(shape_ty, &[4, 2]);
    let result2 = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result2)),
        local(OUTPUT),
        shape2,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(second)), view_ty, temp(result2));
    let condition = body.temp(types.flag());
    body.binary(
        MirPlace::temp(MirTempId(condition)),
        types.flag(),
        radix_mir::MirBinOp::Eq,
        cell_operand(INPUT, 0),
        MirOperand::Constant(radix_mir::MirConstant::Int(0)),
    );
    let start = body.statements.len();
    body.copy(MirPlace::local(MirLocalId(first)), view_ty, local(second));
    let end = body.statements.len();
    body.copy(
        cell(OUTPUT, 0),
        int,
        MirOperand::Place(local_cell(first, 0)),
    );
    body.conditional = Some((start, end, temp(condition)));
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_runtime_shape_operand_is_refused() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.local(shape_ty);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        local(shape),
        view_ty,
    );
    refusal(&mut types, body, "shape operand");
}

#[test]
fn a_reshape_cannot_rebind_a_view_directly() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let view = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(view)), view_ty, temp(result));
    let other_shape = body.int_list(shape_ty, &[4, 2]);
    body.reshape(
        MirPlace::local(MirLocalId(view)),
        local(OUTPUT),
        other_shape,
        view_ty,
    );
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_view_cannot_overwrite_a_private_tensor() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let private = body.local(view_ty);
    body.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(private)),
            aggregate: MirAggregate {
                ty: mir(view_ty),
                kind: MirAggregateKind::Tensor,
                fields: MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    });
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(private)), view_ty, temp(result));
    refusal(&mut types, body, "assigned over an existing tensor");
}

#[test]
fn a_tensor_constructor_cannot_overwrite_a_view() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let view = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(view)), view_ty, temp(result));
    body.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(view)),
            aggregate: MirAggregate {
                ty: mir(view_ty),
                kind: MirAggregateKind::Tensor,
                fields: MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    });
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_tensor_fill_cannot_overwrite_a_view() {
    use radix_mir::{
        MirCollectionOp, MirIntrinsic, MirRuntimeCall, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let view = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(view)), view_ty, temp(result));
    let seed = body.temp(view_ty);
    body.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(seed)),
            aggregate: radix_mir::MirAggregate {
                ty: mir(view_ty),
                kind: radix_mir::MirAggregateKind::Tensor,
                fields: radix_mir::MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    });
    body.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(view))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                args: vec![
                    temp(seed),
                    MirOperand::Constant(radix_mir::MirConstant::Int(0)),
                ],
                return_ty: mir(view_ty),
            },
        },
        span: Default::default(),
    });
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_view_cannot_overwrite_a_kernel_buffer_binding() {
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[8]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[8]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(OUTPUT)), view_ty, temp(result));
    refusal(&mut types, body, "assigned over an existing tensor");
}

#[test]
fn tensor_from_flat_cannot_overwrite_a_view() {
    use radix_mir::{
        MirCollectionOp, MirIntrinsic, MirRuntimeCall, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let view = body.local(view_ty);
    let shape = body.int_list(shape_ty, &[4, 2]);
    let result = body.temp(view_ty);
    body.reshape(
        MirPlace::temp(MirTempId(result)),
        local(INPUT),
        shape,
        view_ty,
    );
    body.copy(MirPlace::local(MirLocalId(view)), view_ty, temp(result));
    let seed = body.temp(view_ty);
    body.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(seed)),
            aggregate: radix_mir::MirAggregate {
                ty: mir(view_ty),
                kind: radix_mir::MirAggregateKind::Tensor,
                fields: radix_mir::MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    });
    let values = body.int_list(shape_ty, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let new_shape = body.int_list(shape_ty, &[4, 2]);
    body.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(view))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![temp(seed), values, new_shape],
                return_ty: mir(view_ty),
            },
        },
        span: Default::default(),
    });
    refusal(&mut types, body, "assigned over a reshape view");
}

#[test]
fn a_reshape_cannot_overwrite_an_unmaterialized_tensor() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let int = types.int();
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let destination = body.temp(view_ty);
    body.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(destination)),
            aggregate: MirAggregate {
                ty: mir(view_ty),
                kind: MirAggregateKind::Tensor,
                fields: MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    });
    let shape = body.int_list(shape_ty, &[4, 2]);
    body.reshape(
        MirPlace::temp(MirTempId(destination)),
        local(INPUT),
        shape,
        view_ty,
    );
    refusal(&mut types, body, "assigned over an existing tensor");
}

#[test]
fn permute_alias_reads_in_logical_order_and_composes() {
    let mut types = Types::new();
    let int = types.int();
    let source_ty = tensor_of_shape(&mut types, int, &[2, 4]);
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let shape_ty = types.table.array(int);
    let mut body = Body::new();
    let shape = body.int_list(shape_ty, &[2, 4]);
    let source = body.temp(source_ty);
    body.reshape(
        MirPlace::temp(MirTempId(source)),
        local(INPUT),
        shape,
        source_ty,
    );
    let source_local = body.local(source_ty);
    body.copy(
        MirPlace::local(MirLocalId(source_local)),
        source_ty,
        temp(source),
    );
    let view = body.temp(view_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        local(source_local),
        view_ty,
        &[1, 0],
    );
    let forward = body.local(view_ty);
    body.copy(MirPlace::local(MirLocalId(forward)), view_ty, temp(view));
    let restored = body.temp(source_ty);
    body.permute(
        MirPlace::temp(MirTempId(restored)),
        local(forward),
        source_ty,
        &[1, 0],
    );
    for i in 0..4 {
        body.copy(
            cell(OUTPUT, i),
            int,
            MirOperand::Place(local_cell(forward, i)),
        );
        body.copy(
            cell(OUTPUT, i + 4),
            int,
            MirOperand::Place(temp_cell(restored, i + 4)),
        );
    }
    assert_eq!(
        run(&mut types, body, &[10, 11, 12, 13, 14, 15, 16, 17]),
        [10, 14, 11, 15, 14, 15, 16, 17]
    );
}

#[test]
fn permute_checks_logical_bounds_before_mapping() {
    for index in [-1, 8] {
        let mut types = Types::new();
        let int = types.int();
        let source_ty = tensor_of_shape(&mut types, int, &[2, 4]);
        let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
        let mut body = Body::new();
        let view = body.temp(view_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            local(INPUT),
            view_ty,
            &[1, 0],
        );
        body.copy(
            cell(OUTPUT, 0),
            int,
            MirOperand::Place(temp_cell(view, index)),
        );
        let program = lower_kernel_on(
            &mut types,
            source_ty,
            8,
            int,
            int,
            body,
            &radix_kir::Target::cranelift(),
        )
        .unwrap();
        let result = run_program(&program, ScalarType::I64, &[0; 8], ScalarType::I64);
        assert!(
            matches!(
                result.fault,
                Some(radix_kir_oracle::FaultKind::Explicit {
                    code: radix_kir::FAULT_FATAL_BOUNDS,
                    ..
                })
            ),
            "{index}: {result:?}"
        );
    }
}

#[test]
fn permute_refuses_writes_and_reshape_of_strided_view() {
    for reshape in [false, true] {
        let mut types = Types::new();
        let int = types.int();
        let source_ty = tensor_of_shape(&mut types, int, &[2, 4]);
        let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
        let shape_ty = types.table.array(int);
        let mut body = Body::new();
        let shape = body.int_list(shape_ty, &[2, 4]);
        let source = body.temp(source_ty);
        body.reshape(
            MirPlace::temp(MirTempId(source)),
            local(INPUT),
            shape,
            source_ty,
        );
        let source_local = body.local(source_ty);
        body.copy(
            MirPlace::local(MirLocalId(source_local)),
            source_ty,
            temp(source),
        );
        let view = body.temp(view_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            local(source_local),
            view_ty,
            &[1, 0],
        );
        let view_local = body.local(view_ty);
        body.copy(MirPlace::local(MirLocalId(view_local)), view_ty, temp(view));
        if reshape {
            let shape = body.int_list(shape_ty, &[2, 4]);
            let result = body.temp(source_ty);
            body.reshape(
                MirPlace::temp(MirTempId(result)),
                local(view_local),
                shape,
                source_ty,
            );
        } else {
            body.copy(
                local_cell(view_local, 0),
                int,
                radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(3)),
            );
        }
        refusal(
            &mut types,
            body,
            if reshape {
                "reshape of a strided view"
            } else {
                "store through a permute view"
            },
        );
    }
}

#[test]
fn permute_rank_three_reads_parameter_without_a_copy() {
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let mut types = Types::new();
        let int = types.int();
        let source_ty = tensor_of_shape(&mut types, int, &[2, 2, 2]);
        let mut body = Body::new();
        let view = body.temp(source_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            local(INPUT),
            source_ty,
            &[2, 0, 1],
        );
        for i in 0..8 {
            body.copy(cell(OUTPUT, i), int, MirOperand::Place(temp_cell(view, i)));
        }
        let program = lower_kernel_on(&mut types, source_ty, 8, int, int, body, &target).unwrap();
        assert_eq!(program.stages.len(), 1);
        assert!(program.scratch.is_empty());
        assert!(program.stages[0].kernel().unwrap().private.is_empty());
        radix_kir::validate::validate(&program, &target).unwrap();
        let result = run_program(
            &program,
            ScalarType::I64,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out, [0, 2, 4, 6, 1, 3, 5, 7]);
    }
}

#[test]
fn permute_dynamic_index_maps_after_logical_bounds_check() {
    for target in [radix_kir::Target::cranelift(), radix_kir::Target::metal()] {
        let mut types = Types::new();
        let int = types.int();
        let source_ty = tensor_of_shape(&mut types, int, &[2, 4]);
        let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
        let mut body = Body::new();
        let view = body.temp(view_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            local(INPUT),
            view_ty,
            &[1, 0],
        );
        let indexed = MirPlace {
            base: MirPlaceBase::Temp(MirTempId(view)),
            projections: vec![MirProjection::Index(cell_operand(INPUT, 0))],
        };
        body.copy(cell(OUTPUT, 0), int, MirOperand::Place(indexed));
        let program = lower_kernel_on(&mut types, source_ty, 8, int, int, body, &target).unwrap();
        radix_kir::validate::validate(&program, &target).unwrap();
        let result = run_program(
            &program,
            ScalarType::I64,
            &[5, 11, 12, 13, 14, 15, 16, 17],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0], 16);
    }
}

#[test]
fn permute_loop_read_stays_scalar() {
    for target in [radix_kir::Target::cranelift(), radix_kir::Target::metal()] {
        for strided in [false, true] {
            let mut types = Types::new();
            let int = types.int();
            let cell_ty = types.sized(radix_types::NumericWidth::I32);
            let source_ty = tensor_of_shape(&mut types, cell_ty, &[2, 4]);
            let view_ty = tensor_of_shape(&mut types, cell_ty, &[4, 2]);
            let mut body = Body::new();
            let view = body.temp(view_ty);
            if strided {
                body.permute(
                    MirPlace::temp(MirTempId(view)),
                    local(INPUT),
                    view_ty,
                    &[1, 0],
                );
            }
            let counter = body.local(int);
            body.copy(
                MirPlace::local(MirLocalId(counter)),
                int,
                common::mir_kernel::int(0),
            );
            let header = body.statements.len();
            let condition = body.temp(types.flag());
            body.binary(
                MirPlace::temp(MirTempId(condition)),
                types.flag(),
                radix_mir::MirBinOp::Lt,
                local(counter),
                common::mir_kernel::int(8),
            );
            let loop_body = body.statements.len();
            let index = MirOperand::Place(MirPlace {
                base: if strided {
                    MirPlaceBase::Temp(MirTempId(view))
                } else {
                    MirPlaceBase::Local(MirLocalId(INPUT))
                },
                projections: vec![MirProjection::ProvenIndex(local(counter))],
            });
            body.copy(
                MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
                    projections: vec![MirProjection::ProvenIndex(local(counter))],
                },
                int,
                index,
            );
            let next = body.temp(int);
            body.binary(
                MirPlace::temp(MirTempId(next)),
                int,
                radix_mir::MirBinOp::Add,
                local(counter),
                common::mir_kernel::int(1),
            );
            body.copy(MirPlace::local(MirLocalId(counter)), int, temp(next));
            let end = body.statements.len();
            body.counted_loop = Some((header, loop_body, end, temp(condition)));
            let program =
                lower_kernel_on(&mut types, source_ty, 8, cell_ty, int, body, &target).unwrap();
            radix_kir::validate::validate(&program, &target).unwrap();
            let text = format!("{program:?}");
            assert_eq!(
                text.contains("width: W4"),
                !strided,
                "unit reads vectorize and strided reads stay scalar: {text}"
            );
            let result = run_program(
                &program,
                ScalarType::I32,
                &[10, 11, 12, 13, 14, 15, 16, 17],
                ScalarType::I64,
            );
            assert_eq!(result.fault, None);
            assert_eq!(
                result.out,
                if strided {
                    [10, 14, 11, 15, 12, 16, 13, 17]
                } else {
                    [10, 11, 12, 13, 14, 15, 16, 17]
                }
            );
        }
    }
}

#[test]
fn permute_refuses_rebinding_a_view() {
    let mut types = Types::new();
    let int = types.int();
    let source_ty = tensor_of_shape(&mut types, int, &[2, 4]);
    let view_ty = tensor_of_shape(&mut types, int, &[4, 2]);
    let mut body = Body::new();
    let view = body.temp(view_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        local(INPUT),
        view_ty,
        &[1, 0],
    );
    body.permute(
        MirPlace::temp(MirTempId(view)),
        local(INPUT),
        view_ty,
        &[1, 0],
    );
    let error = lower_kernel_on(
        &mut types,
        source_ty,
        8,
        int,
        int,
        body,
        &radix_kir::Target::cranelift(),
    )
    .expect_err("rebinding is refused");
    assert!(
        matches!(error, radix_kir_lower::LowerError::Unsupported { ref form, .. } if form.contains("assigned over a permute view")),
        "{error:?}"
    );
}

#[test]
fn permute_projected_dense_source_reads_zero_and_nonzero_offsets() {
    for index in [0, 1] {
        let mut types = Types::new();
        let int_ty = types.int();
        let source_ty = tensor_of_shape(&mut types, int_ty, &[2, 2, 2]);
        let result_ty = tensor_of_shape(&mut types, int_ty, &[2, 2]);
        let mut body = Body::new();
        let view = body.temp(result_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            MirOperand::Place(cell(INPUT, index)),
            result_ty,
            &[1, 0],
        );
        for i in 0..4 {
            body.copy(
                cell(OUTPUT, i),
                int_ty,
                MirOperand::Place(temp_cell(view, i)),
            );
        }
        let program = lower_kernel_on(
            &mut types,
            source_ty,
            4,
            int_ty,
            int_ty,
            body,
            &radix_kir::Target::cranelift(),
        )
        .unwrap();
        assert_eq!(program.stages.len(), 1);
        assert!(program.scratch.is_empty());
        let result = run_program(
            &program,
            ScalarType::I64,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        let base = index * 4;
        assert_eq!(&result.out[..4], &[base, base + 2, base + 1, base + 3]);
    }
}

#[test]
fn permute_projected_source_rejects_invalid_indices_and_strided_projection() {
    for index in [-1, 2] {
        let mut types = Types::new();
        let int_ty = types.int();
        let source_ty = tensor_of_shape(&mut types, int_ty, &[2, 2, 2]);
        let result_ty = tensor_of_shape(&mut types, int_ty, &[2, 2]);
        let mut body = Body::new();
        let view = body.temp(result_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            MirOperand::Place(cell(INPUT, index)),
            result_ty,
            &[1, 0],
        );
        let error = lower_kernel_on(
            &mut types,
            source_ty,
            4,
            int_ty,
            int_ty,
            body,
            &radix_kir::Target::cranelift(),
        )
        .unwrap_err();
        assert!(
            format!("{error:?}").contains("invalid leading index"),
            "{error:?}"
        );
    }
    let mut types = Types::new();
    let int_ty = types.int();
    let source_ty = tensor_of_shape(&mut types, int_ty, &[2, 2, 2]);
    let result_ty = tensor_of_shape(&mut types, int_ty, &[2, 2]);
    let mut body = Body::new();
    let view = body.temp(source_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        local(INPUT),
        source_ty,
        &[2, 0, 1],
    );
    let result = body.temp(result_ty);
    body.permute(
        MirPlace::temp(MirTempId(result)),
        MirOperand::Place(temp_cell(view, 0)),
        result_ty,
        &[1, 0],
    );
    let error = lower_kernel_on(
        &mut types,
        source_ty,
        4,
        int_ty,
        int_ty,
        body,
        &radix_kir::Target::cranelift(),
    )
    .unwrap_err();
    assert!(
        format!("{error:?}").contains("projection over a strided view"),
        "{error:?}"
    );
}

#[test]
fn permute_projected_source_rejects_offset_overflow() {
    let mut types = Types::new();
    let int_ty = types.int();
    let source_ty = tensor_of_shape(&mut types, int_ty, &[3, 4_294_967_296, 4_294_967_295]);
    let result_ty = tensor_of_shape(&mut types, int_ty, &[4_294_967_295, 4_294_967_296]);
    let mut body = Body::new();
    let view = body.temp(result_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        MirOperand::Place(cell(INPUT, 2)),
        result_ty,
        &[1, 0],
    );
    let error = lower_kernel_on(
        &mut types,
        source_ty,
        4,
        int_ty,
        int_ty,
        body,
        &radix_kir::Target::cranelift(),
    )
    .unwrap_err();
    assert!(
        format!("{error:?}").contains("unrepresentable strides"),
        "{error:?}"
    );
}

#[test]
fn permute_projected_loop_stays_scalar_and_checks_logical_bounds() {
    for target in [radix_kir::Target::cranelift(), radix_kir::Target::metal()] {
        let mut types = Types::new();
        let int_ty = types.int();
        let elem = types.sized(radix_types::NumericWidth::I32);
        let source_ty = tensor_of_shape(&mut types, elem, &[2, 2, 2]);
        let view_ty = tensor_of_shape(&mut types, elem, &[2, 2]);
        let mut body = Body::new();
        let view = body.temp(view_ty);
        body.permute(
            MirPlace::temp(MirTempId(view)),
            MirOperand::Place(cell(INPUT, 1)),
            view_ty,
            &[1, 0],
        );
        let counter = body.local(int_ty);
        body.copy(MirPlace::local(MirLocalId(counter)), int_ty, int(0));
        let header = body.statements.len();
        let condition = body.temp(types.flag());
        body.binary(
            MirPlace::temp(MirTempId(condition)),
            types.flag(),
            radix_mir::MirBinOp::Lt,
            local(counter),
            int(4),
        );
        let loop_body = body.statements.len();
        let indexed = MirPlace {
            base: MirPlaceBase::Temp(MirTempId(view)),
            projections: vec![MirProjection::ProvenIndex(local(counter))],
        };
        body.copy(
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
                projections: vec![MirProjection::ProvenIndex(local(counter))],
            },
            int_ty,
            MirOperand::Place(indexed),
        );
        let next = body.temp(int_ty);
        body.binary(
            MirPlace::temp(MirTempId(next)),
            int_ty,
            radix_mir::MirBinOp::Add,
            local(counter),
            int(1),
        );
        body.copy(MirPlace::local(MirLocalId(counter)), int_ty, temp(next));
        let end = body.statements.len();
        body.counted_loop = Some((header, loop_body, end, temp(condition)));
        let program =
            lower_kernel_on(&mut types, source_ty, 8, elem, int_ty, body, &target).unwrap();
        assert!(!format!("{program:?}").contains("width: W4"));
        let result = run_program(
            &program,
            ScalarType::I32,
            &(0..8).collect::<Vec<_>>(),
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out, [4, 6, 5, 7, 0, 0, 0, 0]);
    }
    let mut types = Types::new();
    let int_ty = types.int();
    let source_ty = tensor_of_shape(&mut types, int_ty, &[2, 2, 2]);
    let view_ty = tensor_of_shape(&mut types, int_ty, &[2, 2]);
    let mut body = Body::new();
    let view = body.temp(view_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        MirOperand::Place(cell(INPUT, 0)),
        view_ty,
        &[1, 0],
    );
    body.copy(
        cell(OUTPUT, 0),
        int_ty,
        MirOperand::Place(temp_cell(view, 4)),
    );
    let program = lower_kernel_on(
        &mut types,
        source_ty,
        8,
        int_ty,
        int_ty,
        body,
        &radix_kir::Target::cranelift(),
    )
    .unwrap();
    let result = run_program(&program, ScalarType::I64, &[0; 8], ScalarType::I64);
    assert!(matches!(
        result.fault,
        Some(radix_kir_oracle::FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_BOUNDS,
            ..
        })
    ));
}

#[test]
fn permute_projected_view_composes_and_refuses_dynamic_projection() {
    let mut types = Types::new();
    let int_ty = types.int();
    let source_ty = tensor_of_shape(&mut types, int_ty, &[2, 2, 2]);
    let result_ty = tensor_of_shape(&mut types, int_ty, &[2, 2]);
    let mut body = Body::new();
    let view = body.temp(result_ty);
    body.permute(
        MirPlace::temp(MirTempId(view)),
        MirOperand::Place(cell(INPUT, 1)),
        result_ty,
        &[1, 0],
    );
    let restored = body.temp(result_ty);
    body.permute(
        MirPlace::temp(MirTempId(restored)),
        temp(view),
        result_ty,
        &[1, 0],
    );
    for i in 0..4 {
        body.copy(
            cell(OUTPUT, i),
            int_ty,
            MirOperand::Place(temp_cell(restored, i)),
        );
    }
    let program = lower_kernel_on(
        &mut types,
        source_ty,
        8,
        int_ty,
        int_ty,
        body,
        &radix_kir::Target::cranelift(),
    )
    .unwrap();
    let result = run_program(
        &program,
        ScalarType::I64,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        ScalarType::I64,
    );
    assert_eq!(result.fault, None);
    assert_eq!(&result.out[..4], &[4, 5, 6, 7]);

    let mut body = Body::new();
    let view = body.temp(result_ty);
    let dynamic = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![MirProjection::Index(cell_operand(INPUT, 0))],
    };
    body.permute(
        MirPlace::temp(MirTempId(view)),
        MirOperand::Place(dynamic),
        result_ty,
        &[1, 0],
    );
    let error = lower_kernel_on(
        &mut types,
        source_ty,
        8,
        int_ty,
        int_ty,
        body,
        &radix_kir::Target::cranelift(),
    )
    .unwrap_err();
    assert!(
        format!("{error:?}").contains("projected or unnamed tensor"),
        "{error:?}"
    );
}
