use super::*;
use radix_mir::{MirBinOp, MirCallee, MirTemp};

// Construct a real caller and scalar helper from the LUT MIR fixture. The caller
// reads its own table, calls the helper twice, and calls it through a wrapper.
fn fixture(
    mutable: bool,
    distinct: bool,
    signed_zero: bool,
) -> (Types, MirFunction, MirKernelSignature, Vec<MirFunction>) {
    let (types, mut caller, signature) =
        build_lut_list_f32_kernel(&[if signed_zero { 0.0 } else { 1.0 }, 2.0, 3.0, 4.0], true);
    let f32_ty = signature.output.element_ty;
    let u32_ty = signature.input.element_ty;
    let mut helper = caller.clone();
    helper.id = MirFunctionId(1);
    helper.params = vec![mir_param(INPUT, u32_ty.semantic_id())];
    helper.return_ty = f32_ty;
    let stmts = &mut helper.blocks[0].statements;
    let store = stmts.pop().unwrap();
    let MirStatementKind::Assign {
        value: MirValue {
            kind: MirValueKind::Operand(result),
            ..
        },
        ..
    } = store.kind
    else {
        panic!("store")
    };
    let index_load = stmts.len() - 2;
    let MirStatementKind::Assign { value, .. } = &mut stmts[index_load].kind else {
        panic!("index")
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(INPUT))));
    let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Operand(MirOperand::Place(place)),
                ..
            },
        ..
    } = &mut stmts[index_load + 1].kind
    else {
        panic!("lookup")
    };
    let MirProjection::Index(index) = &place.projections[0] else {
        panic!("projection")
    };
    place.projections[0] = MirProjection::ProvenIndex(index.clone());
    helper.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(result.clone()));
    if distinct || signed_zero {
        let MirStatementKind::Assign { value, .. } = &mut helper.blocks[0].statements[0].kind
        else {
            panic!("literal")
        };
        value.kind =
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(if signed_zero {
                -0.0
            } else {
                9.0
            })));
    }
    let mut wrapper = helper.clone();
    wrapper.id = MirFunctionId(2);
    wrapper.locals.clear();
    wrapper.blocks[0].statements = vec![stmt(MirStatementKind::Call {
        destination: Some(match result.clone() {
            MirOperand::Temp(t) => MirPlace::temp(t),
            _ => panic!("temp"),
        }),
        callee: MirCallee::Function(helper.id),
        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(INPUT)))],
    })];
    if mutable {
        caller
            .locals
            .iter_mut()
            .find(|l| l.id == MirLocalId(LUT))
            .unwrap()
            .mutable = true;
    }
    let stmts = &mut caller.blocks[0].statements;
    let store = stmts.pop().unwrap();
    let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Operand(original),
                ..
            },
        ..
    } = &store.kind
    else {
        panic!("store")
    };
    let mut sum = original.clone();
    // Read a valid but dynamic code from the input for all helper calls.
    let index_stmt = &stmts[stmts.len() - 2];
    let MirStatementKind::Assign {
        place: MirPlace {
            base: MirPlaceBase::Temp(index),
            ..
        },
        ..
    } = &index_stmt.kind
    else {
        panic!("index")
    };
    let index = *index;
    if mutable {
        // Mutating the caller's table must not alter the helper's constant.
        stmts.push(stmt(MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(LUT)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(999),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(99.0))),
                ty: f32_ty,
                span: Span::default(),
            },
        }));
    }
    for id in [1, 1, 2] {
        let out = MirTempId(caller.temps.len() as u32);
        caller.temps.push(MirTemp {
            id: out,
            ty: f32_ty,
            span: Span::default(),
        });
        stmts.push(stmt(MirStatementKind::Call {
            destination: Some(MirPlace::temp(out)),
            callee: MirCallee::Function(MirFunctionId(id)),
            args: vec![MirOperand::Temp(index)],
        }));
        let next = MirTempId(caller.temps.len() as u32);
        caller.temps.push(MirTemp {
            id: next,
            ty: f32_ty,
            span: Span::default(),
        });
        stmts.push(stmt(MirStatementKind::Assign {
            place: MirPlace::temp(next),
            value: MirValue {
                id: MirValueId(1000 + next.0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: sum,
                    rhs: MirOperand::Temp(out),
                },
                ty: f32_ty,
                span: Span::default(),
            },
        }));
        sum = MirOperand::Temp(next);
    }
    let mut store = store;
    let MirStatementKind::Assign { value, .. } = &mut store.kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Operand(sum);
    stmts.push(store);
    (types, caller, signature, vec![helper, wrapper])
}

#[test]
fn identical_inline_luts_share_storage_and_distinct_or_mutable_do_not() {
    for (mutable, distinct, expected_arrays) in
        [(false, false, 1), (false, true, 2), (true, false, 2)]
    {
        let (types, caller, signature, functions) = fixture(mutable, distinct, false);
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_program(&types, &caller, &signature, &functions, &target);
            radix_kir::validate(&program, &target).expect("valid KIR");
            let arrays = &program.stages[0].kernel().unwrap().private;
            assert_eq!(
                arrays.len(),
                expected_arrays,
                "{mutable} {distinct}: {arrays:?}"
            );
            if target == Target::metal() || target == Target::nvptx_sm80() {
                assert_eq!(
                    arrays.iter().filter(|a| a.init.is_some()).count(),
                    if distinct { 2 } else { 1 }
                );
            } else {
                let indices: Vec<u32> = (0..LANES).map(|i| (i % 4) as u32).collect();
                let bytes: Vec<u8> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
                let (status, out) = run_clif_lane(&program, &bytes, LANES as usize);
                assert_eq!(status, STATUS_OK);
                for (i, chunk) in out.chunks_exact(4).enumerate() {
                    let base = (indices[i] + 1) as f32;
                    let helper = if distinct && indices[i] == 0 {
                        9.0
                    } else {
                        base
                    };
                    assert_eq!(
                        f32::from_le_bytes(chunk.try_into().unwrap()),
                        base + 3.0 * helper
                    );
                }
            }
        }
    }
}

#[test]
fn signed_zero_luts_remain_distinct() {
    let (types, caller, signature, functions) = fixture(false, false, true);
    let target = Target::cranelift();
    let program = lower_program(&types, &caller, &signature, &functions, &target);
    radix_kir::validate(&program, &target).expect("valid KIR");
    let arrays = &program.stages[0].kernel().unwrap().private;
    assert_eq!(arrays.len(), 2);
    let values: Vec<_> = arrays
        .iter()
        .map(|a| match a.init.as_ref().unwrap()[0] {
            radix_kir::ir::Constant::Float { value, .. } => value.to_bits(),
            _ => panic!("float LUT"),
        })
        .collect();
    assert_eq!(values, [0.0f64.to_bits(), (-0.0f64).to_bits()]);
}

#[test]
fn same_body_independent_tables_share_storage() {
    let (types, mut caller, signature) = build_lut_list_f32_kernel(&[1.0, 2.0, 3.0, 4.0], true);
    let lut = caller
        .locals
        .iter()
        .find(|l| l.id == MirLocalId(LUT))
        .unwrap()
        .clone();
    let second_local = MirLocalId(10);
    caller.locals.push(MirLocal {
        id: second_local,
        ..lut
    });
    let statements = &mut caller.blocks[0].statements;
    let construct_index = statements
        .iter()
        .position(|s| matches!(s.kind, MirStatementKind::Construct { .. }))
        .unwrap();
    let mut construct = statements[construct_index].clone();
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &mut construct.kind
    else {
        unreachable!()
    };
    let second_array = MirTempId(caller.temps.len() as u32);
    caller.temps.push(MirTemp {
        id: second_array,
        ty: aggregate.ty,
        span: Span::default(),
    });
    *destination = MirPlace::temp(second_array);
    let mut assign = statements[construct_index + 1].clone();
    let MirStatementKind::Assign { place, value } = &mut assign.kind else {
        panic!("assignment")
    };
    *place = MirPlace::local(second_local);
    value.id = MirValueId(1100);
    value.kind = MirValueKind::Operand(MirOperand::Temp(second_array));
    // After the first lookup, read the second array at the same input index.
    let mut lookup = statements[statements.len() - 2].clone();
    let second_value = MirTempId(caller.temps.len() as u32);
    caller.temps.push(MirTemp {
        id: second_value,
        ty: signature.output.element_ty,
        span: Span::default(),
    });
    let MirStatementKind::Assign { place, value } = &mut lookup.kind else {
        panic!("lookup")
    };
    *place = MirPlace::temp(second_value);
    value.id = MirValueId(1101);
    let MirValueKind::Operand(MirOperand::Place(source)) = &mut value.kind else {
        panic!("source")
    };
    source.base = MirPlaceBase::Local(second_local);
    let store = statements.pop().unwrap();
    statements.extend([construct, assign, lookup]);
    let mut store = store;
    let MirStatementKind::Assign { value, .. } = &mut store.kind else {
        panic!("store")
    };
    let MirValueKind::Operand(first_value) = &value.kind else {
        panic!("value")
    };
    value.kind = MirValueKind::Binary {
        op: MirBinOp::Add,
        lhs: first_value.clone(),
        rhs: MirOperand::Temp(second_value),
    };
    statements.push(store);
    let target = Target::cranelift();
    let program = lower_program(&types, &caller, &signature, &[], &target);
    radix_kir::validate(&program, &target).expect("valid KIR");
    assert_eq!(program.stages[0].kernel().unwrap().private.len(), 1);
    let input: Vec<u8> = (0..LANES)
        .flat_map(|i| ((i % 4) as u32).to_le_bytes())
        .collect();
    let (status, out) = run_clif_lane(&program, &input, LANES as usize);
    assert_eq!(status, STATUS_OK);
    for (i, chunk) in out.chunks_exact(4).enumerate() {
        assert_eq!(
            f32::from_le_bytes(chunk.try_into().unwrap()),
            2.0 * ((i % 4 + 1) as f32)
        );
    }
}

#[test]
fn identical_values_with_distinct_element_types_remain_distinct() {
    let (mut types, mut caller, signature, mut functions) = fixture(false, false, false);
    let f32_ty = signature.output.element_ty;
    let f64_ty = mir(types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F64));
    let cap = types.table.intern_index(IndexExpr::Literal(4));
    let f64_list = mir(types.table.bounded_array(f64_ty.semantic_id(), cap));
    let mut helper = functions[0].clone();
    helper.id = MirFunctionId(3);
    helper.return_ty = f64_ty;
    for local in &mut helper.locals {
        if local.id == MirLocalId(LUT) {
            local.ty = f64_list;
        }
    }
    for temp in &mut helper.temps {
        if temp.ty == f32_ty {
            temp.ty = f64_ty;
        } else if temp.ty == functions[0].locals[0].ty {
            temp.ty = f64_list;
        }
    }
    for statement in &mut helper.blocks[0].statements {
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => {
                if value.ty == f32_ty {
                    value.ty = f64_ty;
                } else if value.ty == functions[0].locals[0].ty {
                    value.ty = f64_list;
                }
            }
            MirStatementKind::Construct { aggregate, .. } => aggregate.ty = f64_list,
            _ => {}
        }
    }
    let dest = MirTempId(caller.temps.len() as u32);
    caller.temps.push(MirTemp {
        id: dest,
        ty: f64_ty,
        span: Span::default(),
    });
    let statements = &mut caller.blocks[0].statements;
    let index = statements
        .iter()
        .find_map(|s| match &s.kind {
            MirStatementKind::Call { args, .. } => Some(args[0].clone()),
            _ => None,
        })
        .unwrap();
    statements.insert(
        statements.len() - 1,
        stmt(MirStatementKind::Call {
            destination: Some(MirPlace::temp(dest)),
            callee: MirCallee::Function(helper.id),
            args: vec![index],
        }),
    );
    functions.push(helper);
    let target = Target::cranelift();
    let program = lower_program(&types, &caller, &signature, &functions, &target);
    radix_kir::validate(&program, &target).expect("valid KIR");
    let arrays = &program.stages[0].kernel().unwrap().private;
    assert_eq!(arrays.len(), 2);
    assert_ne!(arrays[0].elem, arrays[1].elem);
}

#[test]
fn first_allocation_in_nested_helper_is_reused_by_caller() {
    let (_, _, _, functions) = fixture(false, false, false);
    let (types, mut caller, signature) = build_lut_list_f32_kernel(&[1.0, 2.0, 3.0, 4.0], true);
    let statements = &mut caller.blocks[0].statements;
    let mut tail = statements.split_off(statements.len() - 3).into_iter();
    let index_load = tail.next().unwrap();
    let MirStatementKind::Assign {
        place: MirPlace {
            base: MirPlaceBase::Temp(index),
            ..
        },
        ..
    } = &index_load.kind
    else {
        panic!("index")
    };
    let index = *index;
    let initializers = std::mem::take(statements);
    statements.push(index_load);
    let result = MirTempId(caller.temps.len() as u32);
    caller.temps.push(MirTemp {
        id: result,
        ty: signature.output.element_ty,
        span: Span::default(),
    });
    statements.push(stmt(MirStatementKind::Call {
        destination: Some(MirPlace::temp(result)),
        callee: MirCallee::Function(MirFunctionId(2)),
        args: vec![MirOperand::Temp(index)],
    }));
    statements.extend(initializers);
    statements.extend(tail);
    let target = Target::cranelift();
    let program = lower_program(&types, &caller, &signature, &functions, &target);
    radix_kir::validate(&program, &target).expect("valid KIR");
    assert_eq!(program.stages[0].kernel().unwrap().private.len(), 1);
    let input: Vec<u8> = (0..LANES)
        .flat_map(|i| ((i % 4) as u32).to_le_bytes())
        .collect();
    let (status, out) = run_clif_lane(&program, &input, LANES as usize);
    assert_eq!(status, STATUS_OK);
    for (i, chunk) in out.chunks_exact(4).enumerate() {
        assert_eq!(
            f32::from_le_bytes(chunk.try_into().unwrap()),
            (i % 4 + 1) as f32
        );
    }
}

#[test]
fn same_flat_values_with_different_shapes_share_storage() {
    let (mut types, mut caller, signature) = build_lut_list_f32_kernel(&[1.0, 2.0, 3.0, 4.0], true);
    let f32_ty = signature.output.element_ty;
    let list_ty = caller
        .locals
        .iter()
        .find(|l| l.id == MirLocalId(LUT))
        .unwrap()
        .ty;
    let one = types.table.intern_index(IndexExpr::Literal(1));
    let four = types.table.intern_index(IndexExpr::Literal(4));
    let shape = types.table.intern_index(IndexExpr::Tuple(vec![one, four]));
    let tensor_ty = mir(types.table.tensor_with_shape(f32_ty.semantic_id(), shape));
    let two = types.table.intern_index(IndexExpr::Literal(2));
    let shape_list_ty = mir(types.table.bounded_array(types.int(), two));
    let mut new_temp = |ty| {
        let id = MirTempId(caller.temps.len() as u32);
        caller.temps.push(MirTemp {
            id,
            ty,
            span: Span::default(),
        });
        id
    };
    let seed = new_temp(tensor_ty);
    let flat = new_temp(list_ty);
    let shape_temp = new_temp(shape_list_ty);
    let tensor = new_temp(tensor_ty);
    let second_value = new_temp(f32_ty);
    let second_local = MirLocalId(10);
    caller.locals.push(MirLocal {
        id: second_local,
        name: None,
        ty: tensor_ty,
        mutable: false,
        span: Span::default(),
    });
    let statements = &mut caller.blocks[0].statements;
    let mut store = statements.pop().unwrap();
    let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Operand(first_value),
                ..
            },
        ..
    } = &store.kind
    else {
        panic!("store")
    };
    let first_value = first_value.clone();
    let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Operand(MirOperand::Place(source)),
                ..
            },
        ..
    } = statements.last().unwrap().kind.clone()
    else {
        panic!("lookup")
    };
    let MirProjection::Index(index) = source.projections[0].clone() else {
        panic!("index")
    };
    let construct = |destination, kind, ty, items| {
        stmt(MirStatementKind::Construct {
            destination: MirPlace::temp(destination),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    statements.push(construct(seed, MirAggregateKind::Tensor, tensor_ty, vec![]));
    statements.push(construct(
        flat,
        MirAggregateKind::Array,
        list_ty,
        [1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .map(|v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(v))))
            .collect(),
    ));
    statements.push(construct(
        shape_temp,
        MirAggregateKind::Array,
        shape_list_ty,
        [1, 4]
            .into_iter()
            .map(|v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(v))))
            .collect(),
    ));
    statements.push(stmt(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(tensor)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            args: vec![
                MirOperand::Temp(seed),
                MirOperand::Temp(flat),
                MirOperand::Temp(shape_temp),
            ],
            return_ty: tensor_ty,
        },
    }));
    statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::local(second_local),
        value: MirValue {
            id: MirValueId(1200),
            kind: MirValueKind::Operand(MirOperand::Temp(tensor)),
            ty: tensor_ty,
            span: Span::default(),
        },
    }));
    statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::temp(second_value),
        value: MirValue {
            id: MirValueId(1201),
            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(second_local),
                projections: vec![
                    MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(0))),
                    MirProjection::Index(index),
                ],
            })),
            ty: f32_ty,
            span: Span::default(),
        },
    }));
    let MirStatementKind::Assign { value, .. } = &mut store.kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Binary {
        op: MirBinOp::Add,
        lhs: first_value,
        rhs: MirOperand::Temp(second_value),
    };
    statements.push(store);
    let target = Target::cranelift();
    let program = lower_program(&types, &caller, &signature, &[], &target);
    radix_kir::validate(&program, &target).expect("valid KIR");
    assert_eq!(program.stages[0].kernel().unwrap().private.len(), 1);
    let input: Vec<u8> = (0..LANES)
        .flat_map(|i| ((i % 4) as u32).to_le_bytes())
        .collect();
    let (status, out) = run_clif_lane(&program, &input, LANES as usize);
    assert_eq!(status, STATUS_OK);
    for (i, chunk) in out.chunks_exact(4).enumerate() {
        assert_eq!(
            f32::from_le_bytes(chunk.try_into().unwrap()),
            2.0 * ((i % 4 + 1) as f32)
        );
    }
}
