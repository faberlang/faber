use super::*;

#[test]
fn packed_tensor_invoked_shared_views() -> Result<(), String> {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let span = Span::default();
    let case = case_types(&mut types, 6, false, &[3, 4]);
    let reshape_ty = tensor_type(&mut types, case.element, &[1, 3, 4]);
    let slice_ty = tensor_type(&mut types, case.element, &[2, 4]);
    let bool_list_ty = radix_mir::MirType::semantic(types.array(case.boolean.semantic_id()));
    let mut b = EntryBuilder {
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: case.tensor_ty,
                mutable: false,
                span,
            })
            .collect(),
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(
        &mut b,
        &case,
        &[3, 4],
        &[],
        MirLocalId(0),
        MirLocalId(1),
        span,
    );
    let shape = b.constant_list(&[1, 3, 4], case.int_list_ty, span);
    let reshaped = b.fresh_local(reshape_ty, span);
    b.runtime_call(
        Some(reshaped),
        MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(shape)),
        ],
        reshape_ty,
        span,
    );
    let sliced = b.fresh_local(slice_ty, span);
    b.runtime_call(
        Some(sliced),
        MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(3)),
        ],
        slice_ty,
        span,
    );
    // A multidimensional selection that retains the complete inner row is legal.
    let starts = b.constant_list(&[1, 0], case.int_list_ty, span);
    let ends = b.constant_list(&[3, 4], case.int_list_ty, span);
    let steps = b.constant_list(&[1, 1], case.int_list_ty, span);
    let keeps = bool_list(&mut b, &[true, true], bool_list_ty, span);
    let inclusives = bool_list(&mut b, &[false, false], bool_list_ty, span);
    let nd = b.fresh_local(slice_ty, span);
    b.runtime_call(
        Some(nd),
        MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
        [MirLocalId(1), starts, ends, steps, keeps, inclusives]
            .into_iter()
            .map(|id| MirOperand::Place(MirPlace::local(id)))
            .collect(),
        slice_ty,
        span,
    );
    for (tensor, coords, value) in [
        (MirLocalId(1), vec![1, 0], 21),
        (reshaped, vec![0, 1, 3], 22),
        (sliced, vec![1, 2], 23),
    ] {
        let index = b.constant_list(&coords, case.int_list_ty, span);
        b.runtime_call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![
                MirOperand::Place(MirPlace::local(tensor)),
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(value)),
            ],
            case.vacuum,
            span,
        );
    }
    for (tensor, coords, expected) in [
        (reshaped, vec![0, 1, 0], 21),
        (sliced, vec![0, 0], 21),
        (nd, vec![0, 0], 21),
        (MirLocalId(1), vec![1, 3], 22),
        (sliced, vec![0, 3], 22),
        (MirLocalId(1), vec![2, 2], 23),
        (reshaped, vec![0, 2, 2], 23),
        (nd, vec![1, 2], 23),
    ] {
        let index = b.constant_list(&coords, case.int_list_ty, span);
        let read = b.fresh_local(case.element_ty, span);
        b.runtime_call(
            Some(read),
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![
                MirOperand::Place(MirPlace::local(tensor)),
                MirOperand::Place(MirPlace::local(index)),
            ],
            case.element_ty,
            span,
        );
        b.equal(
            MirOperand::Place(MirPlace::local(read)),
            expected,
            case.boolean,
            span,
        );
    }
    let program = b.finish(case.number, span);
    let validated = arm_packed_words_image(program, &mut types, &interner);
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
    ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
    let mut host = BufferHost::default();
    let outcome = run_entry_with_stats(&validated, &mut host)
        .map_err(|e| format!("interpreter entry: {e:?}"))?;
    assert!(outcome.result.is_ok(), "{:?}", outcome.result);
    assert_eq!(outcome.return_value, Some(Value::Int(0)));
    assert_eq!(status, 0);
    Ok(())
}

fn bool_list(
    b: &mut EntryBuilder,
    cells: &[bool],
    ty: radix_mir::MirType,
    span: Span,
) -> MirLocalId {
    let id = b.fresh_local(ty, span);
    b.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(id),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty,
                fields: MirAggregateFields::Ordered(
                    cells
                        .iter()
                        .map(|cell| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                *cell,
                            )))
                        })
                        .collect(),
                ),
            },
        },
        span,
    });
    id
}

fn refusal_program(index: usize, types: &mut TypeTable) -> Option<MirProgram> {
    let span = Span::default();
    let dims: &[i64] = if index == 3 { &[4] } else { &[3, 4] };
    let case = case_types(types, 6, false, dims);
    let result_dims: &[i64] = match index {
        0 => &[2, 6],
        1 => &[4, 3],
        2 => &[3, 3],
        3 => &[4],
        _ => return None,
    };
    let result_ty = tensor_type(types, case.element, result_dims);
    let bool_ty = radix_mir::MirType::semantic(types.array(case.boolean.semantic_id()));
    let mut b = EntryBuilder {
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: case.tensor_ty,
                mutable: false,
                span,
            })
            .collect(),
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(&mut b, &case, dims, &[], MirLocalId(0), MirLocalId(1), span);
    let source = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let (op, args) = match index {
        0 => {
            let shape = b.constant_list(result_dims, case.int_list_ty, span);
            (
                MirCollectionOp::TensorReshape,
                vec![source, MirOperand::Place(MirPlace::local(shape))],
            )
        }
        1 => (MirCollectionOp::TensorTranspose, vec![source]),
        2 => {
            let starts = b.constant_list(&[0, 0], case.int_list_ty, span);
            let ends = b.constant_list(&[3, 3], case.int_list_ty, span);
            let steps = b.constant_list(&[1, 1], case.int_list_ty, span);
            let keeps = bool_list(&mut b, &[true, true], bool_ty, span);
            let inclusives = bool_list(&mut b, &[false, false], bool_ty, span);
            let mut args = vec![source];
            args.extend(
                [starts, ends, steps, keeps, inclusives]
                    .into_iter()
                    .map(|id| MirOperand::Place(MirPlace::local(id))),
            );
            (MirCollectionOp::TensorSliceNd, args)
        }
        3 => (
            MirCollectionOp::TensorSlice,
            vec![
                source,
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Constant(MirConstant::Int(4)),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
        ),
        _ => return None,
    };
    let result = b.fresh_local(result_ty, span);
    b.runtime_call(
        Some(result),
        MirIntrinsic::Collection(op),
        args,
        result_ty,
        span,
    );
    Some(b.finish(case.number, span))
}

#[test]
fn packed_tensor_invoked_view_refusals() -> Result<(), String> {
    use radix_runtime_contract::trap::{TrapKind, exit_class, trap_line};
    const ENV: &str = "PACKED_VIEW_REFUSAL_CASE";
    let details = [
        "tensor reshape requires a layout-preserving view",
        "tensor transpose view is invalid",
        "tensor slice view crosses packed row padding",
        "tensor slice view crosses packed row padding",
    ];
    if let Ok(index) = std::env::var(ENV) {
        let index = index.parse().map_err(|e| format!("case index: {e}"))?;
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = refusal_program(index, &mut types).ok_or("invalid refusal case")?;
        let _validated = arm_packed_words_image(program, &mut types, &interner);
        unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
        return Err("refused view did not trap".into());
    }
    for (index, detail) in details.iter().enumerate() {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = refusal_program(index, &mut types).ok_or("invalid refusal case")?;
        let validated = arm_packed_words_image(program, &mut types, &interner);
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host)
            .map_err(|e| format!("interpreter entry: {e:?}"))?;
        let errors = outcome.result.err().ok_or("interpreter must refuse view")?;
        assert_eq!(
            errors.first().and_then(|error| error.arg("detail")),
            Some(*detail)
        );
        ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
        let name = format!(
            "{}::packed_tensor_invoked_view_refusals",
            module_path!()
                .split_once("::")
                .ok_or("invalid module path")?
                .1
        );
        let output =
            std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
                .args(["--exact", &name, "--nocapture"])
                .env(ENV, index.to_string())
                .output()
                .map_err(|e| e.to_string())?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(i32::from(exit_class(TrapKind::ProgramLogic))),
            "case {index}: {stderr}"
        );
        assert!(
            stderr.contains(&trap_line(detail)),
            "case {index}: {stderr}"
        );
    }
    Ok(())
}
