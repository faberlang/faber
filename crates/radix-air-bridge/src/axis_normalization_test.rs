use super::*;

fn normalization(types: &mut TypeTable, dims: &[usize], axis: usize) -> AirFunction {
    let elem = types.primitive(Primitive::Float);
    let int = types.primitive(Primitive::Int);
    let list = types.array(int);
    let mut tensor = |dims: &[usize]| {
        let indices = dims
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d as u64)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(indices));
        types.tensor_with_shape(elem, shape)
    };
    let mut reduced = dims.to_vec();
    reduced.remove(axis);
    let mut singleton = dims.to_vec();
    singleton[axis] = 1;
    let input_ty = tensor(dims);
    let reduced_ty = tensor(&reduced);
    let view_ty = tensor(&singleton);
    types.unit();
    types.tuple(vec![input_ty]);
    let mut names = AirNameAllocator::new();
    let x = names.value();
    let mut bindings = Vec::new();
    let mut bind = |expr, ty| {
        let value = names.value();
        bindings.push(AirBinding {
            value,
            expr,
            ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        value
    };
    let op = |op, args| AirExpr::TensorOp { op, args };
    let sum = bind(
        op(
            AirTensorOp::SumAxis {
                axis: i64::try_from(axis).unwrap(),
            },
            vec![x],
        ),
        reduced_ty,
    );
    let mut view = |op, input, shape: &[usize], ty| {
        let items = shape
            .iter()
            .map(|&d| {
                bind(
                    AirExpr::Literal(AirLiteral::Int(i64::try_from(d).unwrap())),
                    int,
                )
            })
            .collect();
        let target = bind(AirExpr::Array(items), list);
        bind(
            AirExpr::TensorOp {
                op,
                args: vec![input, target],
            },
            ty,
        )
    };
    let column = view(AirTensorOp::Reshape, sum, &singleton, view_ty);
    let denominator = view(AirTensorOp::Expand, column, dims, input_ty);
    let result = bind(op(AirTensorOp::Div, vec![x, denominator]), input_ty);
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: x,
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: input_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(bindings, Some(result), make_span()),
        return_ty: input_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

#[test]
fn weighted_forward_and_vjp() {
    for (dims, axis) in [
        (vec![2, 3], 0),
        (vec![2, 3], 1),
        (vec![2, 3, 4], 1),
        (vec![4, 4], 1),
    ] {
        let mut types = TypeTable::new();
        let primal = normalization(&mut types, &dims, axis);
        radix_air::reverse_ad::ensure_broadcast_reduction_types(&primal, &mut types);
        let companion = transform_reverse_ad(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(100),
            Symbol(42),
            &FxHashMap::default(),
        )
        .unwrap();
        let program = radix_air::AirProgram {
            functions: vec![companion.clone()],
        };
        radix_air::validate_program(&program).unwrap();
        let mir = to_mir_program(
            &program,
            &AirToMirContext {
                types: Some(&types),
                ..AirToMirContext::new()
            },
        )
        .unwrap();
        assert!(mir.functions[0].blocks[0].statements.iter().any(|stmt| {
            matches!(&stmt.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_types::MirCollectionOp::TensorExpand)
                && call.args.len() == 2)
        }));
        radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types)).unwrap();

        let n = dims.iter().product::<usize>();
        let x: Vec<_> = (0..n).map(|i| 1.0 + i as f64 / 5.0).collect();
        let w: Vec<_> = (0..n).map(|i| (i * 7 % 13) as f64 - 5.0).collect();
        let forward = |data: &[f64]| {
            let seed = seed_params(&primal, &[shaped(&dims, data)]);
            evaluate_typed_shapes(&primal, &seed, &FxHashMap::default(), Some(&types))
                [&primal.body.result.unwrap()]
                .clone()
        };
        let y = forward(&x);
        let mut seed = seed_params(&companion, &[shaped(&dims, &x)]);
        seed.insert(companion.params.last().unwrap().value, shaped(&dims, &w));
        let values = evaluate_typed_shapes(&companion, &seed, &FxHashMap::default(), Some(&types));
        let grads = extract_result_values(&companion, &values);
        assert_eq!(grads.len(), 1);
        let dx = &grads[0];
        assert_eq!(y.shape, dims);
        assert_eq!(dx.shape, dims);
        let stride: usize = dims[axis + 1..].iter().product();
        for k in 0..n {
            let start = k - (k / stride % dims[axis]) * stride;
            let group = (0..dims[axis]).map(|i| start + i * stride);
            let sum: f64 = group.clone().map(|i| x[i]).sum();
            let dot: f64 = group.map(|i| w[i] * x[i]).sum();
            let expected = w[k] / sum - dot / (sum * sum);
            assert!(
                (y.data[k] - x[k] / sum).abs() < 1e-12,
                "{dims:?} axis {axis} y[{k}]"
            );
            assert!(
                (dx.data[k] - expected).abs() < 1e-12,
                "{dims:?} axis {axis} dx[{k}]"
            );
        }
        let loss = |data: &[f64]| forward(data).data.iter().zip(&w).map(|(v, w)| v * w).sum();
        assert_gradient_row(
            "weighted normalization",
            &dx.data,
            &central_difference(&loss, &x, 1e-3),
        );
    }
}
