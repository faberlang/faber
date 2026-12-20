use super::*;

#[test]
fn sum_axis_vjp_matches_weighted_finite_differences() {
    for (dims, axis) in [
        (vec![3], 0),
        (vec![2, 3], 0),
        (vec![2, 3], 1),
        (vec![2, 3, 4], 0),
        (vec![2, 3, 4], 1),
        (vec![2, 3, 4], 2),
    ] {
        let mut types = TypeTable::new();
        let elem = types.primitive(Primitive::Float);
        let input_dims: Vec<_> = dims
            .iter()
            .map(|&n| types.intern_index(IndexExpr::Literal(n as u64)))
            .collect();
        let mut output_dims = input_dims.clone();
        output_dims.remove(axis);
        let input_shape = types.intern_index(IndexExpr::Tuple(input_dims));
        let output_shape = types.intern_index(IndexExpr::Tuple(output_dims));
        let input_ty = types.tensor_with_shape(elem, input_shape);
        let output_ty = types.tensor_with_shape(elem, output_shape);
        let scalar_ty = elem;
        types.unit();
        types.tuple(vec![input_ty, output_ty]);
        let param = |id, ty| AirParam {
            value: AirValueId(id),
            source: dummy_def_id(),
            name: Some(Symbol(id)),
            ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        };
        let binding = |id, op, args, ty| AirBinding {
            value: AirValueId(id),
            expr: AirExpr::TensorOp { op, args },
            ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        };
        let primal = AirFunction {
            id: AirFunctionId(0),
            source: dummy_def_id(),
            name: dummy_symbol(),
            params: vec![param(0, input_ty), param(1, output_ty)],
            body: AirBlock::new(
                vec![
                    binding(
                        2,
                        AirTensorOp::SumAxis { axis: axis as i64 },
                        vec![AirValueId(0)],
                        output_ty,
                    ),
                    binding(
                        3,
                        AirTensorOp::Mul,
                        vec![AirValueId(2), AirValueId(1)],
                        output_ty,
                    ),
                    binding(4, AirTensorOp::Mean, vec![AirValueId(3)], scalar_ty),
                ],
                Some(AirValueId(4)),
                make_span(),
            ),
            return_ty: scalar_ty,
            span: make_span(),
            device: false,
            role: AirOriginRole::Primal,
        };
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
        .expect("SumAxis differentiates");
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
        radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
            .expect("valid lowered companion");
        let n: usize = dims.iter().product();
        let x: Vec<_> = (0..n).map(|i| i as f64 * 0.2 - 1.0).collect();
        let mut reduced = dims.clone();
        reduced.remove(axis);
        let w: Vec<_> = (0..reduced.iter().product::<usize>())
            .map(|i| i as f64 * 0.3 - 0.5)
            .collect();
        let seed = seed_params(&companion, &[shaped(&dims, &x), shaped(&reduced, &w)]);
        let grads = extract_result_values(&companion, &evaluate_shaped(&companion, &seed));
        let loss = |data: &[f64]| {
            let seed = seed_params(&primal, &[shaped(&dims, data), shaped(&reduced, &w)]);
            evaluate_shaped(&primal, &seed)[&AirValueId(4)].data[0]
        };
        let expected = central_difference(&loss, &x, 1e-3);
        assert_gradient_row("sum axis", &grads[0].data, &expected);
        assert_eq!(grads[0].shape, dims);
    }
}
