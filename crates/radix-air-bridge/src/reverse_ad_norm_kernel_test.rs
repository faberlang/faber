use super::*;
use radix_air::AirOriginRole;

// ── CCI-1 red-first VJP admission tests ────────────────────────────────

/// These focused tests intentionally ran against the forward-only baseline
/// before the VJP rules were added.  The baseline failure must be the exact
/// `reverse_ad_no_vjp_rule` decline emitted by the dispatch authority's
/// named decline arms, not a guessed fallback or a validation panic.
#[test]
fn rms_norm_vjp_matches_finite_difference() {
    let (types, primal) = rms_norm_vjp_primal();
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(500),
        Symbol(500),
        &FxHashMap::default(),
    )
    .expect("RmsNorm reverse AD should be admitted");
    to_mir_program(
        &radix_air::AirProgram {
            functions: vec![companion.clone()],
        },
        &AirToMirContext::new(),
    )
    .expect("RmsNorm companion should re-lower to MIR");
    let x = vec![1.0, -2.0, 0.5, 3.0, -1.5];
    let gamma = vec![1.2, 0.8, 1.1, 0.9, 1.3];
    let gradients = evaluate_companion(
        &companion,
        &[x.clone(), gamma.clone()],
        1.0,
        x.len(),
        &HashMap::new(),
        &HashMap::new(),
    );
    assert_fd_gradient(
        &gradients[0],
        &x,
        |candidate| rms_norm_loss(candidate, &gamma),
        "RmsNorm x",
    );
    assert_fd_gradient(
        &gradients[1],
        &gamma,
        |candidate| rms_norm_loss(&x, candidate),
        "RmsNorm gamma",
    );
}

#[test]
fn rope_vjp_matches_finite_difference() {
    let (types, primal) = rope_vjp_primal();
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(501),
        Symbol(501),
        &FxHashMap::default(),
    )
    .expect("Rope reverse AD should be admitted");
    let rope_positions: Vec<i64> = companion
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Rope { pos, .. },
                ..
            } => Some(*pos),
            _ => None,
        })
        .collect();
    assert_eq!(
        rope_positions,
        vec![3, 3],
        "the companion must replay and invert with the same non-negative position"
    );
    let rope_table_args: Vec<AirValueId> = companion
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Rope { .. },
                args,
            } => Some(*args.last().expect("Rope carries the table operand")),
            _ => None,
        })
        .collect();
    assert_eq!(
        rope_table_args.len(),
        2,
        "the companion must carry the explicit table through replay and the inverse"
    );
    assert_eq!(
        rope_table_args[0], rope_table_args[1],
        "the inverse must reuse the replayed primal rope table operand"
    );
    // The sign mask is the float-literal array (the replayed table shape is
    // an integer-literal list), so filter on element kind, not first match.
    let mask_elements = companion
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::Array(elements) => Some(elements),
            _ => None,
        })
        .find(|elements| {
            elements.iter().all(|element| {
                companion
                    .body
                    .bindings
                    .iter()
                    .find(|binding| binding.value == *element)
                    .is_some_and(|binding| {
                        matches!(binding.expr, AirExpr::Literal(AirLiteral::Float(_)))
                    })
            })
        })
        .expect("Rope inverse must contain an explicit elementwise sign mask");
    let mask_signs: Vec<f64> = mask_elements
        .iter()
        .map(|element| {
            let binding = companion
                .body
                .bindings
                .iter()
                .find(|binding| binding.value == *element)
                .expect("every sign-mask element must have a binding");
            match &binding.expr {
                AirExpr::Literal(AirLiteral::Float(sign)) => *sign,
                expr => panic!("sign-mask element is not a float literal: {expr:?}"),
            }
        })
        .collect();
    assert_eq!(
        mask_signs,
        vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        "the inverse mask must negate only the alternating sine component"
    );
    let mir = to_mir_program(
        &radix_air::AirProgram {
            functions: vec![companion.clone()],
        },
        &AirToMirContext::new(),
    )
    .expect("Rope companion should re-lower to MIR");
    validate_program(&radix_air::AirProgram {
        functions: vec![companion.clone()],
    })
    .expect("Rope companion should pass AIR validation");
    assert!(
        mir.functions
            .iter()
            .flat_map(|function| function.blocks.iter())
            .flat_map(|block| block.statements.iter())
            .any(|statement| matches!(
                &statement.kind,
                radix_mir::MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Collection(
                        radix_mir::MirCollectionOp::TensorRope
                    ))
            )),
        "the explicit inverse must retain the existing MIR Rope operation"
    );
    let x = vec![1.0, -2.0, 0.5, 3.0, -1.5, 0.75, 0.25, -0.5, 2.0];
    let gradients = evaluate_companion(
        &companion,
        std::slice::from_ref(&x),
        1.0,
        x.len(),
        &HashMap::new(),
        &HashMap::new(),
    );
    assert_fd_gradient(&gradients[0], &x, rope_loss, "Rope x");
}

fn assert_fd_gradient(analytic: &[f64], input: &[f64], loss: impl Fn(&[f64]) -> f64, label: &str) {
    for (index, actual) in analytic.iter().copied().enumerate() {
        let mut plus = input.to_vec();
        plus[index] += FD_STEP;
        let mut minus = input.to_vec();
        minus[index] -= FD_STEP;
        let finite_difference = (loss(&plus) - loss(&minus)) / (2.0 * FD_STEP);
        let delta = (actual - finite_difference).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "{label} FD mismatch at {index}: analytic={actual}, FD={finite_difference}, delta={delta}"
        );
    }
}

fn rms_norm_loss(x: &[f64], gamma: &[f64]) -> f64 {
    let epsilon = f64::from(1.0e-5_f32);
    let mean_squared = x.iter().map(|value| value * value).sum::<f64>() / x.len() as f64;
    let inverse_rms = 1.0 / (mean_squared + epsilon).sqrt();
    x.iter()
        .zip(gamma)
        .map(|(x, gamma)| x * inverse_rms * gamma)
        .sum::<f64>()
        / x.len() as f64
}

fn rope_loss(x: &[f64]) -> f64 {
    let pos = 3.0;
    let dim = 6.0;
    let mut output = x.to_vec();
    for pair in 0..3 {
        let theta = pos * 100_000.0_f64.powf(-(2.0 * pair as f64) / dim);
        let (i0, i1) = (2 * pair, 2 * pair + 1);
        output[i0] = x[i0] * theta.cos() - x[i1] * theta.sin();
        output[i1] = x[i0] * theta.sin() + x[i1] * theta.cos();
    }
    output.iter().sum::<f64>() / output.len() as f64
}

fn rms_norm_vjp_primal() -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(radix_types::Primitive::Float);
    let dim = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_ty, dim);
    types.tuple(vec![tensor_ty, tensor_ty]);
    let source = DefId(500);
    let primal = AirFunction {
        id: AirFunctionId(source.0),
        source,
        name: Symbol(500),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source,
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::RmsNorm {
                            axis: 0,
                            epsilon_bits: Some(1.0e-5_f64.to_bits()),
                        },
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: f32_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: f32_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

fn rope_vjp_primal() -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(radix_types::Primitive::Float);
    let extent = types.intern_index(IndexExpr::Literal(9));
    let tensor_ty = types.tensor_with_shape(f32_ty, extent);
    types.intern(Type::Array(f32_ty));
    types.tuple(vec![tensor_ty]);
    let source = DefId(501);
    // Canonical explicit-table primal: a locally materialized `[rows, dim/2,
    // 3]` Forma reshape stand-in consumed as the second AIR Rope operand. It
    // is not a parameter, so the transform carries it through replay and the
    // inverse without a gradient slot.
    let one = types.intern_index(IndexExpr::Literal(1));
    let three = types.intern_index(IndexExpr::Literal(3));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![one, three, three]));
    let table_ty = types.tensor_with_shape(f32_ty, table_shape);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let int_list_ty = types.intern(Type::Array(int_ty));
    let primal = AirFunction {
        id: AirFunctionId(source.0),
        source,
        name: Symbol(501),
        params: vec![AirParam {
            value: AirValueId(0),
            source,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(1)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Literal(AirLiteral::Int(3)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Literal(AirLiteral::Int(3)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::Array(vec![AirValueId(1), AirValueId(2), AirValueId(3)]),
                    ty: int_list_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Reshape,
                        args: vec![AirValueId(0), AirValueId(4)],
                    },
                    ty: table_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Rope { pos: 3, dim: 6 },
                        args: vec![AirValueId(0), AirValueId(5)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(6)],
                    },
                    ty: f32_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(7)),
            make_span(),
        ),
        return_ty: f32_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}
