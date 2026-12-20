use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirPermutation, AirProgram, AirTensorOp, AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, Primitive, TypeTable};

#[test]
fn permute_reverse_companion_and_mir_maps() {
    check_composition(false);
    check_composition(true);
}

fn check_composition(use_transpose: bool) {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Float);
    let dims = [2, 3, 4].map(|d| types.intern_index(IndexExpr::Literal(d)));
    let shape = types.intern_index(IndexExpr::Tuple(dims.to_vec()));
    let rotated = types.intern_index(IndexExpr::Tuple(vec![dims[1], dims[2], dims[0]]));
    let other = types.intern_index(IndexExpr::Tuple(vec![dims[1], dims[0], dims[2]]));
    let input_ty = types.tensor_with_shape(elem, shape);
    let rotated_ty = types.tensor_with_shape(elem, rotated);
    let output_ty = types.tensor_with_shape(elem, other);
    types.unit();
    types.tuple(vec![input_ty]);
    let forward = AirPermutation::new(&[1, 2, 0]).unwrap();
    let second = AirPermutation::new(&[0, 2, 1]).unwrap();
    let span = Span::default();
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(42),
            name: Some(Symbol(0)),
            ty: input_ty,
            mode: HirParamMode::Owned,
            span,
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Permute(forward),
                        args: vec![AirValueId(0)],
                    },
                    ty: rotated_ty,
                    span,
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: if use_transpose {
                            AirTensorOp::Transpose
                        } else {
                            AirTensorOp::Permute(second)
                        },
                        args: vec![AirValueId(1)],
                    },
                    ty: output_ty,
                    span,
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            span,
        ),
        return_ty: output_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    let mut malformed = primal.clone();
    if let AirExpr::TensorOp { args, .. } = &mut malformed.body.bindings[0].expr {
        args.push(AirValueId(0));
    }
    let invalid_program = AirProgram {
        functions: vec![malformed],
    };
    assert!(to_mir_program(&invalid_program, &AirToMirContext::new()).is_err());

    let mut wrong_shape = primal.clone();
    wrong_shape.body.bindings[0].ty = input_ty;
    let invalid_program = AirProgram {
        functions: vec![wrong_shape],
    };
    let invalid_mir = to_mir_program(&invalid_program, &AirToMirContext::new()).unwrap();
    assert!(
        radix_mir::ValidatedMir::new(invalid_mir, radix_mir::MirValidationContext::new(&types))
            .is_err()
    );

    let companion = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(1),
        &FxHashMap::default(),
    )
    .unwrap();
    let maps: Vec<_> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Permute(map),
                ..
            } => Some(map.as_slice().to_vec()),
            _ => None,
        })
        .collect();

    if use_transpose {
        assert_eq!(maps, [vec![1, 2, 0], vec![2, 0, 1]]);
        assert_eq!(
            companion
                .body
                .bindings
                .iter()
                .filter(|b| matches!(
                    b.expr,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Transpose,
                        ..
                    }
                ))
                .count(),
            2
        );
    } else {
        assert_eq!(
            maps,
            [vec![1, 2, 0], vec![0, 2, 1], vec![0, 2, 1], vec![2, 0, 1]]
        );
    }
    // Evaluate the actual emitted companion with a non-uniform output cotangent.
    // A uniform seed cannot distinguish a permutation from its inverse.
    let x: Vec<f64> = (0..24).map(|i| f64::from(i) * 0.13).collect();
    let weights: Vec<f64> = (0..24).map(|i| f64::from(i * i + 1) * 0.03).collect();
    let grad = evaluate(&companion, &x, &[2, 3, 4], Some((&weights, &[3, 2, 4])));
    let objective = |x: &[f64]| {
        let y = evaluate(&primal, x, &[2, 3, 4], None);
        y.iter().zip(&weights).map(|(a, b)| a * b).sum::<f64>()
    };
    for i in 0..x.len() {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += 1e-5;
        minus[i] -= 1e-5;
        let fd = (objective(&plus) - objective(&minus)) / 2e-5;
        assert!(
            (grad[i] - fd).abs() < 1e-7,
            "axis lane {i}: {} != {fd}",
            grad[i]
        );
    }
    let program = AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).unwrap();
    let mir = to_mir_program(&program, &AirToMirContext::new()).unwrap();
    let mir_maps: Vec<_> = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| match &stmt.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                radix_mir::MirIntrinsic::TensorPermute(map) => Some(map.as_slice().to_vec()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(mir_maps, maps);
    radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
        .expect("permutation replay and inverse have valid MIR shapes");
}

// A minimal independent row-major executor for the actual AIR bindings produced
// by the reverse pass; unlike the compiler, it moves data rather than views.
fn evaluate(
    function: &AirFunction,
    input: &[f64],
    input_dims: &[usize],
    upstream: Option<(&[f64], &[usize])>,
) -> Vec<f64> {
    let mut values = FxHashMap::default();
    values.insert(
        function.params[0].value,
        (input.to_vec(), input_dims.to_vec()),
    );
    if let Some((seed, dims)) = upstream {
        values.insert(
            function.params.last().expect("upstream").value,
            (seed.to_vec(), dims.to_vec()),
        );
    }
    for binding in &function.body.bindings {
        let value = match &binding.expr {
            AirExpr::TensorOp { op, args }
                if matches!(op, AirTensorOp::Permute(_) | AirTensorOp::Transpose) =>
            {
                let (data, dims) = &values[&args[0]];
                let axes = match op {
                    AirTensorOp::Permute(map) => map.as_slice().to_vec(),
                    AirTensorOp::Transpose => {
                        let mut axes: Vec<u8> = (0..u8::try_from(dims.len()).unwrap()).collect();
                        let rank = axes.len();
                        axes.swap(rank - 2, rank - 1);
                        axes
                    }
                    _ => unreachable!(),
                };
                let out_dims: Vec<_> = axes.iter().map(|&i| dims[usize::from(i)]).collect();
                let mut output = vec![0.0; data.len()];
                for (out_index, slot) in output.iter_mut().enumerate() {
                    let mut rem = out_index;
                    let mut coordinates = vec![0; dims.len()];
                    for axis in (0..dims.len()).rev() {
                        coordinates[usize::from(axes[axis])] = rem % out_dims[axis];
                        rem /= out_dims[axis];
                    }
                    let source = coordinates
                        .iter()
                        .zip(dims)
                        .fold(0, |offset, (&coord, &extent)| offset * extent + coord);
                    *slot = data[source];
                }
                (output, out_dims)
            }
            AirExpr::Tuple(args) => values[&args[0]].clone(),
            other => panic!("unexpected expression {other:?}"),
        };
        values.insert(binding.value, value);
    }
    values[&function.body.result.unwrap()].0.clone()
}

#[test]
fn permute_map_validation_and_inverse() {
    assert!(AirPermutation::new(&[]).is_none());
    assert!(AirPermutation::new(&[0, 0]).is_none());
    assert!(AirPermutation::new(&[0, 2]).is_none());
    assert!(AirPermutation::new(&vec![0; 256]).is_none());
    let axes: Vec<_> = (0..255).collect();
    let map = AirPermutation::new(&axes).unwrap();
    assert_eq!(map.inverse().as_slice(), axes);
    let map = AirPermutation::new(&[1, 2, 0]).unwrap();
    assert_eq!(map.inverse().as_slice(), [2, 0, 1]);
    assert_eq!(map.inverse().inverse(), map);
}

#[test]
fn permute_is_not_folded_as_matmul_transpose() {
    let (_, ty) = crate::test_support::setup_tensor();
    let span = Span::default();
    let block = |op| {
        AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op,
                        args: vec![AirValueId(0)],
                    },
                    ty,
                    span,
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(1), AirValueId(0)],
                    },
                    ty,
                    span,
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Copy(AirValueId(2)),
                    ty,
                    span,
                    role: AirOriginRole::Primal,
                },
            ],
            None,
            span,
        )
    };
    let (_, transpose_fusion) =
        radix_air::fusion::fuse_companion(block(AirTensorOp::Transpose), false);
    assert_eq!(transpose_fusion.group_count(), 1);
    let map = AirPermutation::new(&[1, 2, 0]).unwrap();
    let (_, permute_fusion) =
        radix_air::fusion::fuse_companion(block(AirTensorOp::Permute(map)), false);
    assert!(permute_fusion.is_empty());
}
