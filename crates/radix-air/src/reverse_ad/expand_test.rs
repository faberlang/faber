use super::{ensure_broadcast_reduction_types, transform_reverse_ad};
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
    AirOriginRole, AirParam, AirTensorOp,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, Primitive, TypeTable};

#[test]
fn descending_reductions_restore_singletons_and_identity_reuses_seed() {
    for dims in [[1, 3, 1], [2, 3, 4], [2, 4, 4]] {
        let mut types = TypeTable::new();
        let elem = types.primitive(Primitive::Float);
        let int = types.primitive(Primitive::Int);
        let list = types.array(int);
        let mut tensor = |dims: [u64; 3]| {
            let axes = dims.map(|d| types.intern_index(IndexExpr::Literal(d)));
            let shape = types.intern_index(IndexExpr::Tuple(axes.to_vec()));
            types.tensor_with_shape(elem, shape)
        };
        let input = tensor([1, 3, 1]);
        let output = tensor(dims);
        types.unit();
        types.tuple(vec![input]);
        let span = Span::default();
        let mut names = AirNameAllocator::new();
        let x = names.value();
        let mut bindings = vec![];
        let mut bind = |expr, ty| {
            let value = names.value();
            bindings.push(AirBinding {
                value,
                expr,
                ty,
                span,
                role: AirOriginRole::Primal,
            });
            value
        };
        let extents = dims.map(|n| {
            bind(
                AirExpr::Literal(AirLiteral::Int(i64::try_from(n).unwrap())),
                int,
            )
        });
        let shape = bind(AirExpr::Array(extents.to_vec()), list);
        let result = bind(
            AirExpr::TensorOp {
                op: AirTensorOp::Expand,
                args: vec![x, shape],
            },
            output,
        );
        let primal = AirFunction {
            id: AirFunctionId(0),
            source: DefId(0),
            name: Symbol(0),
            params: vec![AirParam {
                value: x,
                source: DefId(1),
                name: None,
                ty: input,
                mode: HirParamMode::Owned,
                span,
            }],
            body: AirBlock::new(bindings, Some(result), span),
            return_ty: output,
            span,
            device: false,
            role: AirOriginRole::Primal,
        };
        ensure_broadcast_reduction_types(&primal, &mut types);
        let transformed = transform_reverse_ad(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(2),
            Symbol(2),
            &FxHashMap::default(),
        );
        if dims[1] != 3 {
            assert!(
                transformed
                    .unwrap_err()
                    .iter()
                    .any(|e| e.issue() == "reverse_ad_expand_shape")
            );
            continue;
        }
        let companion = transformed.unwrap();
        let mut gradient = companion.params.last().unwrap().value;
        let mut ops = vec![];
        for binding in &companion.body.bindings {
            if let AirExpr::TensorOp { op, args } = &binding.expr
                && *op != AirTensorOp::Expand
            {
                assert_eq!(args, &[gradient]);
                gradient = binding.value;
                ops.push(*op);
                if *op == AirTensorOp::Reshape {
                    assert_eq!(binding.ty, input);
                }
            }
        }
        if dims == [1, 3, 1] {
            assert!(ops.is_empty());
        } else {
            assert_eq!(
                ops,
                [
                    AirTensorOp::SumAxis { axis: 2 },
                    AirTensorOp::SumAxis { axis: 0 },
                    AirTensorOp::Reshape
                ]
            );
        }
        assert_eq!(
            companion.body.bindings.last().unwrap().expr,
            AirExpr::Tuple(vec![gradient])
        );
    }
}
