use handroll::FxHashMap;
use radix_air::AirNameAllocator;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirTensorOp, AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Symbol};
use radix_mir::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind, MirValidationContext,
    local_ty::operand_ty, read_analysis::operand_local,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

use crate::test_support::test_span;
use crate::{AirToMirContext, to_mir_program};

#[test]
fn logsumexp_reverse_ad_relowers_original_input_and_reduced_upstream() {
    let mut types = TypeTable::new();
    let cell = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let [d2, d3, d4] = [2, 3, 4].map(|n| types.intern_index(IndexExpr::Literal(n)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d2, d3, d4]));
    let reduced = types.intern_index(IndexExpr::Tuple(vec![d2, d4]));
    let full_ty = types.tensor_with_shape(cell, shape);
    let reduced_ty = types.tensor_with_shape(cell, reduced);
    types.tuple(vec![full_ty]);
    let input = AirValueId(0);
    let output = AirValueId(1);
    let span = test_span();
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(7),
        name: Symbol(7),
        params: vec![AirParam {
            value: input,
            source: DefId(8),
            name: None,
            ty: full_ty,
            mode: HirParamMode::Owned,
            span,
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: output,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::LogSumExp { axis: 1 },
                    args: vec![input],
                },
                ty: reduced_ty,
                span,
                role: AirOriginRole::Primal,
            }],
            Some(output),
            span,
        ),
        return_ty: reduced_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    let companion = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(9),
        Symbol(9),
        &FxHashMap::default(),
    )
    .expect("static-axis logsumexp has a reverse rule");
    let upstream = companion.params.last().unwrap();
    assert_eq!(upstream.ty, reduced_ty);
    let vjp = companion
        .body
        .bindings
        .iter()
        .find(|bind| {
            matches!(
                bind.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::LogSumExpVjp { .. },
                    ..
                }
            )
        })
        .unwrap();
    assert_eq!(vjp.ty, full_ty);
    assert_eq!(
        vjp.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::LogSumExpVjp { axis: 1 },
            args: vec![companion.params[0].value, upstream.value],
        }
    );

    let interner = Interner::new();
    let air = AirProgram {
        functions: vec![primal, companion],
    };
    radix_air::validate_program(&air).unwrap();
    let mir = to_mir_program(
        &air,
        &AirToMirContext::with_interner_and_types(&interner, &types),
    )
    .unwrap();
    radix_mir::validate_program(&mir, &MirValidationContext::new(&types)).unwrap();
    for (function, op, expected) in [
        (
            &mir.functions[0],
            MirCollectionOp::TensorLogSumExp,
            reduced_ty,
        ),
        (
            &mir.functions[1],
            MirCollectionOp::TensorLogSumExpVjp,
            full_ty,
        ),
    ] {
        let call = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(op) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .expect("expected production MIR intrinsic");
        let (axis, data) = call.args.split_last().unwrap();
        assert_eq!(*axis, MirOperand::Constant(MirConstant::Int(1)));
        assert_eq!(operand_local(&data[0]), Some(function.params[0].local));
        if op == MirCollectionOp::TensorLogSumExpVjp {
            assert_eq!(data.len(), 2);
            assert_eq!(
                operand_local(&data[1]),
                Some(function.params.last().unwrap().local)
            );
            assert_eq!(
                operand_ty(function, &data[1]).unwrap().semantic_id(),
                reduced_ty
            );
        } else {
            assert_eq!(data.len(), 1);
        }
        assert_eq!(call.return_ty.semantic_id(), expected);
    }
}
