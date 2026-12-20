use super::transform_reverse_ad;
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirValueId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexExpr, NumericWidth, Primitive, TypeId, TypeTable, routed_contraction::RoutedContraction,
};

fn tensor(types: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
    let axes = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    types.tensor_with_shape(elem, shape)
}

#[test]
fn active_routed_contraction_declines_reverse_ad() {
    let mut types = TypeTable::new();
    let f = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bank = tensor(&mut types, f, &[2, 2, 3]);
    let ids = tensor(&mut types, i, &[2, 3]);
    let gates = tensor(&mut types, f, &[2, 3]);
    let x = tensor(&mut types, f, &[2, 3]);
    let result = tensor(&mut types, f, &[2, 2]);
    let contract = RoutedContraction {
        bank,
        ids,
        gates,
        x,
        result,
        extents: [2, 2, 3, 2, 3].map(radix_types::routed_contraction::RoutedAxis::Literal),
    };
    let span = Span::default();
    let args: Vec<_> = (0..4).map(AirValueId).collect();
    let params = contract
        .argument_types()
        .enumerate()
        .map(|(n, ty)| AirParam {
            value: args[n],
            source: DefId(n as u32),
            name: None,
            ty,
            mode: HirParamMode::Owned,
            span,
        })
        .collect();
    let out = AirValueId(4);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(0),
        name: Symbol(0),
        params,
        body: AirBlock::new(
            vec![AirBinding {
                value: out,
                expr: AirExpr::RoutedContraction {
                    contract: Box::new(contract),
                    args,
                },
                ty: result,
                span,
                role: AirOriginRole::Primal,
            }],
            Some(out),
            span,
        ),
        return_ty: result,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    let errors = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(10),
        Symbol(10),
        &FxHashMap::default(),
    )
    .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == "reverse_ad_unsupported_binding"),
        "{errors:?}"
    );
}
