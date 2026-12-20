//! Float-valued rounding (`⌊x⌉` / `.round()`, `AirTensorOp::Round`) through the real
//! reverse-AD transform: ties-to-even forward value under a detach, identity STE gradient,
//! and a live path failing closed with `reverse_ad_unsupported_op`.

use crate::test_support::{dummy_def_id, dummy_symbol, make_span};
use radix_air::reverse_ad::{ReverseAdError, transform_reverse_ad};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator,
    AirOriginRole, AirParam, AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

use crate::reverse_ad_test_support::{evaluate_companion, evaluate_primal};

const N: usize = 4;

fn setup() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(N as u64));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

fn tensor_op(value: u32, op: AirTensorOp, args: Vec<AirValueId>, ty: TypeId) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::TensorOp { op, args },
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }
}

fn binop(value: u32, op: AirBinOp, lhs: AirValueId, rhs: AirValueId, ty: TypeId) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Binary { op, lhs, rhs },
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }
}

fn primal(bindings: Vec<AirBinding>, tensor_ty: TypeId) -> AirFunction {
    let result = bindings
        .last()
        .map(|b| b.value)
        .expect("at least one binding");
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(bindings, Some(result), make_span()),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn transform(primal: &AirFunction, types: &TypeTable) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad(
        primal,
        &mut AirNameAllocator::new(),
        types,
        &handroll::FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &handroll::FxHashMap::default(),
    )
}

fn gradient(primal: &AirFunction, types: &TypeTable, x: &[f64]) -> Vec<f64> {
    let companion = transform(primal, types).expect("companion generation should succeed");
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("companion should pass AIR validation");
    crate::to_mir_program(&program, &crate::AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");
    let grads = evaluate_companion(
        &companion,
        std::slice::from_ref(&x.to_vec()),
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 1, "one parameter, one gradient slot");
    grads[0].clone()
}

/// Identity STE `y = x + detach(⌊x⌉ - x)`: the forward is the rounded value, the gradient is
/// the identity, because the rounding lives on a detached-only path.
fn identity_ste_primal(tensor_ty: TypeId, live: bool) -> AirFunction {
    primal(
        vec![
            tensor_op(1, AirTensorOp::Round, vec![AirValueId(0)], tensor_ty),
            binop(2, AirBinOp::Sub, AirValueId(1), AirValueId(0), tensor_ty),
            tensor_op(3, AirTensorOp::Detach, vec![AirValueId(2)], tensor_ty),
            tensor_op(
                4,
                AirTensorOp::Add,
                vec![
                    AirValueId(0),
                    if live { AirValueId(2) } else { AirValueId(3) },
                ],
                tensor_ty,
            ),
        ],
        tensor_ty,
    )
}

#[test]
fn round_is_forward_only_math_on_a_detached_path() {
    let (types, tensor_ty) = setup();
    let primal = identity_ste_primal(tensor_ty, false);
    assert_eq!(
        primal.body.bindings[0].ty, tensor_ty,
        "round keeps the receiver type"
    );
    // Halves round to even: 0.5 → 0, 1.5 → 2, -0.5 → -0; whole values are unchanged.
    let x: Vec<f64> = [0.5, 1.5, 2.25, -0.5].to_vec();
    let y = evaluate_primal(
        &primal,
        std::slice::from_ref(&x),
        N,
        &std::collections::HashMap::new(),
    );
    assert_eq!(y, vec![0.0, 2.0, 2.0, 0.0], "forward is ⌊x⌉ (ties to even)");
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![1.0; N],
        "identity STE gradient"
    );
}

#[test]
fn round_on_a_live_path_fails_closed() {
    // Outside a detach the rounding is on a live path: the rule-or-decline gate refuses it.
    let (types, tensor_ty) = setup();
    let primal = identity_ste_primal(tensor_ty, true);
    let errors = transform(&primal, &types).expect_err("a live `round` must fail closed");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::OperationUnsupported { op: radix_air::AirTensorOp::Round, issue, .. }
                if *issue == "reverse_ad_unsupported_op"
        )),
        "expected reverse_ad_unsupported_op for Round, got {errors:?}"
    );
}
