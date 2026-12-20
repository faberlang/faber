//! Stop-gradient (`.detach()`, `AirTensorOp::Detach`) through the real reverse-AD
//! transform: forward identity, zero cotangent, detached-only subgraphs exempt from the
//! rule-or-decline gate, and a shared live path still failing closed.

use crate::test_support::{dummy_def_id, dummy_symbol, make_span};
use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::AirLiteral;
use radix_air::reverse_ad::{ReverseAdError, transform_reverse_ad};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator,
    AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId,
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
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
}

fn gradient(primal: &AirFunction, types: &TypeTable, x: &[f64]) -> Vec<f64> {
    let companion = transform(primal, types).expect("companion generation should succeed");
    let program = AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("companion should pass AIR validation");
    to_mir_program(&program, &AirToMirContext::new())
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

#[test]
fn detach_preserves_forward_value_type_and_shape() {
    let (types, tensor_ty) = setup();
    let primal = primal(
        vec![tensor_op(
            1,
            AirTensorOp::Detach,
            vec![AirValueId(0)],
            tensor_ty,
        )],
        tensor_ty,
    );
    assert_eq!(primal.return_ty, tensor_ty);
    let x: Vec<f64> = (1..=N).map(|i| i as f64 * 0.5).collect();
    let y = evaluate_primal(
        &primal,
        std::slice::from_ref(&x),
        N,
        &std::collections::HashMap::new(),
    );
    assert_eq!(y, x, "forward value is the operand, unchanged");
}

#[test]
fn detach_blocks_cotangents() {
    // y = x + x.detach(): only the live `x` summand receives the upstream cotangent.
    let (types, tensor_ty) = setup();
    let primal = primal(
        vec![
            tensor_op(1, AirTensorOp::Detach, vec![AirValueId(0)], tensor_ty),
            tensor_op(
                2,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(1)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    );
    let dx = gradient(&primal, &types, &[1.0; N]);
    assert_eq!(dx, vec![1.0; N], "dx is ones, not twos");
}

/// `loss = x.sum() + x.sum().detach()`: the reduction result is a float scalar, and the
/// detach sits on that scalar. `live` swaps the detached summand for a second live one.
fn scalar_detach_primal(tensor_ty: TypeId, scalar_ty: TypeId, live: bool) -> AirFunction {
    let mut function = primal(
        vec![
            tensor_op(1, AirTensorOp::Sum, vec![AirValueId(0)], scalar_ty),
            tensor_op(2, AirTensorOp::Detach, vec![AirValueId(1)], scalar_ty),
        ],
        tensor_ty,
    );
    function.body.bindings.push(AirBinding {
        value: AirValueId(3),
        expr: AirExpr::Binary {
            op: AirBinOp::Add,
            lhs: AirValueId(1),
            rhs: if live { AirValueId(1) } else { AirValueId(2) },
        },
        ty: scalar_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    function.body.result = Some(AirValueId(3));
    function.return_ty = scalar_ty;
    function
}

#[test]
fn float_scalar_detach_preserves_value_type_and_blocks_cotangents() {
    let (types, tensor_ty) = setup();
    let scalar_ty = types.primitive(Primitive::Float);
    let primal = scalar_detach_primal(tensor_ty, scalar_ty, false);
    let x: Vec<f64> = (1..=N).map(|i| i as f64 * 0.5).collect();
    // Forward: the scalar detach is the identity, so the loss is twice the sum, and the
    // detached binding keeps the float scalar type of its operand.
    assert_eq!(primal.body.bindings[1].ty, scalar_ty);
    let y = evaluate_primal(
        &primal,
        std::slice::from_ref(&x),
        N,
        &std::collections::HashMap::new(),
    );
    let sum: f64 = x.iter().sum();
    assert_eq!(y, vec![2.0 * sum; N]);
    // Reverse: one upstream unit reaches the sum only through the live summand, so each
    // element's gradient is 1, not the 2 the all-live control produces.
    assert_eq!(gradient(&primal, &types, &x), vec![1.0; N]);
    let control = scalar_detach_primal(tensor_ty, scalar_ty, true);
    assert_eq!(gradient(&control, &types, &x), vec![2.0; N]);
}

#[test]
fn detached_only_subgraph_needs_no_reverse_rule() {
    // `LogSumExpVjp` is declined by reverse mode. Behind a `Detach` it is reachable only
    // through the detached operand, so it owes no rule and the companion generates.
    let (types, tensor_ty) = setup();
    let primal = primal(
        vec![
            tensor_op(
                1,
                AirTensorOp::LogSumExpVjp { axis: 0 },
                vec![AirValueId(0), AirValueId(0)],
                tensor_ty,
            ),
            tensor_op(2, AirTensorOp::Detach, vec![AirValueId(1)], tensor_ty),
            tensor_op(
                3,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(2)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    );
    // The companion replays every primal binding through the real transform, passes AIR
    // validation and re-lowers to MIR: the gate no longer refuses the detached-only op.
    let companion =
        transform(&primal, &types).expect("a detached-only declined op owes no reverse rule");
    let program = AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("companion should pass AIR validation");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");
}

#[test]
fn shared_live_path_still_fails_closed() {
    // The same declined op also feeds the result outside the `Detach`: it stays on a live
    // path, so the gate refuses it exactly as without the detach.
    let (types, tensor_ty) = setup();
    let primal = primal(
        vec![
            tensor_op(
                1,
                AirTensorOp::LogSumExpVjp { axis: 0 },
                vec![AirValueId(0), AirValueId(0)],
                tensor_ty,
            ),
            tensor_op(2, AirTensorOp::Detach, vec![AirValueId(1)], tensor_ty),
            tensor_op(
                3,
                AirTensorOp::Add,
                vec![AirValueId(1), AirValueId(2)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    );
    let errors = transform(&primal, &types).expect_err("a shared live path must fail closed");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::OperationUnsupported { issue, .. } if *issue == "reverse_ad_unsupported_op"
        )),
        "expected reverse_ad_unsupported_op, got {errors:?}"
    );
}

/// `y = x + x.abs().detach()`: the ruled forward-only quantization math keeps its value and
/// type under a detach, and the live summand alone carries the cotangent.
fn abs_detach_primal(tensor_ty: TypeId, live: bool) -> AirFunction {
    primal(
        vec![
            tensor_op(1, AirTensorOp::Abs, vec![AirValueId(0)], tensor_ty),
            tensor_op(2, AirTensorOp::Detach, vec![AirValueId(1)], tensor_ty),
            tensor_op(
                3,
                AirTensorOp::Add,
                vec![
                    AirValueId(0),
                    if live { AirValueId(1) } else { AirValueId(2) },
                ],
                tensor_ty,
            ),
        ],
        tensor_ty,
    )
}

#[test]
fn abs_is_forward_only_math_on_a_detached_path() {
    let (types, tensor_ty) = setup();
    let primal = abs_detach_primal(tensor_ty, false);
    assert_eq!(
        primal.body.bindings[0].ty, tensor_ty,
        "abs keeps the receiver type"
    );
    let x: Vec<f64> = [-2.0, -0.5, 0.5, 2.0].to_vec();
    let y = evaluate_primal(
        &primal,
        std::slice::from_ref(&x),
        N,
        &std::collections::HashMap::new(),
    );
    assert_eq!(y, vec![0.0, 0.0, 1.0, 4.0], "forward is x + |x|");
    // Reverse: `abs` has no VJP rule, but behind the detach it owes none, and only the
    // live `x` summand receives the unit cotangent.
    assert_eq!(gradient(&primal, &types, &x), vec![1.0; N]);
}

#[test]
fn abs_on_a_live_path_fails_closed() {
    // The same op outside a detach is on a live path: the rule-or-decline gate refuses it.
    let (types, tensor_ty) = setup();
    let primal = abs_detach_primal(tensor_ty, true);
    let errors = transform(&primal, &types).expect_err("a live `abs` must fail closed");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::OperationUnsupported { op: radix_air::AirTensorOp::Abs, issue, .. }
                if *issue == "reverse_ad_unsupported_op"
        )),
        "expected reverse_ad_unsupported_op for Abs, got {errors:?}"
    );
}

/// `y = x + select(x ≤ 1, x, 0)` with the mask-selection path optionally detached: the ruled
/// comparison and `select` mask ops compose inside a detached subgraph, and the detach blocks
/// the cotangent they would otherwise carry (`live` keeps that path live as the control).
fn mask_select_detach_primal(tensor_ty: TypeId, live: bool) -> AirFunction {
    let one = AirBinding {
        value: AirValueId(1),
        expr: AirExpr::Literal(AirLiteral::Float(1.0)),
        ty: tensor_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    };
    let zero = AirBinding {
        value: AirValueId(2),
        expr: AirExpr::Literal(AirLiteral::Float(0.0)),
        ty: tensor_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    };
    primal(
        vec![
            one,
            zero,
            tensor_op(
                3,
                AirTensorOp::LtEq,
                vec![AirValueId(0), AirValueId(1)],
                tensor_ty,
            ),
            tensor_op(
                4,
                AirTensorOp::Select,
                vec![AirValueId(3), AirValueId(0), AirValueId(2)],
                tensor_ty,
            ),
            tensor_op(5, AirTensorOp::Detach, vec![AirValueId(4)], tensor_ty),
            tensor_op(
                6,
                AirTensorOp::Add,
                vec![
                    AirValueId(0),
                    if live { AirValueId(4) } else { AirValueId(5) },
                ],
                tensor_ty,
            ),
        ],
        tensor_ty,
    )
}

#[test]
fn mask_selection_ops_compose_under_detach() {
    let (types, tensor_ty) = setup();
    let primal = mask_select_detach_primal(tensor_ty, false);
    let x: Vec<f64> = [-2.0, -0.5, 0.5, 2.0].to_vec();
    let y = evaluate_primal(
        &primal,
        std::slice::from_ref(&x),
        N,
        &std::collections::HashMap::new(),
    );
    assert_eq!(
        y,
        vec![-4.0, -1.0, 1.0, 2.0],
        "forward is x + where(x ≤ 1, x, 0)"
    );
    // The mask path is fully differentiable on its own; behind the detach it contributes
    // nothing, so only the live `x` summand receives the unit cotangent.
    assert_eq!(gradient(&primal, &types, &x), vec![1.0; N]);
}

#[test]
fn mask_selection_ops_on_a_live_path_carry_cotangents() {
    // Control: the same ops kept live pass the rule-or-decline gate and do contribute, so
    // the zeros above are the detach's doing and not a silent decline of the mask ops.
    let (types, tensor_ty) = setup();
    let primal = mask_select_detach_primal(tensor_ty, true);
    let x: Vec<f64> = [-2.0, -0.5, 0.5, 2.0].to_vec();
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![2.0, 2.0, 2.0, 1.0],
        "dx is 2 where the mask selects x, 1 elsewhere"
    );
}

fn float_literal(value: u32, f: f64, ty: TypeId) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Literal(AirLiteral::Float(f)),
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }
}

/// The identity STE in its `w + detach(q(w) - w)` shape, with a magnitude quantizer
/// `q(w) = where(|w| > t, w, 0)` built from the forward-only set (`abs`, comparison,
/// `select`). `abs` has no reverse rule, so the primal clears the rule-or-decline gate only
/// through the detached-only exemption.
fn ste_magnitude_quantizer_primal(tensor_ty: TypeId) -> AirFunction {
    primal(
        vec![
            float_literal(1, 1.0, tensor_ty),
            float_literal(2, 0.0, tensor_ty),
            tensor_op(3, AirTensorOp::Abs, vec![AirValueId(0)], tensor_ty),
            tensor_op(
                4,
                AirTensorOp::Gt,
                vec![AirValueId(3), AirValueId(1)],
                tensor_ty,
            ),
            tensor_op(
                5,
                AirTensorOp::Select,
                vec![AirValueId(4), AirValueId(0), AirValueId(2)],
                tensor_ty,
            ),
            tensor_op(
                6,
                AirTensorOp::Sub,
                vec![AirValueId(5), AirValueId(0)],
                tensor_ty,
            ),
            tensor_op(7, AirTensorOp::Detach, vec![AirValueId(6)], tensor_ty),
            tensor_op(
                8,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(7)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    )
}

#[test]
fn identity_ste_of_a_forward_only_quantizer_keeps_quantized_forward_and_identity_gradient() {
    let (types, tensor_ty) = setup();
    let primal = ste_magnitude_quantizer_primal(tensor_ty);
    let x: Vec<f64> = [-2.0, -0.5, 0.5, 2.0].to_vec();
    assert_eq!(
        evaluate_primal(
            &primal,
            std::slice::from_ref(&x),
            N,
            &std::collections::HashMap::new(),
        ),
        vec![-2.0, 0.0, 0.0, 2.0],
        "forward is q(w) = where(|w| > 1, w, 0), not the live w"
    );
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![1.0; N],
        "the cotangent is the identity on every lane, the zeroed ones included"
    );
}

/// The clipped STE in its `(w ⊙ m) + detach(q(w) - w ⊙ m)` shape: the same forward-only
/// magnitude quantizer `q` behind the `.detach()`, and the clip mask
/// `m = where(w >= -1 ∧ w <= 1, 1, 0)` on the live path. The mask is built from comparisons
/// and `select` alone, which carry no cotangent into their operands, so the live summand
/// `w ⊙ m` contributes exactly the mask; the quantizer stays detached-only.
fn clipped_ste_primal(tensor_ty: TypeId) -> AirFunction {
    primal(
        vec![
            float_literal(1, 1.0, tensor_ty),
            float_literal(2, 0.0, tensor_ty),
            float_literal(3, -1.0, tensor_ty),
            tensor_op(4, AirTensorOp::Abs, vec![AirValueId(0)], tensor_ty),
            tensor_op(
                5,
                AirTensorOp::Gt,
                vec![AirValueId(4), AirValueId(1)],
                tensor_ty,
            ),
            tensor_op(
                6,
                AirTensorOp::Select,
                vec![AirValueId(5), AirValueId(0), AirValueId(2)],
                tensor_ty,
            ),
            tensor_op(
                7,
                AirTensorOp::GtEq,
                vec![AirValueId(0), AirValueId(3)],
                tensor_ty,
            ),
            tensor_op(
                8,
                AirTensorOp::LtEq,
                vec![AirValueId(0), AirValueId(1)],
                tensor_ty,
            ),
            tensor_op(
                9,
                AirTensorOp::And,
                vec![AirValueId(7), AirValueId(8)],
                tensor_ty,
            ),
            tensor_op(
                10,
                AirTensorOp::Select,
                vec![AirValueId(9), AirValueId(1), AirValueId(2)],
                tensor_ty,
            ),
            tensor_op(
                11,
                AirTensorOp::Mul,
                vec![AirValueId(0), AirValueId(10)],
                tensor_ty,
            ),
            tensor_op(
                12,
                AirTensorOp::Sub,
                vec![AirValueId(6), AirValueId(11)],
                tensor_ty,
            ),
            tensor_op(13, AirTensorOp::Detach, vec![AirValueId(12)], tensor_ty),
            tensor_op(
                14,
                AirTensorOp::Add,
                vec![AirValueId(11), AirValueId(13)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    )
}

#[test]
fn clipped_ste_of_a_forward_only_quantizer_keeps_quantized_forward_and_masked_gradient() {
    let (types, tensor_ty) = setup();
    let primal = clipped_ste_primal(tensor_ty);
    let x: Vec<f64> = [-2.0, -0.5, 0.5, 2.0].to_vec();
    assert_eq!(
        evaluate_primal(
            &primal,
            std::slice::from_ref(&x),
            N,
            &std::collections::HashMap::new(),
        ),
        vec![-2.0, 0.0, 0.0, 2.0],
        "forward is q(w) = where(|w| > 1, w, 0): the live and detached summands cancel"
    );
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![0.0, 1.0, 1.0, 0.0],
        "dx is the clip mask where(-1 <= w <= 1, 1, 0), not the identity"
    );
}

/// A symmetric round-to-nearest quantizer to the integer levels `{-2, -1, 0, 1, 2}` (scale
/// `s = 1`), built from the forward-only set alone: `q(w) = sign(w) ⊙ r(|w|)` with
/// `r(a) = where(a < 0.5, 0, where(a < 1.5, 1, 2))`. `abs` has no reverse rule, so the quantizer
/// is legal only behind a `.detach()`; this is the prefix through `q` (value 18).
fn level_quantizer_prefix(tensor_ty: TypeId) -> Vec<AirBinding> {
    vec![
        float_literal(3, 0.5, tensor_ty),
        float_literal(4, 1.5, tensor_ty),
        float_literal(6, -1.0, tensor_ty),
        float_literal(7, 0.0, tensor_ty),
        float_literal(8, 1.0, tensor_ty),
        float_literal(9, 2.0, tensor_ty),
        tensor_op(10, AirTensorOp::Abs, vec![AirValueId(0)], tensor_ty),
        tensor_op(
            12,
            AirTensorOp::Lt,
            vec![AirValueId(10), AirValueId(3)],
            tensor_ty,
        ),
        tensor_op(
            13,
            AirTensorOp::Lt,
            vec![AirValueId(10), AirValueId(4)],
            tensor_ty,
        ),
        tensor_op(
            14,
            AirTensorOp::Select,
            vec![AirValueId(13), AirValueId(8), AirValueId(9)],
            tensor_ty,
        ),
        tensor_op(
            15,
            AirTensorOp::Select,
            vec![AirValueId(12), AirValueId(7), AirValueId(14)],
            tensor_ty,
        ),
        tensor_op(
            16,
            AirTensorOp::Lt,
            vec![AirValueId(0), AirValueId(7)],
            tensor_ty,
        ),
        tensor_op(
            17,
            AirTensorOp::Select,
            vec![AirValueId(16), AirValueId(6), AirValueId(8)],
            tensor_ty,
        ),
        tensor_op(
            18,
            AirTensorOp::Mul,
            vec![AirValueId(17), AirValueId(15)],
            tensor_ty,
        ),
    ]
}

#[test]
fn identity_ste_of_a_level_quantizer_keeps_rounded_forward_and_identity_gradient() {
    let (types, tensor_ty) = setup();
    let primal = primal(
        {
            let mut bindings = level_quantizer_prefix(tensor_ty);
            bindings.extend([
                tensor_op(
                    19,
                    AirTensorOp::Sub,
                    vec![AirValueId(18), AirValueId(0)],
                    tensor_ty,
                ),
                tensor_op(20, AirTensorOp::Detach, vec![AirValueId(19)], tensor_ty),
                tensor_op(
                    21,
                    AirTensorOp::Add,
                    vec![AirValueId(0), AirValueId(20)],
                    tensor_ty,
                ),
            ]);
            bindings
        },
        tensor_ty,
    );
    let x: Vec<f64> = [-2.5, -1.2, 0.6, 1.4].to_vec();
    assert_eq!(
        evaluate_primal(
            &primal,
            std::slice::from_ref(&x),
            N,
            &std::collections::HashMap::new(),
        ),
        vec![-2.0, -1.0, 1.0, 1.0],
        "forward is the rounded level q(w), not the live w"
    );
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![1.0; N],
        "the identity STE passes the cotangent through unchanged on every lane"
    );
}

/// The clipped STE over the level quantizer: `(w ⊙ m) + detach(q(w) - w ⊙ m)` with the
/// saturation mask `m = where(-2 <= w ∧ w <= 2, 1, 0)` on the live path, so lanes the
/// quantizer saturated receive no gradient. The mask compares `w` directly: reusing the
/// quantizer's `|w|` here would put `abs` on a shared live path, which the gate refuses
/// (`a_level_quantizer_abs_shared_with_the_live_mask_fails_closed`).
#[test]
fn clipped_ste_of_a_level_quantizer_keeps_rounded_forward_and_masked_gradient() {
    let (types, tensor_ty) = setup();
    let primal = primal(
        {
            let mut bindings = level_quantizer_prefix(tensor_ty);
            bindings.extend([
                float_literal(5, -2.0, tensor_ty),
                tensor_op(
                    19,
                    AirTensorOp::GtEq,
                    vec![AirValueId(0), AirValueId(5)],
                    tensor_ty,
                ),
                tensor_op(
                    20,
                    AirTensorOp::LtEq,
                    vec![AirValueId(0), AirValueId(9)],
                    tensor_ty,
                ),
                tensor_op(
                    21,
                    AirTensorOp::And,
                    vec![AirValueId(19), AirValueId(20)],
                    tensor_ty,
                ),
                tensor_op(
                    22,
                    AirTensorOp::Select,
                    vec![AirValueId(21), AirValueId(8), AirValueId(7)],
                    tensor_ty,
                ),
                tensor_op(
                    23,
                    AirTensorOp::Mul,
                    vec![AirValueId(0), AirValueId(22)],
                    tensor_ty,
                ),
                tensor_op(
                    24,
                    AirTensorOp::Sub,
                    vec![AirValueId(18), AirValueId(23)],
                    tensor_ty,
                ),
                tensor_op(25, AirTensorOp::Detach, vec![AirValueId(24)], tensor_ty),
                tensor_op(
                    26,
                    AirTensorOp::Add,
                    vec![AirValueId(23), AirValueId(25)],
                    tensor_ty,
                ),
            ]);
            bindings
        },
        tensor_ty,
    );
    let x: Vec<f64> = [-2.5, -1.2, 0.6, 2.5].to_vec();
    assert_eq!(
        evaluate_primal(
            &primal,
            std::slice::from_ref(&x),
            N,
            &std::collections::HashMap::new(),
        ),
        vec![-2.0, -1.0, 1.0, 2.0],
        "forward is the saturated level q(w): the live and detached summands cancel"
    );
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![0.0, 1.0, 1.0, 0.0],
        "dx is the saturation mask where(-2 <= w <= 2, 1, 0), not the identity"
    );
}

/// `m = where(|w| <= 2, 1, 0)` reuses the quantizer's `abs` outside the `.detach()`: the
/// comparison drops its cotangent, but the gate is reachability-based, so a value shared
/// between the detached subgraph and a live path stays subject to the rule-or-decline check.
#[test]
fn a_level_quantizer_abs_shared_with_the_live_mask_fails_closed() {
    let (types, tensor_ty) = setup();
    let primal = primal(
        {
            let mut bindings = level_quantizer_prefix(tensor_ty);
            bindings.extend([
                tensor_op(
                    19,
                    AirTensorOp::LtEq,
                    vec![AirValueId(10), AirValueId(9)],
                    tensor_ty,
                ),
                tensor_op(
                    20,
                    AirTensorOp::Select,
                    vec![AirValueId(19), AirValueId(8), AirValueId(7)],
                    tensor_ty,
                ),
                tensor_op(
                    21,
                    AirTensorOp::Mul,
                    vec![AirValueId(0), AirValueId(20)],
                    tensor_ty,
                ),
                tensor_op(
                    22,
                    AirTensorOp::Sub,
                    vec![AirValueId(18), AirValueId(21)],
                    tensor_ty,
                ),
                tensor_op(23, AirTensorOp::Detach, vec![AirValueId(22)], tensor_ty),
                tensor_op(
                    24,
                    AirTensorOp::Add,
                    vec![AirValueId(21), AirValueId(23)],
                    tensor_ty,
                ),
            ]);
            bindings
        },
        tensor_ty,
    );
    let errors = transform(&primal, &types).expect_err("a shared live path must fail closed");
    assert!(
        matches!(
            errors.as_slice(),
            [ReverseAdError::OperationUnsupported { op: AirTensorOp::Abs, issue, .. }] if *issue == "reverse_ad_unsupported_op"
        ),
        "expected `abs` on the live mask path to be refused, got {errors:?}"
    );
}

/// The identity STE around a per-tensor scale estimate: `s = max(|w|)` is the whole-tensor
/// `maxima` (`AirTensorOp::Max`), the issue's "stop-grad around scale estimation" case. The
/// quantizer `q(w) = where(2 |w| >= s, w, 0)` thresholds against half the absmax scale, so
/// a fixed threshold would keep other lanes; `Max` sits in the detached subgraph with `abs`,
/// and its extremum VJP must not route the cotangent to the argmax lanes.
#[test]
fn identity_ste_of_an_absmax_scale_quantizer_keeps_scale_thresholded_forward_and_identity_gradient()
{
    let (types, tensor_ty) = setup();
    let primal = primal(
        vec![
            float_literal(1, 0.0, tensor_ty),
            tensor_op(2, AirTensorOp::Abs, vec![AirValueId(0)], tensor_ty),
            tensor_op(3, AirTensorOp::Max, vec![AirValueId(2)], tensor_ty),
            tensor_op(
                4,
                AirTensorOp::Add,
                vec![AirValueId(2), AirValueId(2)],
                tensor_ty,
            ),
            tensor_op(
                5,
                AirTensorOp::GtEq,
                vec![AirValueId(4), AirValueId(3)],
                tensor_ty,
            ),
            tensor_op(
                6,
                AirTensorOp::Select,
                vec![AirValueId(5), AirValueId(0), AirValueId(1)],
                tensor_ty,
            ),
            tensor_op(
                7,
                AirTensorOp::Sub,
                vec![AirValueId(6), AirValueId(0)],
                tensor_ty,
            ),
            tensor_op(8, AirTensorOp::Detach, vec![AirValueId(7)], tensor_ty),
            tensor_op(
                9,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(8)],
                tensor_ty,
            ),
        ],
        tensor_ty,
    );
    let x: Vec<f64> = [-4.0, -0.75, 0.75, 4.0].to_vec();
    assert_eq!(
        evaluate_primal(
            &primal,
            std::slice::from_ref(&x),
            N,
            &std::collections::HashMap::new(),
        ),
        vec![-4.0, 0.0, 0.0, 4.0],
        "forward is q(w) = where(2 |w| >= max(|w|), w, 0): the scale is 4, so the 0.75 lanes zero out"
    );
    assert_eq!(
        gradient(&primal, &types, &x),
        vec![1.0; N],
        "the cotangent is the identity on every lane: `max` behind the detach routes none to the argmax lanes"
    );
}
