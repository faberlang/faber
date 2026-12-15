//! AIR source admission for canonical `tanh` and typed tensor unary negation.
//!
//! The AIR lane used to check the stale `activatio_tanh` spelling, so source
//! `tensor.tanh()` was refused (`SEM059:method_call`) even though
//! `AirTensorOp::Tanh` has a full reverse-AD VJP; unary `-tensor` fell through
//! to the scalar `AirExpr::Unary(Neg)` and failed MIR lowering (`neg operand
//! is not numeric`). These tests pin, from source through the AIR lowerer:
//! - `tanh` admission and its `AirTensorOp::Tanh` binding;
//! - `-tensor` binding as one `AirTensorOp::Neg` node;
//! - the composed `(-x).exp()` form as Neg feeding Exp;
//! - scalar negation staying on the scalar `AirExpr::Unary` path and tensor
//!   `non` staying on `AirTensorOp::Not` (the neighbouring cases the tensor
//!   dispatch must not disturb);
//! - the reverse-AD companion for a tanh+negation primal generating, lowering
//!   and validating end-to-end;
//! - `sigmoid` admission and its Mul, Tanh, Add, Mul expansion with no Exp or
//!   Neg node, plus its reverse-AD companion lowering end-to-end.

use crate::air::{AirExpr, AirProgram, AirTensorOp, AirUnOp, lower_program, validate_program};
use crate::codegen::Target;
use crate::driver::{
    AnalyzeRequest, DeviceMode, SpannedCodegenError, analyze_source, lower_mir_with_context_for_target,
};
use crate::semantic::{self, PassConfig};
use crate::test_support::test_session_la;

/// Full frontend to an AIR program (mirrors the rms-norm fixture pattern).
fn lower_air(source: &str) -> AirProgram {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let semantic::SemanticResult { hir, types, radix_lanes, .. } = result;
    let air = lower_program(hir.as_ref().expect("hir"), &radix_lanes, &parse.interner, &types).expect("air lowering");
    validate_program(&air).expect("air validation");
    air
}

/// Every tensor-op binding of `op` in the program's first function.
fn tensor_op_bindings(air: &AirProgram, op: AirTensorOp) -> Vec<&AirExpr> {
    air.functions[0]
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op: found, .. } if *found == op => Some(&binding.expr),
            _ => None,
        })
        .collect()
}

const TANH_SOURCE: &str = r#"
@ radix lane "air"
functio gate(tf32[2, 3] x) → tf32[2, 3] {
    redde x.tanh()
}
"#;

#[test]
fn air_source_tanh_lowers_to_tensor_tanh() {
    let air = lower_air(TANH_SOURCE);
    let tanh = tensor_op_bindings(&air, AirTensorOp::Tanh);
    assert_eq!(tanh.len(), 1, "tanh must lower to exactly one AirTensorOp::Tanh binding");
}

const TENSOR_NEG_SOURCE: &str = r#"
@ radix lane "air"
functio negate(tf32[2, 3] x) → tf32[2, 3] {
    redde -x
}
"#;

#[test]
fn air_source_unary_tensor_neg_lowers_to_tensor_neg() {
    let air = lower_air(TENSOR_NEG_SOURCE);
    let neg = tensor_op_bindings(&air, AirTensorOp::Neg);
    assert_eq!(
        neg.len(),
        1,
        "unary tensor negation must lower to exactly one AirTensorOp::Neg binding"
    );
    assert!(
        air.functions[0]
            .body
            .bindings
            .iter()
            .all(|binding| !matches!(binding.expr, AirExpr::Unary { op: AirUnOp::Neg, .. })),
        "no scalar AirExpr::Unary(Neg) may remain for a tensor operand"
    );
}

const NEG_EXP_SOURCE: &str = r#"
@ radix lane "air"
functio neg_exp(tf32[2, 3] x) → tf32[2, 3] {
    redde (-x).exp()
}
"#;

#[test]
fn air_source_negated_tensor_exp_lowers_neg_then_exp() {
    let air = lower_air(NEG_EXP_SOURCE);
    assert_eq!(
        tensor_op_bindings(&air, AirTensorOp::Neg).len(),
        1,
        "(-x).exp() must lower its operand as AirTensorOp::Neg"
    );
    assert_eq!(
        tensor_op_bindings(&air, AirTensorOp::Exp).len(),
        1,
        "(-x).exp() must lower the call as AirTensorOp::Exp over the negation"
    );
}

const SCALAR_NEG_SOURCE: &str = r#"
@ radix lane "air"
functio scalar_neg(fractus x) → fractus {
    redde -x
}
"#;

#[test]
fn air_source_scalar_neg_stays_scalar_unary() {
    let air = lower_air(SCALAR_NEG_SOURCE);
    let scalar_neg = air.functions[0]
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(binding.expr, AirExpr::Unary { op: AirUnOp::Neg, .. }))
        .count();
    assert_eq!(scalar_neg, 1, "scalar negation must keep the scalar AirExpr::Unary path");
    assert!(
        tensor_op_bindings(&air, AirTensorOp::Neg).is_empty(),
        "a scalar operand must not produce AirTensorOp::Neg"
    );
}

const TENSOR_NOT_SOURCE: &str = r#"
@ radix lane "air"
functio tensor_not(tensor<bivalens, [2, 3]> x) → tensor<bivalens, [2, 3]> {
    redde ¬ x
}
"#;

#[test]
fn air_source_tensor_not_stays_tensor_not() {
    let air = lower_air(TENSOR_NOT_SOURCE);
    let not = tensor_op_bindings(&air, AirTensorOp::Not);
    assert_eq!(not.len(), 1, "tensor `non` must keep its AirTensorOp::Not binding");
}

/// A tanh + tensor-negation primal with a reverse-AD companion annotation:
/// companion generation, MIR lowering and validation must all succeed.
const TANH_NEG_BACKWARD_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "gate_backward"
functio gate(tf32[2, 3] x, tf32[2, 3] y) → fractus {
    redde (0.5 * x.tanh() + (-y)).summa()
}

incipit {
    sit lista<f32> flat ← [0.25, -1.0, 2.0, 0.5, -0.75, 1.5]
    sit tensor<f32, [2, 3]> x ← flat ↦ tensor<f32, [2, 3]>
    sit tensor<f32, [2, 3]> y ← flat ↦ tensor<f32, [2, 3]>
    nota gate(x, y)
    sit iuncta<tf32[2, 3], tf32[2, 3]> dx ← gate_backward(x, y, nulla, 1.0)
    nota dx[0] ↦ lista<f32>
    nota dx[1] ↦ lista<f32>
}
"#;

fn expect_codegen_ok<T>(result: Result<T, SpannedCodegenError>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: {}", error.message),
    }
}

#[test]
fn tanh_and_tensor_neg_backward_companion_lowers() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(
        &session,
        "air_tanh_neg.fab",
        TANH_NEG_BACKWARD_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("tanh/neg backward should analyze cleanly");
    let lowered = expect_codegen_ok(
        lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit),
        "tanh/neg backward should lower after bundle application",
    );
    let names: Vec<String> = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|f| {
            f.name
                .map(|symbol| lowered.interner.resolve(symbol).to_owned())
        })
        .collect();
    assert!(
        names.iter().any(|name| name == "gate_backward"),
        "tanh/neg backward companion must be installed; got functions: {names:?}"
    );
}

// ── sigmoid: admitted by name, expanded through the stable tanh identity ──
//
// `x.sigmoid()` lowers as `0.5 * (1.0 + tanh(0.5 * x))`, the identity the
// MIR lane uses: no `exp(-x)` is ever built, so large negative logits cannot
// overflow and large positive ones cannot divide by zero.

const SIGMOID_SOURCE: &str = r#"
@ radix lane "air"
functio gate(tf32[2, 3] x) → tf32[2, 3] {
    redde x.sigmoid()
}
"#;

#[test]
fn air_lower_expands_sigmoid_through_the_tanh_identity() {
    let air = lower_air(SIGMOID_SOURCE);
    assert_eq!(
        tensor_op_bindings(&air, AirTensorOp::Tanh).len(),
        1,
        "sigmoid must lower through exactly one AirTensorOp::Tanh"
    );
    assert_eq!(
        tensor_op_bindings(&air, AirTensorOp::Mul).len(),
        2,
        "sigmoid scales its input by 0.5 and its result by 0.5"
    );
    assert_eq!(
        tensor_op_bindings(&air, AirTensorOp::Add).len(),
        1,
        "sigmoid shifts tanh by one"
    );
    // The stable identity never builds `exp(-x)`: a large negative logit must
    // not overflow, and a large positive one must not divide by zero.
    assert!(
        tensor_op_bindings(&air, AirTensorOp::Exp).is_empty(),
        "sigmoid must not lower through AirTensorOp::Exp"
    );
    assert!(
        tensor_op_bindings(&air, AirTensorOp::Neg).is_empty(),
        "sigmoid must not lower through AirTensorOp::Neg"
    );
}

/// A sigmoid primal with a reverse-AD companion annotation: companion
/// generation, MIR lowering and validation must all succeed.
const SIGMOID_BACKWARD_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "gate_backward"
functio gate(tf32[2, 3] x, tf32[2, 3] y) → fractus {
    redde (0.5 * x.sigmoid() + (-y)).summa()
}

incipit {
    sit lista<f32> flat ← [40.0, -40.0, 2.0, 0.5, -0.75, 1.5]
    sit tensor<f32, [2, 3]> x ← flat ↦ tensor<f32, [2, 3]>
    sit tensor<f32, [2, 3]> y ← flat ↦ tensor<f32, [2, 3]>
    nota gate(x, y)
    sit iuncta<tf32[2, 3], tf32[2, 3]> dx ← gate_backward(x, y, nulla, 1.0)
    nota dx[0] ↦ lista<f32>
    nota dx[1] ↦ lista<f32>
}
"#;

#[test]
fn sigmoid_backward_companion_lowers() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "air_sigmoid.fab", SIGMOID_BACKWARD_SOURCE, AnalyzeRequest::default())
        .expect("sigmoid backward should analyze cleanly");
    let lowered = expect_codegen_ok(
        lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit),
        "sigmoid backward should lower after bundle application",
    );
    let names: Vec<String> = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|f| {
            f.name
                .map(|symbol| lowered.interner.resolve(symbol).to_owned())
        })
        .collect();
    assert!(
        names.iter().any(|name| name == "gate_backward"),
        "sigmoid backward companion must be installed; got functions: {names:?}"
    );
}

#[path = "shaped_conversion_test.rs"]
mod shaped_conversion_tests;

const SCALAR_DETACH_SOURCE: &str = r#"
@ radix lane "air"
functio loss(tf32[2, 3] x) → f32 {
    redde x.summa() + x.summa().detach()
}
"#;

#[test]
fn air_lower_binds_scalar_detach_as_the_stop_gradient_node() {
    // `.detach()` is a method on float scalars too: on the scalar `summa` it lowers to
    // one stop-gradient `Detach` node, not a refused non-tensor receiver.
    let air = lower_air(SCALAR_DETACH_SOURCE);
    let function = &air.functions[0];
    let detached: Vec<&crate::air::AirBinding> = function
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::Detach, .. }))
        .collect();
    assert_eq!(detached.len(), 1, "one float-scalar `.detach()` lowers to one Detach node");
    let AirExpr::TensorOp { args, .. } = &detached[0].expr else {
        panic!("Detach binding is a TensorOp");
    };
    assert_eq!(args.len(), 1, "Detach takes its receiver alone");
    // The detached operand is the float-scalar `Sum`, not the tensor parameter.
    let operand = function
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == args[0])
        .expect("Detached operand is bound in the function body");
    assert!(
        matches!(&operand.expr, AirExpr::TensorOp { op: AirTensorOp::Sum, .. }),
        "the detached value is the scalar sum, got {:?}",
        operand.expr
    );
    assert_eq!(detached[0].ty, operand.ty, "detach keeps its operand's float scalar type");
}

const TENSOR_ABS_DETACH_SOURCE: &str = r#"
@ radix lane "air"
functio ste(tf32[2, 3] x) → tf32[2, 3] {
    redde x + x.abs().detach()
}
"#;

const TENSOR_ROUND_DETACH_SOURCE: &str = r#"
@ radix lane "air"
functio ste(tf32[2, 3] x) → tf32[2, 3] {
    sit tf32[2, 3] r ← x.round()
    redde x + (r - x.round()).detach()
}
"#;

#[test]
fn air_lower_binds_tensor_round_under_its_detach() {
    // Float-valued `.round()` carries the glyph marker; each call lowers to one elementwise
    // `Round` node (the marker is stripped before the name lookup).
    let air = lower_air(TENSOR_ROUND_DETACH_SOURCE);
    let function = &air.functions[0];
    let rounds: Vec<&crate::air::AirBinding> = function
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::Round, .. }))
        .collect();
    assert_eq!(rounds.len(), 2, "`.round()` lowers to one AirTensorOp::Round binding per call");
}

#[test]
fn air_lower_binds_tensor_abs_under_its_detach() {
    // `.abs()` is the ruled forward-only quantization math: on a tensor receiver it
    // lowers to one elementwise `Abs` node, here feeding a stop-gradient `Detach`.
    let air = lower_air(TENSOR_ABS_DETACH_SOURCE);
    let abs = tensor_op_bindings(&air, AirTensorOp::Abs);
    assert_eq!(abs.len(), 1, "`.abs()` lowers to exactly one AirTensorOp::Abs binding");
    let function = &air.functions[0];
    let detached: Vec<&crate::air::AirBinding> = function
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::Detach, .. }))
        .collect();
    assert_eq!(detached.len(), 1, "one `.detach()` lowers to one Detach node");
    let AirExpr::TensorOp { args, .. } = &detached[0].expr else {
        panic!("Detach binding is a TensorOp");
    };
    let operand = function
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == args[0])
        .expect("Detached operand is bound in the function body");
    assert!(
        matches!(&operand.expr, AirExpr::TensorOp { op: AirTensorOp::Abs, .. }),
        "the detached value is the `Abs` node, got {:?}",
        operand.expr
    );
    assert_eq!(detached[0].ty, operand.ty, "abs and detach keep the receiver's tensor type");
}
