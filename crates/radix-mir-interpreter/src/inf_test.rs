//! inf track U4: the runner's unbounded integer (`inf`) carrier — canonical
//! values, exact operations, comparisons and keys, conversions, stores, and
//! the resource ceilings (inf-delivery rulings 36-38, 40, 42, 45).

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use super::*;
use crate::exact_int::exact_int_binop;
use crate::inf::{
    RUNNER_INF_BIT_CEILING, RUNNER_INF_PARSE_DIGIT_CEILING, RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
    from_magnus, to_magnus,
};
use crate::value::Value;
use handroll::Magnus;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirSwitchCase, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

const INF: NumericWidth = NumericWidth::Inf;

fn big(text: &str) -> Value {
    from_magnus(Magnus::parse_decimal(text).expect("decimal"))
}

fn exact(value: &Value) -> Magnus {
    to_magnus(value).expect("integer carrier")
}

fn op(op: MirBinOp, a: &Value, b: &Value) -> Result<Value, RunnerError> {
    exact_int_binop(a, b, op, INF, Span::default()).expect("integer carriers")
}

// ---------------------------------------------------------------------------
// Canonical carrier (ruling 46): `Magnus` only beyond [i64::MIN, u64::MAX].
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Ruling 36: exact arithmetic, floor division, two's-complement bitwise ops.
// ---------------------------------------------------------------------------

#[test]
fn bounded_arithmetic_evaluates_exact_past_64_bits_until_store() {
    // Issue #5622: host integer arithmetic evaluates exact values across arbitrary
    // static widths and enforces width/policy only at the destination store.
    let sum = exact_int_binop(
        &Value::UInt(u64::MAX),
        &Value::UInt(u64::MAX),
        MirBinOp::Add,
        NumericWidth::UnsignedBits(128),
        Span::default(),
    )
    .expect("integer carriers")
    .expect("u64::MAX + u64::MAX evaluates exact without mid-expression trap");
    let avg = exact_int_binop(
        &sum,
        &Value::Int(2),
        MirBinOp::Div,
        NumericWidth::UnsignedBits(128),
        Span::default(),
    )
    .expect("integer carriers")
    .expect("exact quotient");
    assert_eq!(avg, Value::UInt(u64::MAX));
}

// ---------------------------------------------------------------------------
// Ruling 45: the resource ceilings.
// ---------------------------------------------------------------------------

#[test]
fn a_runaway_shift_is_a_resource_fault_with_its_own_identity() {
    let error = op(MirBinOp::Shl, &Value::Int(1), &Value::Int(4_000_000_000)).expect_err("ceiling");
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
    assert_eq!(error.arg("operation"), Some("shift"));
    // A count beyond u64 is refused the same way, without allocating.
    let error = op(
        MirBinOp::Shl,
        &Value::Int(1),
        &big("100000000000000000000000000000"),
    )
    .expect_err("count beyond u64");
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
    // Right shifts never grow.
    op(
        MirBinOp::Shr,
        &Value::Int(1),
        &big("100000000000000000000000000000"),
    )
    .expect("shr");
}

#[test]
fn the_bit_ceiling_admits_its_limit_and_refuses_one_bit_more() {
    let limit = RUNNER_INF_BIT_CEILING - 1;
    let largest = op(MirBinOp::Shl, &Value::Int(1), &Value::UInt(limit)).expect("2^(2^31 - 1)");
    assert_eq!(exact(&largest).bit_len(), RUNNER_INF_BIT_CEILING);
    let error = op(MirBinOp::Shl, &Value::Int(1), &Value::UInt(limit + 1)).expect_err("one more");
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
    // `+` and `-` are post-checked: the sum of two ceiling-sized values is refused.
    let error = op(MirBinOp::Add, &largest, &largest).expect_err("sum past the ceiling");
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
}

#[test]
fn a_multiplication_past_the_work_ceiling_is_refused_before_it_runs() {
    let wide = op(MirBinOp::Shl, &Value::Int(1), &Value::UInt(1 << 20)).expect("2^(2^20)");
    // 2^15 limbs each: 2^30 limb products, past the 2^27 work ceiling.
    let error = op(MirBinOp::Mul, &wide, &wide).expect_err("work ceiling");
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
    assert_eq!(error.arg("operation"), Some("multiplication"));
}

/// Run a one-function program whose entry block switches on a constant subject. Case targets
/// return distinct `Int` markers and the default block a third, so the taken edge — or the
/// refusal — is observable in the runner's result state.
fn run_switch(
    subject: MirConstant,
    cases: Vec<MirSwitchCase>,
) -> (Option<Value>, Vec<RunnerError>) {
    let types = TypeTable::new();
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let span = Span::default();
    let block = |id: u32, kind: MirTerminatorKind| MirBlock {
        id: MirBlockId(id),
        statements: vec![],
        terminator: MirTerminator { kind, span },
        span,
    };
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![
            block(
                0,
                MirTerminatorKind::Switch {
                    value: MirOperand::Constant(subject),
                    cases,
                    default: MirBlockId(3),
                },
            ),
            block(
                1,
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
            ),
            block(
                2,
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(2)))),
            ),
            block(
                3,
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(3)))),
            ),
        ],
        return_ty: MirType::semantic(types.primitive(Primitive::Int)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.run_until_depth(0);
    (runner.return_value.clone(), runner.errors.clone())
}

#[test]
fn an_oversized_magnus_constant_is_refused_before_parsing() {
    with_runner(
        |types| vec![types.primitive(Primitive::Void)],
        |runner, _, _| {
            let digits = "1".repeat(RUNNER_INF_PARSE_DIGIT_CEILING + 1);
            let error = runner
                .eval_constant(&MirConstant::Magnus(digits), Span::default())
                .expect_err("an over-ceiling constant is refused before parsing");
            assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
            assert_eq!(error.arg("operation"), Some("magnus constant"));
            // The sign is not a digit; the signed token is held to the same bound.
            let signed = format!("-{}", "1".repeat(RUNNER_INF_PARSE_DIGIT_CEILING + 1));
            let error = runner
                .eval_constant(&MirConstant::Magnus(signed), Span::default())
                .expect_err("an over-ceiling signed constant is refused");
            assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
        },
    )
}

#[test]
fn an_in_limit_magnus_constant_evaluates_through_the_canonical_carrier() {
    with_runner(
        |types| vec![types.primitive(Primitive::Void)],
        |runner, _, _| {
            let beyond = runner
                .eval_constant(
                    &MirConstant::Magnus("18446744073709551616".to_owned()),
                    Span::default(),
                )
                .expect("an in-limit constant parses");
            assert_eq!(beyond, big("18446744073709551616"));
            let long = format!("1{}", "0".repeat(999));
            let value = runner
                .eval_constant(&MirConstant::Magnus(long.clone()), Span::default())
                .expect("a 1000-digit constant parses in full");
            assert_eq!(value, big(&long));
        },
    )
}

#[test]
fn an_oversized_magnus_switch_case_is_a_resource_fault() {
    // The subject is a `Magnus` carrier, so the oversized case reaches the
    // comparison path rather than being dismissed by a carrier mismatch.
    let (value, errors) = run_switch(
        MirConstant::Magnus("18446744073709551616".to_owned()),
        vec![
            MirSwitchCase {
                value: MirConstant::Magnus("1".repeat(RUNNER_INF_PARSE_DIGIT_CEILING + 1)),
                target: MirBlockId(1),
            },
            MirSwitchCase {
                value: MirConstant::Magnus("17".to_owned()),
                target: MirBlockId(2),
            },
        ],
    );
    assert!(
        value.is_none(),
        "the run must fail, not fall through to a later case or the default: {value:?}"
    );
    let [error] = &errors[..] else {
        panic!("exactly one resource fault, got {errors:?}");
    };
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
    assert_eq!(error.arg("operation"), Some("magnus constant"));
}

#[test]
fn an_in_limit_magnus_switch_case_matches_and_falls_through() {
    // A matching case takes its own edge even after an earlier non-match.
    let (value, errors) = run_switch(
        MirConstant::Magnus("18446744073709551616".to_owned()),
        vec![
            MirSwitchCase {
                value: MirConstant::Magnus("17".to_owned()),
                target: MirBlockId(2),
            },
            MirSwitchCase {
                value: MirConstant::Magnus("18446744073709551616".to_owned()),
                target: MirBlockId(1),
            },
        ],
    );
    assert_eq!(value, Some(Value::Int(1)));
    assert!(errors.is_empty(), "{errors:?}");
    // An unmatched in-limit case simply does not match: the default runs.
    let (value, errors) = run_switch(
        MirConstant::Magnus("17".to_owned()),
        vec![MirSwitchCase {
            value: MirConstant::Magnus("18446744073709551616".to_owned()),
            target: MirBlockId(1),
        }],
    );
    assert_eq!(value, Some(Value::Int(3)));
    assert!(errors.is_empty(), "{errors:?}");
}

// ---------------------------------------------------------------------------
// Ruling 37: exact comparison, equality, hashing, ordering.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Ruling 40: the conversion row helpers.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Conversions and stores through a runner.
// ---------------------------------------------------------------------------

fn with_runner<T>(
    types_in: impl FnOnce(&mut TypeTable) -> Vec<radix_types::TypeId>,
    body: impl FnOnce(&mut Runner<'_, crate::host::BufferHost>, &[radix_types::TypeId], &Interner) -> T,
) -> T {
    let mut types = TypeTable::new();
    let ids = types_in(&mut types);
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(ids[0]),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    body(&mut runner, &ids, &interner)
}

// ---------------------------------------------------------------------------
// U8a: `inf` <-> `valor` and any-length JSON integer tokens (ruling 40).
// ---------------------------------------------------------------------------
