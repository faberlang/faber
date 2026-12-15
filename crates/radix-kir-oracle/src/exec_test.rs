//! The exact integer operations at the edges of the carrier's envelope.

use super::*;

fn exact_int(op: ArithOp, x: i128, y: i128) -> Result<i128, String> {
    match int_arith(op, x, y) {
        Ok(Value::Int(value)) => Ok(value),
        Ok(other) => Err(format!("{other:?}")),
        Err(Stop::Fault(FaultKind::Trap(NumericError::OutsideEnvelope { .. }))) => {
            Err("outside the envelope".to_owned())
        }
        Err(Stop::Fault(kind)) => Err(format!("fault {kind:?}")),
        Err(Stop::Error(error)) => Err(error.to_string()),
    }
}

fn rem(x: i128, y: i128) -> Result<i128, String> {
    exact_int(ArithOp::Rem, x, y)
}

/// Arithmetic accepts signed overflow while the exact result remains in the
/// ruling 17 envelope, and traps only when the result leaves that envelope.
#[test]
fn signed_overflow_inside_the_integer_envelope_is_exact() {
    let top = i128::from(i64::MAX);
    assert_eq!(exact_int(ArithOp::Add, top, 1), Ok(top + 1));
    assert_eq!(
        exact_int(ArithOp::Div, top + 1, 2),
        Ok(4_611_686_018_427_387_904)
    );

    let high = i128::from(u64::MAX);
    assert_eq!(
        exact_int(ArithOp::Add, high, 1),
        Err("outside the envelope".to_owned())
    );
    assert_eq!(
        exact_int(ArithOp::Sub, i128::from(i64::MIN), 1),
        Err("outside the envelope".to_owned())
    );
}

/// The remainder takes the divisor's sign and satisfies `x = y * floor + r`,
/// including where `y * floor` is not representable.
#[test]
fn a_remainder_at_the_envelope_edges_is_the_floored_remainder() {
    let (low, high) = (i128::from(i64::MIN), i128::from(u64::MAX));
    // x = y * floor(x / y) + r, with r of the divisor's sign.
    assert_eq!(rem(high, -2), Ok(-1));
    assert_eq!(rem(high, 2), Ok(1));
    assert_eq!(rem(low, 2), Ok(0));
    assert_eq!(rem(low, -2), Ok(0));
    assert_eq!(rem(-1, low), Ok(-1));
    assert_eq!(rem(0, low), Ok(0));
    // The quotient here does not fit, the remainder does: -1, the divisor's
    // sign.
    assert_eq!(rem(high, low), Ok(-1));
    assert_eq!(rem(low, low + 1), Ok(-1));
    assert_eq!(rem(low, high), Ok(high >> 1));
    assert_eq!(rem(high, high), Ok(0));
    assert_eq!(rem(high, -1), Ok(0));
    // Operands past the envelope are not program values: a remainder formed
    // from them faults rather than becoming an out-of-envelope value.
    assert_eq!(rem(1, i128::MIN), Err("outside the envelope".to_owned()));
    assert_eq!(
        rem(i128::MIN, i128::MAX),
        Err("outside the envelope".to_owned())
    );
    // The small cases keep their meaning.
    for (x, y, want) in [(7, 2, 1), (-7, 2, 1), (7, -2, -1), (-7, -2, -1), (6, -3, 0)] {
        assert_eq!(rem(x, y), Ok(want), "{x} % {y}");
    }
    assert!(rem(5, 0).is_err());
}

/// Table guard: the oracle's not-yet constructor names its own variant, so a
/// gap stays distinguishable from a permanently unsupported construct.
#[test]
fn not_yet_errors_use_the_not_yet_variant() {
    for (error, is_gap) in [
        (not_yet("non-scalar arrays"), true),
        (impossible("non-scalar arrays"), false),
    ] {
        assert_eq!(
            matches!(error, OracleError::NotYet { .. }),
            is_gap,
            "{error:?}"
        );
    }
}

#[test]
fn legalized_infinite_loop_obeys_the_step_limit() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{KernelTier, Launch, Size, Target};

    let target = Target::metal();
    let mut kernel = KernelBuilder::new("limited_loop");
    kernel.loop_(|kernel| {
        kernel.bind(Expr::u32(1));
    });
    let mut builder = ProgramBuilder::new("limited_loop", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let mut memory = Memory::new();
    let limit = 8;
    assert_eq!(
        run_legalized_with(
            &program,
            &target,
            &mut memory,
            Config {
                step_limit: limit,
                ..Config::default()
            },
        ),
        Err(OracleError::StepLimit { limit })
    );
}

/// A legalized program must not leave its declared carrier. A hand-built,
/// unlegalized `i64::MAX + 1` has no check of its own, so the oracle reports
/// the offending carrier instead of silently returning 2^63.
#[test]
fn legalized_arithmetic_that_leaves_its_carrier_is_an_oracle_error() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, Size, Target};

    let target = Target::metal();
    let mut kernel = KernelBuilder::new("carrier_overflow");
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    kernel.store(
        out.at(Expr::u32(0)),
        Expr::arith(
            ArithOp::Add,
            Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                value: i128::from(i64::MAX),
            }),
            Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                value: 1,
            }),
        ),
    );
    let mut builder = ProgramBuilder::new("carrier_overflow", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    assert_eq!(
        run_inner(&program, &mut memory, Config::default(), true),
        Err(OracleError::CarrierOverflow {
            carrier: ScalarType::I64
        })
    );
}

#[test]
fn scheduler_store_frame_captures_operands_before_write() {
    let mut memory = Memory::new();
    let mut private = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 2));
    let mut scratch = Memory::new();
    let mut vars = BTreeMap::from([(VarId(0), Value::Int(0)), (VarId(1), Value::Int(7))]);
    let mut var_types = BTreeMap::new();
    let mut steps = 0;
    let bindings = NamedExtents::new();
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10,
        reference: false,
        legalized: false,
    };
    let target = Place::Shared {
        array: "s".into(),
        index: Box::new(Expr::Var(VarId(0))),
    };
    let value = Expr::Var(VarId(1));
    let frame = StoreFrame::Index {
        target: &target,
        value: &value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
    };
    let frame = frame.step(&mut lane).ok().flatten().expect("index phase");
    lane.vars.insert(VarId(0), Value::Int(1));
    let frame = frame.step(&mut lane).ok().flatten().expect("value phase");
    lane.vars.insert(VarId(1), Value::Int(9));
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(0).unwrap(),
        Value::Int(0)
    );
    assert!(matches!(frame.step(&mut lane), Ok(None)));
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(0).unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(1).unwrap(),
        Value::Int(0)
    );

    // An invalid index fails before the missing value is inspected or written.
    lane.vars.insert(VarId(0), Value::Bool(true));
    lane.vars.remove(&VarId(1));
    let frame = StoreFrame::Index {
        target: &target,
        value: &value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
    };
    assert!(matches!(
        frame.step(&mut lane),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(0).unwrap(),
        Value::Int(7)
    );
}

#[test]
fn scheduler_binding_frame_captures_value_and_preserves_error_order() {
    let mut memory = Memory::new();
    let mut private = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 2));
    let mut scratch = Memory::new();
    let mut vars = BTreeMap::from([(VarId(0), Value::Int(0)), (VarId(1), Value::Int(7))]);
    let mut var_types = BTreeMap::new();
    let mut steps = 0;
    let bindings = NamedExtents::new();
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10,
        reference: false,
        legalized: false,
    };
    let expr = Expr::Var(VarId(1));
    let frame = BindingFrame::Eval {
        var: VarId(2),
        value: &expr,
        assign: false,
    };
    let frame = frame
        .step(&mut lane)
        .ok()
        .flatten()
        .expect("evaluation phase");
    lane.vars.insert(VarId(1), Value::Int(9));
    assert!(!lane.vars.contains_key(&VarId(2)));
    assert!(matches!(frame.step(&mut lane), Ok(None)));
    assert_eq!(lane.vars.get(&VarId(2)), Some(&Value::Int(7)));

    // Evaluation faults before checking whether the assignment target exists.
    let missing = Expr::Var(VarId(3));
    let frame = BindingFrame::Eval {
        var: VarId(4),
        value: &missing,
        assign: true,
    };
    assert!(matches!(
        frame.step(&mut lane),
        Err(Stop::Error(OracleError::UndefinedVariable(VarId(3))))
    ));
    let frame = BindingFrame::Eval {
        var: VarId(4),
        value: &expr,
        assign: true,
    };
    let frame = frame
        .step(&mut lane)
        .ok()
        .flatten()
        .expect("evaluation phase");
    assert!(matches!(
        frame.step(&mut lane),
        Err(Stop::Error(OracleError::UndefinedVariable(VarId(4))))
    ));
}

// ---- resumable expression tasks over actual KIR ----

/// A lane over the given memory and variables: shared `s` (4 u32 cells), no
/// kernel params, one workgroup lane.
fn scheduler_expr_lane<R>(
    memory: &mut Memory,
    vars: &mut BTreeMap<VarId, Value>,
    run: impl FnOnce(&mut Lane<'_>) -> R,
) -> R {
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut var_types = BTreeMap::new();
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10_000,
        reference: false,
        legalized: false,
    };
    run(&mut lane)
}

/// The frame's result for `expr` when the scheduler never has to resolve a
/// suspension: `Err` if the frame suspends anyway, so the battery in
/// [`scheduler_expr_unsuspended_completion_matches_lane_eval`] cannot pass by
/// silently delivering made-up values.
fn scheduler_expr_unsuspended(
    memory: &mut Memory,
    expr: &Expr,
    vars: &mut BTreeMap<VarId, Value>,
) -> Result<Value, Stop> {
    scheduler_expr_lane(memory, vars, |lane| {
        let mut frame = ExprFrame::new(expr);
        match frame.resume(lane) {
            Ok(None) => frame
                .result()
                .ok_or_else(|| mismatch("a completed expression has no result")),
            Ok(Some(wait)) => Err(mismatch(format!(
                "a collective-free expression suspended at path {:?}",
                wait.path
            ))),
            Err(stop) => Err(stop),
        }
    })
}

fn scheduler_expr_vars() -> BTreeMap<VarId, Value> {
    BTreeMap::from([
        (VarId(0), Value::Int(7)),
        (VarId(1), Value::Int(3)),
        (VarId(2), Value::Bool(true)),
        (VarId(3), Value::Bool(false)),
    ])
}

/// What a frame run produced, rendered so direct and resumed outcomes can be
/// compared: a value, or the fault/error named (neither `Stop` nor its
/// variants are `PartialEq`).
fn scheduler_expr_outcome(result: Result<&Value, &Stop>) -> Result<Value, String> {
    match result {
        Ok(value) => Ok(value.clone()),
        Err(Stop::Error(error)) => Err(format!("error {error:?}")),
        Err(Stop::Fault(kind)) => Err(format!("fault {kind:?}")),
    }
}

/// A collective-free expression must complete with exactly what `Lane::eval`
/// computes: results, conversions, and the fault or error an operand raises.
#[test]
fn scheduler_expr_unsuspended_completion_matches_lane_eval() {
    use radix_kir::build::expr as eb;
    use radix_kir::param::AlignFact;
    use radix_kir::types::AccessWidth;

    let mut memory = Memory::new().with_buffer("buf", Buffer::zeroed(ScalarType::I32, 8));
    memory
        .buffers
        .get_mut("buf")
        .expect("buf bound")
        .write(1, &Value::Int(5), StorePolicy::Plain)
        .expect("in bounds");
    let shared_pair = eb::load(eb::shared_at("s", Expr::u32(1)));
    let wide_pair = eb::load_wide(
        eb::shared_at("s", Expr::u32(0)),
        AccessWidth::W2,
        AlignFact::Element,
    );
    let cases = [
        Expr::u32(3),
        eb::add(eb::var(VarId(0)), eb::var(VarId(1))),
        eb::div(eb::var(VarId(0)), eb::var(VarId(1))),
        eb::rem(
            eb::lit_int(ScalarType::I64, -7),
            eb::lit_int(ScalarType::I64, 2),
        ),
        eb::fma(eb::lit_f32(2.0), eb::lit_f32(3.0), eb::lit_f32(0.5)),
        eb::eq(eb::var(VarId(0)), eb::var(VarId(1))),
        eb::lt(eb::lit_f64(1.5), eb::lit_f64(2.5)),
        eb::select(eb::var(VarId(2)), eb::var(VarId(0)), eb::var(VarId(1))),
        eb::select(eb::var(VarId(3)), eb::var(VarId(0)), eb::var(VarId(1))),
        eb::convert(eb::var(VarId(0)), ScalarType::F32),
        eb::convert_with(
            eb::lit_f32(2.75),
            ScalarType::I32,
            StorePolicy::Trapping,
            Rounding::TowardZero,
        ),
        eb::neg(eb::var(VarId(0))),
        eb::not(eb::var(VarId(3))),
        eb::math1(MathFn::Abs, eb::lit_f32(-2.5)),
        eb::math2(MathFn::Pow, eb::lit_f32(2.0), eb::lit_f32(3.0)),
        eb::math2(MathFn::Fmod, eb::lit_f64(7.0), eb::lit_f64(3.0)),
        eb::decimal(
            DecimalOp::Sub,
            vec![
                eb::decimal(DecimalOp::FromInt, vec![Expr::u32(7)]),
                eb::decimal(DecimalOp::FromInt, vec![Expr::u32(3)]),
            ],
        ),
        eb::decimal(
            DecimalOp::Div,
            vec![
                eb::decimal(DecimalOp::FromInt, vec![Expr::u32(7)]),
                eb::decimal(DecimalOp::FromInt, vec![Expr::u32(2)]),
            ],
        ),
        eb::decimal(
            DecimalOp::Sqrt,
            vec![eb::decimal(DecimalOp::FromInt, vec![Expr::u32(2)])],
        ),
        eb::decimal(DecimalOp::Sub, vec![Expr::u32(1), eb::lit_f32(2.0)]),
        shared_pair.clone(),
        eb::extract(wide_pair.clone(), 1),
        eb::dot(wide_pair.clone(), wide_pair.clone(), AccessWidth::W2),
        eb::mul_hi(eb::var(VarId(0)), eb::var(VarId(1))),
        eb::int_dot(
            eb::lit_u32(u32::from(0x0302_0100_u32)),
            eb::lit_u32(u32::from(0x0706_0504_u32)),
            eb::lit_int(ScalarType::I32, 10),
            false,
            false,
        ),
        eb::bitcast(eb::lit_f32(1.0), ScalarType::U32),
        eb::float_from_bits(eb::lit_u32(0x3c00), radix_kir::ir::FloatBits::Half),
        eb::float_to_bits(eb::lit_f32(1.0), radix_kir::ir::FloatBits::Half),
        eb::overflows(
            radix_kir::ir::WordOp::Add,
            ScalarType::U8,
            eb::lit_int(ScalarType::U8, 250),
            eb::lit_int(ScalarType::U8, 10),
        ),
        // Operand faults and errors surface identically.
        eb::div(Expr::u32(1), Expr::u32(0)),
        eb::var(VarId(9)),
        eb::load(eb::shared_at("nope", Expr::u32(0))),
        eb::shl(eb::var(VarId(0)), eb::lit_int(ScalarType::U32, -1)),
    ];
    for (index, expr) in cases.iter().enumerate() {
        let direct = scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
            lane.eval(expr)
        });
        let resumed = scheduler_expr_unsuspended(&mut memory, expr, &mut scheduler_expr_vars());
        assert_eq!(
            scheduler_expr_outcome(direct.as_ref()),
            scheduler_expr_outcome(resumed.as_ref()),
            "case {index}: {expr:?}"
        );
    }
}

/// Evaluation order is observable through which operand's fault or error
/// surfaces first; the frame must raise the same one.
#[test]
fn scheduler_expr_operand_order_and_faults_match_lane_eval() {
    use radix_kir::build::expr as eb;

    let mut memory = Memory::new();
    let cases = [
        eb::add(eb::div(Expr::u32(1), Expr::u32(0)), eb::var(VarId(9))),
        eb::add(eb::var(VarId(9)), eb::div(Expr::u32(1), Expr::u32(0))),
        eb::sub(
            eb::var(VarId(4)),
            eb::load(eb::shared_at("gone", Expr::u32(0))),
        ),
    ];
    for (index, expr) in cases.iter().enumerate() {
        let direct = scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
            lane.eval(expr)
        });
        let resumed = scheduler_expr_unsuspended(&mut memory, expr, &mut scheduler_expr_vars());
        assert_eq!(
            scheduler_expr_outcome(direct.as_ref()),
            scheduler_expr_outcome(resumed.as_ref()),
            "case {index}: {expr:?}"
        );
    }
}

/// Each operand is checked before the next operand can fault or suspend.
#[test]
fn scheduler_expr_operand_validation_precedes_later_children() {
    use radix_kir::build::expr as eb;
    use radix_kir::ir::WordOp;

    let constructors: [fn(Expr, Expr) -> Expr; 5] = [
        |a, b| eb::int_dot(a, b, Expr::u32(0), false, false),
        |a, b| eb::int_dot(Expr::u32(1), a, b, false, false),
        eb::mul_hi,
        |a, b| eb::word(WordOp::Add, ScalarType::U32, a, b),
        |a, b| eb::overflows(WordOp::Add, ScalarType::U32, a, b),
    ];
    let mut memory = Memory::new();
    for (index, make) in constructors.iter().enumerate() {
        // IntDot also rejects integers outside the u32 range, not just non-integers.
        let invalids = [eb::lit_bool(true), eb::lit_int(ScalarType::I64, -1)];
        for invalid in invalids.into_iter().take(if index < 2 { 2 } else { 1 }) {
            let faulting = make(invalid.clone(), eb::div(Expr::u32(1), Expr::u32(0)));
            let direct = scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
                lane.eval(&faulting)
            });
            let expected = scheduler_expr_outcome(direct.as_ref());
            assert!(expected.is_err(), "case {index}");
            let resumed =
                scheduler_expr_unsuspended(&mut memory, &faulting, &mut scheduler_expr_vars());
            assert_eq!(
                scheduler_expr_outcome(resumed.as_ref()),
                expected,
                "fault case {index}"
            );

            let suspending = make(invalid, Expr::SubgroupLane);
            let resumed =
                scheduler_expr_unsuspended(&mut memory, &suspending, &mut scheduler_expr_vars());
            assert_eq!(
                scheduler_expr_outcome(resumed.as_ref()),
                expected,
                "suspension case {index}"
            );
        }
    }

    // Valid delivered operands survive the next suspension and still produce
    // the same result as direct evaluation for every affected operation.
    for (index, make) in constructors.iter().enumerate() {
        let expr = make(Expr::SubgroupLane, Expr::SubgroupWidth);
        let direct_expr = make(Expr::u32(3), Expr::u32(4));
        scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
            let expected = lane.eval(&direct_expr).expect("direct evaluation");
            let mut frame = ExprFrame::new(&expr);
            let first = frame
                .resume(lane)
                .expect("first resume")
                .expect("first wait");
            assert_eq!(first.path, vec![if index == 1 { 1 } else { 0 }]);
            frame.deliver(Value::Int(3));
            let second = frame
                .resume(lane)
                .expect("second resume")
                .expect("second wait");
            assert_eq!(second.path, vec![if index == 1 { 2 } else { 1 }]);
            frame.deliver(Value::Int(4));
            assert!(matches!(frame.resume(lane), Ok(None)));
            assert_eq!(frame.result(), Some(expected), "case {index}");
        });
    }

    // A value delivered by the scheduler must also be validated before the
    // following child is reached; the first IntDot operand remains retained.
    let expr = eb::int_dot(
        Expr::u32(1),
        Expr::SubgroupLane,
        Expr::SubgroupWidth,
        false,
        false,
    );
    scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
        let mut frame = ExprFrame::new(&expr);
        let wait = frame.resume(lane).expect("first resume").expect("wait");
        assert_eq!(wait.path, vec![1]);
        frame.deliver(Value::Int(-1));
        let actual = frame.resume(lane);
        let direct = lane.eval(&eb::int_dot(
            Expr::u32(1),
            eb::lit_int(ScalarType::I64, -1),
            eb::var(VarId(9)),
            false,
            false,
        ));
        assert_eq!(
            scheduler_expr_outcome(actual.as_ref().map(|_| &Value::Int(0))),
            scheduler_expr_outcome(direct.as_ref())
        );
    });
}

/// `&&` and `||` skip the right operand in the frame too — and with it any
/// suspension inside that operand.
#[test]
fn scheduler_expr_short_circuit_skips_right_operand_and_suspension() {
    use radix_kir::build::expr as eb;

    let mut memory = Memory::new();
    // Parity with `Lane::eval` on the faulting right operand it never touches.
    let cases = [
        eb::and(eb::lit_bool(false), eb::div(Expr::u32(1), Expr::u32(0))),
        eb::or(eb::lit_bool(true), eb::div(Expr::u32(1), Expr::u32(0))),
        eb::and(eb::lit_bool(true), eb::lit_bool(false)),
    ];
    for (index, expr) in cases.iter().enumerate() {
        let direct = scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
            lane.eval(expr)
        });
        let resumed = scheduler_expr_unsuspended(&mut memory, expr, &mut scheduler_expr_vars());
        assert_eq!(
            scheduler_expr_outcome(direct.as_ref()),
            scheduler_expr_outcome(resumed.as_ref()),
            "case {index}: {expr:?}"
        );
    }

    // A suspension on the taken branch only: the skipped shuffle never asks
    // the scheduler for a value and its dividing-by-zero operand never faults.
    let skipped = eb::and(
        eb::lit_bool(false),
        eb::subgroup_shuffle(eb::div(Expr::u32(1), Expr::u32(0)), Expr::u32(0)),
    );
    let mut vars = scheduler_expr_vars();
    assert_eq!(
        scheduler_expr_outcome(
            scheduler_expr_unsuspended(&mut memory, &skipped, &mut vars).as_ref()
        ),
        Ok(Value::Bool(false))
    );
}

/// The frame reports the structural path of each suspension, in evaluation
/// order, with the operands it retained; delivery resumes exactly once per
/// wait, and values kept on the stack survive later variable changes.
#[test]
fn scheduler_expr_nested_suspension_sites_report_structural_paths() {
    use radix_kir::build::expr as eb;

    let mut memory = Memory::new();
    // Two sibling sites: the shuffle at path [0] suspends first, then the
    // broadcast at [1].
    let siblings = eb::add(
        eb::subgroup_shuffle(eb::var(VarId(0)), eb::var(VarId(1))),
        eb::subgroup_broadcast(eb::var(VarId(0)), Expr::u32(0)),
    );
    let mut vars = scheduler_expr_vars();
    scheduler_expr_lane(&mut memory, &mut vars, |lane| {
        let mut frame = ExprFrame::new(&siblings);
        let wait = frame.resume(lane).expect("first resume").expect("a wait");
        assert_eq!(wait.path, vec![0]);
        assert_eq!(wait.occurrence, 0);
        // The operands are retained in the frame: what the scheduler sees at
        // the wait is what the expression evaluated, whatever happens next.
        assert_eq!(wait.operands, vec![Value::Int(7), Value::Int(3)]);
        frame.deliver(Value::Int(42));
        let wait = frame.resume(lane).expect("second resume").expect("a wait");
        assert_eq!(wait.path, vec![1]);
        assert_eq!(wait.operands, vec![Value::Int(7), Value::Int(0)]);
        frame.deliver(Value::Int(50));
        assert!(matches!(frame.resume(lane), Ok(None)));
        assert_eq!(frame.result(), Some(Value::Int(92)));
    });

    // A site nested inside another site's operand: the inner shuffle at
    // [0, 1] suspends first, the enclosing broadcast at [] last.
    let nested = eb::subgroup_broadcast(
        eb::add(
            eb::var(VarId(0)),
            eb::subgroup_shuffle(eb::var(VarId(1)), Expr::u32(1)),
        ),
        Expr::u32(0),
    );
    let mut vars = scheduler_expr_vars();
    scheduler_expr_lane(&mut memory, &mut vars, |lane| {
        let mut frame = ExprFrame::new(&nested);
        let wait = frame.resume(lane).expect("first resume").expect("a wait");
        assert_eq!(wait.path, vec![0, 1]);
        assert_eq!(wait.operands, vec![Value::Int(3), Value::Int(1)]);
        frame.deliver(Value::Int(9));
        let wait = frame.resume(lane).expect("second resume").expect("a wait");
        assert!(wait.path.is_empty());
        assert_eq!(wait.operands, vec![Value::Int(16), Value::Int(0)]);
        frame.deliver(Value::Int(16));
        assert!(matches!(frame.resume(lane), Ok(None)));
        assert_eq!(frame.result(), Some(Value::Int(16)));
    });
}

/// An operand fault surfaces as the same `Stop` the direct evaluation raises,
/// before any suspension is offered.
#[test]
fn scheduler_expr_operand_fault_precedes_suspension() {
    use radix_kir::build::expr as eb;

    let mut memory = Memory::new();
    let expr = eb::subgroup_shuffle(eb::div(Expr::u32(1), Expr::u32(0)), eb::var(VarId(9)));
    let mut vars = scheduler_expr_vars();
    scheduler_expr_lane(&mut memory, &mut vars, |lane| {
        let mut frame = ExprFrame::new(&expr);
        assert!(matches!(
            frame.resume(lane),
            Err(Stop::Fault(FaultKind::DivideByZero))
        ));
    });
}

// ---- resumable statement and structured-control frames over actual KIR ----

fn scheduler_frame_flow(flow: Flow) -> String {
    match flow {
        Flow::Next => "next".to_owned(),
        Flow::Break => "break".to_owned(),
        Flow::Return => "return".to_owned(),
    }
}

fn scheduler_frame_stop(stop: &Stop) -> String {
    match stop {
        Stop::Error(error) => format!("error {error:?}"),
        Stop::Fault(kind) => format!("fault {kind:?}"),
    }
}

/// Drives a block continuation to completion, delivering `lane_value` to
/// every `SubgroupLane` wait (these programs suspend nowhere else), and
/// returns the flow, the shared cells, the tick count and the final state.
#[allow(clippy::type_complexity)]
fn scheduler_frame_block_run(
    stmts: &[Stmt],
    lane_value: i128,
    step_limit: u64,
) -> (
    Result<String, String>,
    Vec<Value>,
    u64,
    BTreeMap<VarId, Value>,
    BTreeMap<VarId, Type>,
) {
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut vars = BTreeMap::new();
    let mut var_types = BTreeMap::new();
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit,
        reference: false,
        legalized: false,
    };
    let mut frame = BlockFrame::new(stmts);
    let flow = loop {
        match frame.resume(&mut lane) {
            Ok(FrameProgress::Done(flow)) => break Ok(scheduler_frame_flow(flow)),
            Ok(FrameProgress::Wait(wait)) => {
                assert!(
                    matches!(wait.node, Expr::SubgroupLane),
                    "unexpected suspension site"
                );
                frame
                    .deliver(Value::Int(lane_value))
                    .expect("the wait accepts a delivery");
            }
            Ok(FrameProgress::Pause) => panic!("unarmed frame paused"),
            Err(stop) => break Err(scheduler_frame_stop(&stop)),
        }
    };
    let cells = (0..4)
        .map(|at| {
            shared
                .buffer("s")
                .expect("s bound")
                .read(at)
                .expect("in bounds")
        })
        .collect();
    (flow, cells, steps, vars, var_types)
}

/// Every leaf statement continuation performs exactly what `Lane::stmt`
/// performs from the same fresh state: effects, order, ticks, flows and the
/// fault or error named — the refusals included.
#[test]
fn scheduler_frame_leaf_statements_match_lane_stmt() {
    use radix_kir::build::expr as eb;
    use radix_kir::ir::FaultRecord;

    let start_vars = BTreeMap::from([(VarId(0), Value::Int(7)), (VarId(1), Value::Int(3))]);
    let start_types = BTreeMap::from([(VarId(1), Type::Scalar(ScalarType::U32))]);
    let statements: Vec<Stmt> = vec![
        Stmt::Let {
            var: VarId(5),
            value: eb::add(Expr::u32(2), Expr::u32(3)),
        },
        Stmt::Var {
            var: VarId(6),
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::Assign {
            var: VarId(1),
            value: eb::add(Expr::Var(VarId(0)), Expr::u32(1)),
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(1)),
            value: Expr::Var(VarId(0)),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Store {
            target: eb::shared_at("s", eb::add(Expr::u32(1), Expr::u32(1))),
            value: eb::add(Expr::Var(VarId(0)), Expr::Var(VarId(1))),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Break,
        Stmt::Return,
        Stmt::Fault(FaultRecord {
            code: 0x8000_0001,
            detail: None,
        }),
        Stmt::Fault(FaultRecord {
            code: 0x8000_0001,
            detail: Some(eb::add(Expr::Var(VarId(0)), Expr::Var(VarId(1)))),
        }),
        // A faulting detail and a faulting index surface before any write.
        Stmt::Fault(FaultRecord {
            code: 7,
            detail: Some(eb::div(Expr::u32(1), Expr::u32(0))),
        }),
        Stmt::Store {
            target: eb::shared_at("s", eb::div(Expr::u32(1), Expr::u32(0))),
            value: Expr::u32(9),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        // Refusals the leaf continuation shares with `Lane::stmt`.
        Stmt::Assign {
            var: VarId(9),
            value: Expr::u32(1),
        },
        Stmt::Store {
            target: eb::shared_at("gone", Expr::u32(0)),
            value: Expr::u32(1),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::If {
            cond: Expr::u32(1),
            then_block: Vec::new(),
            else_block: Vec::new(),
        },
        Stmt::Var {
            var: VarId(7),
            ty: Type::Record(radix_kir::types::Record {
                name: "r".to_owned(),
                size: 8,
                align: 8,
                fields: Vec::new(),
            }),
        },
    ];
    for stmt in &statements {
        let run = |via_frame: bool| -> (
            Result<String, String>,
            BTreeMap<VarId, Value>,
            BTreeMap<VarId, Type>,
            Vec<Value>,
            u64,
        ) {
            let mut memory = Memory::new();
            let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
            let mut private = Memory::new();
            let mut scratch = Memory::new();
            let bindings = NamedExtents::new();
            let mut vars = start_vars.clone();
            let mut var_types = start_types.clone();
            let mut steps = 0_u64;
            let mut lane = Lane {
                kernel_params: &[],
                memory: &mut memory,
                bindings: &bindings,
                thread: [0; 3],
                group: [0; 3],
                workgroup: [1; 3],
                vars: &mut vars,
                var_types: &mut var_types,
                private: &mut private,
                shared: &mut shared,
                scratch: &mut scratch,
                steps: &mut steps,
                step_limit: 10_000,
                reference: false,
                legalized: false,
            };
            let outcome = if via_frame {
                let mut frame = StmtFrame::new(stmt);
                loop {
                    match frame.resume(&mut lane) {
                        Ok(FrameProgress::Done(flow)) => {
                            break Ok(scheduler_frame_flow(flow));
                        }
                        // No collectives in these statements: a wait is a bug.
                        Ok(FrameProgress::Wait(_)) => break Err("wait".to_owned()),
                        Ok(FrameProgress::Pause) => panic!("unarmed frame paused"),
                        Err(stop) => break Err(scheduler_frame_stop(&stop)),
                    }
                }
            } else {
                match lane.stmt(stmt) {
                    Ok(flow) => Ok(scheduler_frame_flow(flow)),
                    Err(stop) => Err(scheduler_frame_stop(&stop)),
                }
            };
            let cells = (0..4)
                .map(|at| {
                    shared
                        .buffer("s")
                        .expect("s bound")
                        .read(at)
                        .expect("in bounds")
                })
                .collect();
            (outcome, vars, var_types, cells, steps)
        };
        assert_eq!(run(false), run(true), "statement {stmt:?}");
    }
}

/// A block of real KIR statements and structured control driven by the test
/// route's frames performs exactly what the production lockstep block does:
/// effects, order, ticks (17 for this program, one per statement and one per
/// loop iteration), and the completion flow.
#[test]
fn scheduler_frame_block_matches_production_group_block() {
    use radix_kir::build::expr as eb;

    let stmts: Vec<Stmt> = vec![
        Stmt::Let {
            var: VarId(5),
            value: eb::add(Expr::u32(2), Expr::u32(3)),
        },
        Stmt::Var {
            var: VarId(6),
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::Assign {
            var: VarId(6),
            value: eb::mul(Expr::u32(2), Expr::Var(VarId(5))),
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(1)),
            value: Expr::Var(VarId(6)),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        // The taken branch stores; the refused one faults.
        Stmt::If {
            cond: eb::eq(Expr::Var(VarId(5)), Expr::u32(5)),
            then_block: vec![Stmt::Store {
                target: eb::shared_at("s", Expr::u32(2)),
                value: eb::add(Expr::Var(VarId(6)), Expr::Var(VarId(5))),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
            else_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
                code: 9,
                detail: None,
            })],
        },
        // Three iterations write the loop variable and the running total.
        Stmt::For {
            var: VarId(7),
            from: Expr::u32(0),
            to: Expr::u32(3),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Assign {
                    var: VarId(6),
                    value: eb::add(Expr::Var(VarId(6)), Expr::u32(1)),
                },
                Stmt::Store {
                    target: eb::shared_at("s", Expr::Var(VarId(7))),
                    value: Expr::Var(VarId(6)),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
            ],
        },
        // One iteration, left by break.
        Stmt::Loop {
            body: vec![
                Stmt::Assign {
                    var: VarId(6),
                    value: eb::add(Expr::Var(VarId(6)), Expr::u32(10)),
                },
                Stmt::If {
                    cond: eb::eq(Expr::Var(VarId(6)), Expr::u32(23)),
                    then_block: vec![Stmt::Break],
                    else_block: Vec::new(),
                },
            ],
        },
    ];

    // The production lockstep block, one lane.
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut steps = 0_u64;
    let mut fault = None;
    let mut group = Group {
        kernel_params: &[],
        memory: &mut memory,
        shared: &mut shared,
        scratch: &mut scratch,
        bindings: &bindings,
        workgroup: [1, 1, 1],
        coordinates: [0, 0, 0],
        states: vec![State {
            vars: BTreeMap::new(),
            var_types: BTreeMap::new(),
            private: Memory::new(),
        }],
        steps: &mut steps,
        config: Config::default(),
        fault: &mut fault,
        lane_base: 0,
        subgroup_width: 1,
        legalized: false,
    };
    let flows = group
        .block(&stmts, &[0])
        .expect("the production block runs");
    assert!(matches!(flows.as_slice(), [(0, Flow::Next)]));
    let production_vars = group.states[0].vars.clone();
    let production_types = group.states[0].var_types.clone();
    let production_steps = *group.steps;
    let production_cells: Vec<Value> = (0..4)
        .map(|at| {
            group
                .shared
                .buffer("s")
                .expect("s bound")
                .read(at)
                .expect("in bounds")
        })
        .collect();
    drop(group);

    // The test route's frames, the same program from the same state.
    let (flow, cells, frame_steps, frame_vars, frame_types) =
        scheduler_frame_block_run(&stmts, 0, 10_000);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(frame_vars, production_vars);
    assert_eq!(frame_types, production_types);
    assert_eq!(production_cells, cells);
    assert_eq!(frame_steps, production_steps);
    // One tick per leaf statement plus one per loop iteration.
    assert_eq!(production_steps, 17);
    assert_eq!(production_vars.get(&VarId(5)), Some(&Value::Int(5)));
    assert_eq!(production_vars.get(&VarId(6)), Some(&Value::Int(23)));
    assert_eq!(production_vars.get(&VarId(7)), Some(&Value::Int(2)));
    assert_eq!(
        production_cells,
        vec![
            Value::Int(11),
            Value::Int(12),
            Value::Int(13),
            Value::Int(0)
        ]
    );
}

/// An empty block, an empty range and a zero step charge what the production
/// block charges: no iterations, no ticks, and the zero step refused by name
/// before any tick.
#[test]
fn scheduler_frame_empty_block_range_and_zero_step() {
    use radix_kir::build::expr as eb;

    // An empty block completes with no tick at all.
    let (flow, cells, steps, _, _) = scheduler_frame_block_run(&[], 0, 10_000);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(steps, 0);
    assert_eq!(cells, vec![Value::Int(0); 4]);

    // A range that starts past its top runs no iteration: the `for`
    // completes and the block goes on to its next statement.
    let empty_range = vec![
        Stmt::For {
            var: VarId(7),
            from: Expr::u32(2),
            to: Expr::u32(2),
            step: Size::lit(1),
            law: None,
            body: Vec::new(),
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(0)),
            value: Expr::u32(7),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    let (flow, cells, steps, _, _) = scheduler_frame_block_run(&empty_range, 0, 10_000);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(steps, 1);
    assert_eq!(cells.first(), Some(&Value::Int(7)));

    // A zero step is refused before any tick, like the production block.
    let zero_step = vec![Stmt::For {
        var: VarId(7),
        from: Expr::u32(0),
        to: Expr::u32(3),
        step: Size::lit(0),
        law: None,
        body: Vec::new(),
    }];
    let (flow, _, steps, _, _) = scheduler_frame_block_run(&zero_step, 0, 10_000);
    assert_eq!(
        flow,
        Err("error ZeroStep".to_owned()),
        "the zero step names itself"
    );
    assert_eq!(steps, 0);
}

/// Both bound expressions run before either integer conversion, matching the
/// production block even when the first value is not an integer.
#[test]
fn scheduler_frame_for_bound_evaluation_order_matches_production() {
    use radix_kir::build::expr as eb;

    let cases = [
        (
            eb::lit_bool(true),
            eb::div(Expr::u32(1), Expr::u32(0)),
            "fault DivideByZero",
        ),
        (
            eb::lit_bool(true),
            eb::lit_f32(1.0),
            "error TypeMismatch { context: \"loop needs an integer, got bool\" }",
        ),
        (
            Expr::u32(0),
            eb::lit_f32(1.0),
            "error TypeMismatch { context: \"loop needs an integer, got f32\" }",
        ),
        (
            eb::div(Expr::u32(1), Expr::u32(0)),
            Expr::Var(VarId(99)),
            "fault DivideByZero",
        ),
    ];
    for (from, to, expected) in cases {
        let stmts = vec![Stmt::For {
            var: VarId(7),
            from,
            to,
            step: Size::lit(1),
            law: None,
            body: Vec::new(),
        }];
        let mut memory = Memory::new();
        let mut shared = Memory::new();
        let mut scratch = Memory::new();
        let bindings = NamedExtents::new();
        let mut steps = 0;
        let mut fault = None;
        let mut group = Group {
            kernel_params: &[],
            memory: &mut memory,
            shared: &mut shared,
            scratch: &mut scratch,
            bindings: &bindings,
            workgroup: [1, 1, 1],
            coordinates: [0, 0, 0],
            states: vec![State {
                vars: BTreeMap::new(),
                var_types: BTreeMap::new(),
                private: Memory::new(),
            }],
            steps: &mut steps,
            config: Config::default(),
            fault: &mut fault,
            lane_base: 0,
            subgroup_width: 1,
            legalized: false,
        };
        let production = match group.block(&stmts, &[0]) {
            Err(error) => format!("error {error:?}"),
            Ok(_) => format!(
                "fault {:?}",
                group.fault.as_ref().expect("expected fault").kind
            ),
        };
        assert_eq!(production, expected);
        assert_eq!(*group.steps, 0);
        let (frame, _, frame_steps, _, _) = scheduler_frame_block_run(&stmts, 0, 100);
        assert_eq!(frame, Err(production));
        assert_eq!(frame_steps, 0);
    }
}

/// An invalid first bound is retained while the second bound suspends and can
/// still fault; when it completes, the first conversion has priority.
#[test]
fn scheduler_frame_for_bound_wait_precedes_conversion() {
    use radix_kir::build::expr as eb;

    let cases = [
        (
            eb::div(Expr::SubgroupLane, Expr::u32(0)),
            "fault DivideByZero",
        ),
        (
            Expr::SubgroupLane,
            "error TypeMismatch { context: \"loop needs an integer, got bool\" }",
        ),
    ];
    for (to, expected) in cases {
        let stmts = vec![Stmt::For {
            var: VarId(7),
            from: eb::lit_bool(true),
            to,
            step: Size::lit(1),
            law: None,
            body: Vec::new(),
        }];
        let mut memory = Memory::new();
        let mut vars = BTreeMap::new();
        scheduler_expr_lane(&mut memory, &mut vars, |lane| {
            let mut frame = BlockFrame::new(&stmts);
            assert!(
                matches!(frame.resume(lane), Ok(FrameProgress::Wait(wait)) if matches!(wait.node, Expr::SubgroupLane))
            );
            assert_eq!(*lane.steps, 0);
            frame
                .deliver(Value::Int(1))
                .expect("bound accepts delivery");
            let stop = match frame.resume(lane) {
                Err(stop) => stop,
                _ => panic!("expected a bound failure"),
            };
            assert_eq!(scheduler_frame_stop(&stop), expected);
            assert_eq!(*lane.steps, 0);
            assert!(!lane.vars.contains_key(&VarId(7)));
        });
    }
}

/// An empty uncounted loop charges one tick per iteration until the step
/// limit, exactly as the production block charges it.
#[test]
fn scheduler_frame_empty_loop_charges_the_budget_until_the_limit() {
    let stmts = vec![Stmt::Loop { body: Vec::new() }];
    let limit = 5;
    let (flow, _, _, _, _) = scheduler_frame_block_run(&stmts, 0, limit);
    assert_eq!(
        flow,
        Err(format!("error StepLimit {{ limit: {limit} }}")),
        "the empty loop exhausts the lane's budget"
    );

    // The production block reaches the same error the same way.
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut steps = 0_u64;
    let mut fault = None;
    let mut group = Group {
        kernel_params: &[],
        memory: &mut memory,
        shared: &mut shared,
        scratch: &mut scratch,
        bindings: &bindings,
        workgroup: [1, 1, 1],
        coordinates: [0, 0, 0],
        states: vec![State {
            vars: BTreeMap::new(),
            var_types: BTreeMap::new(),
            private: Memory::new(),
        }],
        steps: &mut steps,
        config: Config {
            step_limit: limit,
            ..Config::default()
        },
        fault: &mut fault,
        lane_base: 0,
        subgroup_width: 1,
        legalized: false,
    };
    assert!(matches!(
        group.block(&stmts, &[0]),
        Err(OracleError::StepLimit { limit: actual }) if actual == limit
    ));
}

/// A store keeps its evaluated index across the value's suspension (and any
/// variable change in between), writes only in its write phase, and charges
/// its statement's tick once.
#[test]
fn scheduler_frame_store_keeps_index_through_value_suspension() {
    use radix_kir::build::expr as eb;

    let stmt = Stmt::Store {
        target: eb::shared_at("s", Expr::SubgroupLane),
        value: eb::add(Expr::Var(VarId(1)), Expr::SubgroupWidth),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    };
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut vars = BTreeMap::from([(VarId(1), Value::Int(7))]);
    let mut var_types = BTreeMap::new();
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10_000,
        reference: false,
        legalized: false,
    };
    let mut frame = StmtFrame::new(&stmt);

    // The index suspends first: the tick is charged, nothing is written.
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("the index resumes") else {
        panic!("the index suspends first");
    };
    assert_eq!(wait.path, Vec::<usize>::new());
    assert!(matches!(wait.node, Expr::SubgroupLane));
    assert_eq!(*lane.steps, 1);
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(2).unwrap(),
        Value::Int(0)
    );

    // The value evaluates only after the index is kept: a change to the
    // variable it reads cannot move the index.
    lane.vars.insert(VarId(1), Value::Int(9));
    frame.deliver(Value::Int(2)).expect("the index accepts");
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("the value resumes") else {
        panic!("the value suspends next");
    };
    assert_eq!(wait.path, vec![1]);
    assert!(matches!(wait.node, Expr::SubgroupWidth));
    assert_eq!(
        *lane.steps, 1,
        "the statement's tick is never charged twice"
    );
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(2).unwrap(),
        Value::Int(0)
    );

    frame.deliver(Value::Int(4)).expect("the value accepts");
    assert!(matches!(
        frame.resume(&mut lane),
        Ok(FrameProgress::Done(Flow::Next))
    ));
    assert_eq!(*lane.steps, 1);
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(2).unwrap(),
        Value::Int(13)
    );
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(0).unwrap(),
        Value::Int(0)
    );

    // A completed continuation refuses both to run on and to take a value.
    assert!(matches!(
        frame.resume(&mut lane),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
    assert!(matches!(
        frame.deliver(Value::Int(0)),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
}

#[test]
fn scheduler_frame_store_and_load_keep_lane_specific_results_across_suspension() {
    use radix_kir::build::expr as eb;

    let statements = vec![
        Stmt::Store {
            target: eb::shared_at("s", Expr::SubgroupLane),
            value: eb::add(Expr::SubgroupWidth, Expr::u32(100)),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Let {
            var: VarId(5),
            value: eb::load(eb::shared_at("s", Expr::SubgroupLane)),
        },
    ];
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut vars = BTreeMap::new();
    let mut var_types = BTreeMap::new();
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [4, 1, 1],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10_000,
        reference: false,
        legalized: false,
    };

    // The store's lane-specific index is retained while its value suspends;
    // only lane 2 receives the write.
    let mut frame = BlockFrame::new(&statements);
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("store suspends") else {
        panic!("store index suspends");
    };
    assert!(matches!(wait.node, Expr::SubgroupLane));
    frame.deliver(Value::Int(2)).expect("lane index accepts");
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("store value suspends") else {
        panic!("store value suspends");
    };
    assert!(matches!(wait.node, Expr::SubgroupWidth));
    frame.deliver(Value::Int(4)).expect("width accepts");
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("load index suspends") else {
        panic!("load index suspends");
    };
    assert!(matches!(wait.node, Expr::SubgroupLane));
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(2).unwrap(),
        Value::Int(104)
    );
    frame
        .deliver(Value::Int(2))
        .expect("load lane index accepts");
    assert!(matches!(
        frame.resume(&mut lane),
        Ok(FrameProgress::Done(Flow::Next))
    ));
    assert_eq!(lane.vars.get(&VarId(5)), Some(&Value::Int(104)));
    assert_eq!(*lane.steps, 2, "one tick per actual statement");
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(0).unwrap(),
        Value::Int(0)
    );
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(1).unwrap(),
        Value::Int(0)
    );
    assert_eq!(
        lane.shared.buffer("s").unwrap().read(3).unwrap(),
        Value::Int(0)
    );
}

/// A binding evaluates through the expression frames and writes only after
/// the scheduler delivers; the write phase keeps the target check after the
/// value, as the binding frame's contract has it.
#[test]
fn scheduler_frame_binding_writes_only_after_delivery() {
    use radix_kir::build::expr as eb;

    let statements: Vec<Stmt> = vec![
        Stmt::Let {
            var: VarId(5),
            value: eb::add(Expr::SubgroupLane, Expr::u32(1)),
        },
        Stmt::Assign {
            var: VarId(1),
            value: eb::add(Expr::SubgroupLane, Expr::u32(1)),
        },
        // The undefined target is named only once the value is in hand.
        Stmt::Assign {
            var: VarId(9),
            value: eb::add(Expr::SubgroupLane, Expr::u32(1)),
        },
    ];
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut vars = BTreeMap::from([(VarId(1), Value::Int(3))]);
    let mut var_types = BTreeMap::from([(VarId(1), Type::Scalar(ScalarType::U32))]);
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10_000,
        reference: false,
        legalized: false,
    };

    // The `let` keeps nothing before the delivery.
    let mut frame = StmtFrame::new(&statements[0]);
    let FrameProgress::Wait(_) = frame.resume(&mut lane).expect("the let resumes") else {
        panic!("the let suspends");
    };
    assert_eq!(*lane.steps, 1);
    assert!(!lane.vars.contains_key(&VarId(5)));
    frame.deliver(Value::Int(40)).expect("the let accepts");
    assert!(matches!(
        frame.resume(&mut lane),
        Ok(FrameProgress::Done(Flow::Next))
    ));
    assert_eq!(lane.vars.get(&VarId(5)), Some(&Value::Int(41)));

    // The `assign` leaves the old value in place until the delivery, then
    // stores the fitted delivered one.
    let mut frame = StmtFrame::new(&statements[1]);
    let FrameProgress::Wait(_) = frame.resume(&mut lane).expect("the assign resumes") else {
        panic!("the assign suspends");
    };
    assert_eq!(lane.vars.get(&VarId(1)), Some(&Value::Int(3)));
    frame.deliver(Value::Int(5)).expect("the assign accepts");
    assert!(matches!(
        frame.resume(&mut lane),
        Ok(FrameProgress::Done(Flow::Next))
    ));
    assert_eq!(lane.vars.get(&VarId(1)), Some(&Value::Int(6)));

    // The undefined target surfaces after the value, with the delivery.
    let mut frame = StmtFrame::new(&statements[2]);
    let FrameProgress::Wait(_) = frame.resume(&mut lane).expect("the assign resumes") else {
        panic!("the assign suspends");
    };
    frame.deliver(Value::Int(1)).expect("the assign accepts");
    assert!(matches!(
        frame.resume(&mut lane),
        Err(Stop::Error(OracleError::UndefinedVariable(VarId(9))))
    ));
    assert_eq!(*lane.steps, 3);
}

/// A fault record's detail suspends, takes the scheduler's value, and raises
/// with it beside the code; the statement's tick is charged once.
#[test]
fn scheduler_frame_fault_detail_suspends_and_ticks_once() {
    use radix_kir::build::expr as eb;

    let statements: Vec<Stmt> = vec![
        Stmt::Fault(radix_kir::ir::FaultRecord {
            code: 0x8000_0001,
            detail: Some(Expr::SubgroupLane),
        }),
        Stmt::Fault(radix_kir::ir::FaultRecord {
            code: 0x8000_0002,
            detail: None,
        }),
        // A faulting detail surfaces before any suspension.
        Stmt::Fault(radix_kir::ir::FaultRecord {
            code: 7,
            detail: Some(eb::div(Expr::u32(1), Expr::u32(0))),
        }),
    ];
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut private = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut vars = BTreeMap::new();
    let mut var_types = BTreeMap::new();
    let mut steps = 0_u64;
    let mut lane = Lane {
        kernel_params: &[],
        memory: &mut memory,
        bindings: &bindings,
        thread: [0; 3],
        group: [0; 3],
        workgroup: [1; 3],
        vars: &mut vars,
        var_types: &mut var_types,
        private: &mut private,
        shared: &mut shared,
        scratch: &mut scratch,
        steps: &mut steps,
        step_limit: 10_000,
        reference: false,
        legalized: false,
    };

    let mut frame = StmtFrame::new(&statements[0]);
    let FrameProgress::Wait(wait) = frame.resume(&mut lane).expect("the fault resumes") else {
        panic!("the fault detail suspends");
    };
    assert_eq!(wait.path, Vec::<usize>::new());
    assert_eq!(*lane.steps, 1);
    frame
        .deliver(Value::Int(0xBEEF))
        .expect("the fault accepts");
    match frame.resume(&mut lane) {
        Err(Stop::Fault(FaultKind::Explicit { code, detail })) => {
            assert_eq!(code, 0x8000_0001);
            assert_eq!(detail, Some(Value::Int(0xBEEF)));
        }
        _ => panic!("the fault did not raise with the delivered detail"),
    }
    assert_eq!(*lane.steps, 1, "the fault's tick is never charged twice");

    let mut frame = StmtFrame::new(&statements[1]);
    assert_eq!(*lane.steps, 1);
    assert!(matches!(
        frame.resume(&mut lane),
        Err(Stop::Fault(FaultKind::Explicit {
            code: 0x8000_0002,
            detail: None
        }))
    ));
    assert_eq!(*lane.steps, 2);

    let mut frame = StmtFrame::new(&statements[2]);
    assert!(matches!(
        frame.resume(&mut lane),
        Err(Stop::Fault(FaultKind::DivideByZero))
    ));
    assert_eq!(*lane.steps, 3);
}

/// A branch suspends on its condition, runs exactly the chosen block per
/// delivered reading, propagates a break or return out of the branch, and
/// nests with each condition suspending in order.
#[test]
fn scheduler_frame_branches_select_per_lane_and_propagate_flows() {
    use radix_kir::build::expr as eb;

    // True runs the then block and the statement after; false runs the else
    // block and its return leaves the whole block.
    let branch: Vec<Stmt> = vec![
        Stmt::If {
            cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
            then_block: vec![Stmt::Store {
                target: eb::shared_at("s", Expr::u32(1)),
                value: Expr::u32(10),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
            else_block: vec![
                Stmt::Store {
                    target: eb::shared_at("s", Expr::u32(2)),
                    value: Expr::u32(20),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
                Stmt::Return,
            ],
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(3)),
            value: Expr::u32(30),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    let (flow, cells, steps) = scheduler_frame_branch_case(&branch, 0);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(10), Value::Int(0), Value::Int(30)]
    );
    assert_eq!(steps, 2, "branch conditions charge no tick");

    let (flow, cells, steps) = scheduler_frame_branch_case(&branch, 1);
    assert_eq!(flow, Ok("return".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(0), Value::Int(20), Value::Int(0)]
    );
    assert_eq!(steps, 2, "the return ticks, the skipped store never runs");

    // A break inside a branch leaves the whole block with the break.
    let breaking: Vec<Stmt> = vec![Stmt::If {
        cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
        then_block: vec![Stmt::Break],
        else_block: Vec::new(),
    }];
    let (flow, _, steps) = scheduler_frame_branch_case(&breaking, 0);
    assert_eq!(flow, Ok("break".to_owned()));
    assert_eq!(steps, 1);

    // Nested branches: each condition suspends in order, and only the inner
    // else runs.
    let nested: Vec<Stmt> = vec![Stmt::If {
        cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
        then_block: vec![Stmt::If {
            cond: eb::eq(Expr::SubgroupLane, Expr::u32(1)),
            then_block: vec![Stmt::Store {
                target: eb::shared_at("s", Expr::u32(0)),
                value: Expr::u32(1),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
            else_block: vec![Stmt::Store {
                target: eb::shared_at("s", Expr::u32(1)),
                value: Expr::u32(2),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
        }],
        else_block: vec![Stmt::Store {
            target: eb::shared_at("s", Expr::u32(2)),
            value: Expr::u32(3),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }],
    }];
    let (flow, cells, steps) = scheduler_frame_branch_case(&nested, 0);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(2), Value::Int(0), Value::Int(0)]
    );
    assert_eq!(steps, 1);
}

/// Runs one branch program with the given lane reading, returning the flow,
/// the shared cells and the tick count.
fn scheduler_frame_branch_case(
    stmts: &[Stmt],
    lane_value: i128,
) -> (Result<String, String>, Vec<Value>, u64) {
    let (flow, cells, steps, _, _) = scheduler_frame_block_run(stmts, lane_value, 10_000);
    (flow, cells, steps)
}

/// A counted loop keeps its delivered bounds across iterations, sets the
/// loop variable per iteration, charges one tick per iteration, ends the
/// lane's loop on a break without skipping the rest of the block, and
/// propagates a return out of it.
#[test]
fn scheduler_frame_for_keeps_bounds_iteration_state_and_flows() {
    use radix_kir::build::expr as eb;

    let counted: Vec<Stmt> = vec![
        Stmt::For {
            var: VarId(7),
            from: Expr::SubgroupLane,
            to: eb::add(Expr::SubgroupLane, Expr::u32(2)),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Store {
                    target: eb::shared_at("s", Expr::Var(VarId(7))),
                    value: eb::mul(Expr::Var(VarId(7)), Expr::u32(10)),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
                Stmt::If {
                    cond: eb::eq(Expr::Var(VarId(7)), Expr::u32(1)),
                    then_block: vec![Stmt::Break],
                    else_block: Vec::new(),
                },
            ],
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(3)),
            value: Expr::u32(99),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    let (flow, cells, steps, vars, _) = scheduler_frame_block_run(&counted, 0, 10_000);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(10), Value::Int(0), Value::Int(99)]
    );
    assert_eq!(steps, 6, "one tick per iteration, its statements included");
    // The loop variable holds the iteration the break ended, and remains.
    assert_eq!(vars.get(&VarId(7)), Some(&Value::Int(1)));

    // The bounds were kept from the delivered readings: a different lane
    // reading runs a different iteration set.
    let (flow, cells, steps, vars, _) = scheduler_frame_block_run(&counted, 2, 10_000);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(0), Value::Int(20), Value::Int(99)],
        "from 2 to 4: iterations at 2 and 3, no break taken"
    );
    assert_eq!(steps, 5);
    assert_eq!(vars.get(&VarId(7)), Some(&Value::Int(3)));

    // A return inside the body leaves the whole block.
    let returning: Vec<Stmt> = vec![Stmt::For {
        var: VarId(7),
        from: Expr::u32(0),
        to: Expr::u32(3),
        step: Size::lit(1),
        law: None,
        body: vec![
            Stmt::Store {
                target: eb::shared_at("s", Expr::u32(0)),
                value: Expr::u32(1),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
            Stmt::Return,
            Stmt::Store {
                target: eb::shared_at("s", Expr::u32(1)),
                value: Expr::u32(2),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ],
    }];
    let (flow, cells, steps) = scheduler_frame_block_run3(&returning, 0);
    assert_eq!(flow, Ok("return".to_owned()));
    assert_eq!(cells.first(), Some(&Value::Int(1)));
    assert_eq!(cells.get(1), Some(&Value::Int(0)));
    assert_eq!(steps, 3);

    // An uncounted loop runs until its break, charging per iteration.
    let cycles: Vec<Stmt> = vec![
        Stmt::Var {
            var: VarId(8),
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::Assign {
            var: VarId(8),
            value: Expr::u32(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Assign {
                    var: VarId(8),
                    value: eb::add(Expr::Var(VarId(8)), Expr::u32(1)),
                },
                Stmt::Store {
                    target: eb::shared_at("s", Expr::Var(VarId(8))),
                    value: Expr::Var(VarId(8)),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
                Stmt::If {
                    cond: eb::eq(Expr::Var(VarId(8)), Expr::u32(2)),
                    then_block: vec![Stmt::Break],
                    else_block: Vec::new(),
                },
            ],
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(3)),
            value: Expr::u32(5),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    let (flow, cells, steps) = scheduler_frame_block_run3(&cycles, 0);
    assert_eq!(flow, Ok("next".to_owned()));
    assert_eq!(
        cells,
        vec![Value::Int(0), Value::Int(1), Value::Int(2), Value::Int(5)]
    );
    assert_eq!(steps, 10);
}

/// The three-value view of a block run, for the loop cases.
fn scheduler_frame_block_run3(
    stmts: &[Stmt],
    lane_value: i128,
) -> (Result<String, String>, Vec<Value>, u64) {
    let (flow, cells, steps, _, _) = scheduler_frame_block_run(stmts, lane_value, 10_000);
    (flow, cells, steps)
}

// A deliberately synthetic, test-only scheduler. Its explicit frames exercise
// the suspension contract without changing the production lockstep path.
#[cfg(test)]
mod scheduler_tests {
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    enum Expr {
        Value(i64),
        Add(Box<Self>, Box<Self>),
        Load(Box<Self>),
        Exchange {
            payload: Box<Self>,
            source: Option<Box<Self>>,
        },
    }

    #[derive(Clone, Debug)]
    enum Stmt {
        Eval(Expr),
        Store { index: Expr, value: Expr },
        Repeat { count: usize, expression: Expr },
        Tick,
        Exit,
        Fault,
        Error,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct WaitKey {
        path: Vec<usize>,
        occurrence: usize,
    }

    #[derive(Clone, Debug)]
    struct Wait {
        key: WaitKey,
        payload: i64,
        source: Option<i64>,
    }

    #[derive(Clone, Debug)]
    enum Task {
        Eval(Expr, Vec<usize>),
        Add,
        Load,
        Exchange {
            source: Option<Expr>,
            path: Vec<usize>,
        },
        ExchangeSource {
            path: Vec<usize>,
        },
    }

    #[derive(Clone, Debug)]
    struct ExprFrame {
        tasks: Vec<Task>,
        values: Vec<i64>,
    }

    impl ExprFrame {
        fn new(expr: Expr, pc: usize, operand: usize) -> Self {
            Self {
                tasks: vec![Task::Eval(expr, vec![pc, operand])],
                values: Vec::new(),
            }
        }

        // A `Some` is a suspension request; all other continuation state stays
        // in this frame and is resumed after the scheduler supplies its value.
        fn resume(
            &mut self,
            memory: &BTreeMap<i64, i64>,
            occurrences: &mut BTreeMap<Vec<usize>, usize>,
        ) -> Result<Option<Wait>, &'static str> {
            while let Some(task) = self.tasks.pop() {
                match task {
                    Task::Eval(Expr::Value(value), _) => self.values.push(value),
                    Task::Eval(Expr::Add(a, b), path) => {
                        let mut left_path = path.clone();
                        left_path.push(0);
                        let mut right_path = path;
                        right_path.push(1);
                        self.tasks.push(Task::Add);
                        self.tasks.push(Task::Eval(*b, right_path));
                        self.tasks.push(Task::Eval(*a, left_path));
                    }
                    Task::Eval(Expr::Load(index), path) => {
                        let mut child = path;
                        child.push(0);
                        self.tasks.push(Task::Load);
                        self.tasks.push(Task::Eval(*index, child));
                    }
                    Task::Load => {
                        let index = self.values.pop().ok_or("missing load index")?;
                        self.values
                            .push(*memory.get(&index).ok_or("load from unwritten cell")?);
                    }
                    Task::Add => {
                        let right = self.values.pop().ok_or("missing rhs")?;
                        let left = self.values.pop().ok_or("missing lhs")?;
                        self.values.push(left + right);
                    }
                    Task::Eval(Expr::Exchange { payload, source }, path) => {
                        self.tasks.push(Task::Exchange {
                            source: source.map(|e| *e),
                            path: path.clone(),
                        });
                        let mut child = path;
                        child.push(0);
                        self.tasks.push(Task::Eval(*payload, child));
                    }
                    Task::Exchange {
                        source: Some(source),
                        path,
                    } => {
                        let payload = self.values.pop().ok_or("missing exchange value")?;
                        self.tasks.push(Task::ExchangeSource { path: path.clone() });
                        let mut child = path;
                        child.push(1);
                        self.tasks.push(Task::Eval(source, child));
                        self.values.push(payload);
                    }
                    Task::Exchange { source: None, path } => {
                        let payload = self.values.pop().ok_or("missing exchange value")?;
                        let occurrence = occurrences.entry(path.clone()).or_default();
                        let key = WaitKey {
                            path,
                            occurrence: *occurrence,
                        };
                        *occurrence += 1;
                        return Ok(Some(Wait {
                            key,
                            payload,
                            source: None,
                        }));
                    }
                    Task::ExchangeSource { path } => {
                        let source = self.values.pop().ok_or("missing source lane")?;
                        let payload = self.values.pop().ok_or("missing exchange value")?;
                        let occurrence = occurrences.entry(path.clone()).or_default();
                        let key = WaitKey {
                            path,
                            occurrence: *occurrence,
                        };
                        *occurrence += 1;
                        return Ok(Some(Wait {
                            key,
                            payload,
                            source: Some(source),
                        }));
                    }
                }
            }
            if self.values.len() != 1 {
                return Err("expression result stack is unbalanced");
            }
            Ok(None)
        }

        fn result(&self) -> Option<i64> {
            self.values.last().copied()
        }
        fn deliver(&mut self, value: i64) {
            self.values.push(value);
        }
    }

    #[derive(Clone, Debug)]
    enum LaneState {
        Runnable,
        Waiting(Wait),
        Exited,
        Faulted,
    }

    #[derive(Clone, Debug)]
    struct LaneFrame {
        program: Vec<Stmt>,
        pc: usize,
        expression: Option<ExprFrame>,
        store_index: Option<i64>,
        state: LaneState,
        ticks: usize,
        occurrences: BTreeMap<Vec<usize>, usize>,
        repeat_remaining: Option<usize>,
    }

    impl LaneFrame {
        fn new(program: Vec<Stmt>) -> Self {
            Self {
                program,
                pc: 0,
                expression: None,
                store_index: None,
                state: LaneState::Runnable,
                ticks: 0,
                occurrences: BTreeMap::new(),
                repeat_remaining: None,
            }
        }
    }

    struct GroupScheduler {
        lanes: Vec<LaneFrame>,
        subgroup_width: usize,
        stores: Vec<(usize, i64, i64)>,
        values: BTreeMap<i64, i64>,
    }

    impl GroupScheduler {
        fn run_lane(&mut self, lane: usize) -> Result<(), &'static str> {
            let frame = &mut self.lanes[lane];
            loop {
                if frame.pc == frame.program.len() {
                    frame.state = LaneState::Exited;
                    return Ok(());
                }
                if frame.expression.is_none() {
                    if let Stmt::Repeat { count, .. } = &frame.program[frame.pc] {
                        let remaining = frame.repeat_remaining.get_or_insert(*count);
                        if *remaining == 0 {
                            frame.repeat_remaining = None;
                            frame.pc += 1;
                            continue;
                        }
                    }
                    frame.ticks += 1;
                    match &frame.program[frame.pc] {
                        Stmt::Tick => {
                            frame.pc += 1;
                            continue;
                        }
                        Stmt::Exit => {
                            frame.state = LaneState::Exited;
                            return Ok(());
                        }
                        Stmt::Fault => {
                            frame.state = LaneState::Faulted;
                            return Ok(());
                        }
                        Stmt::Error => return Err("synthetic ordinary error"),
                        Stmt::Eval(expr) => {
                            frame.expression = Some(ExprFrame::new(expr.clone(), frame.pc, 0))
                        }
                        Stmt::Repeat { expression, .. } => {
                            frame.expression = Some(ExprFrame::new(expression.clone(), frame.pc, 0))
                        }
                        Stmt::Store { index, .. } => {
                            frame.expression = Some(ExprFrame::new(index.clone(), frame.pc, 0))
                        }
                    }
                }
                let expr = frame.expression.as_mut().expect("initialized above");
                if let Some(wait) = expr.resume(&self.values, &mut frame.occurrences)? {
                    frame.state = LaneState::Waiting(wait);
                    return Ok(());
                }
                let result = expr.result().ok_or("completed expression has no result")?;
                match &frame.program[frame.pc] {
                    Stmt::Eval(_) => {
                        frame.expression = None;
                        frame.pc += 1;
                    }
                    Stmt::Repeat { .. } => {
                        let remaining = frame
                            .repeat_remaining
                            .as_mut()
                            .ok_or("repeat state missing")?;
                        *remaining -= 1;
                        frame.expression = None;
                        if *remaining == 0 {
                            frame.repeat_remaining = None;
                            frame.pc += 1;
                        }
                    }
                    Stmt::Store { value, .. } if frame.store_index.is_none() => {
                        frame.store_index = Some(result);
                        frame.expression = Some(ExprFrame::new(value.clone(), frame.pc, 1));
                    }
                    Stmt::Store { .. } => {
                        let index = frame.store_index.take().ok_or("store index missing")?;
                        self.values.insert(index, result);
                        self.stores.push((lane, index, result));
                        frame.expression = None;
                        frame.pc += 1;
                    }
                    _ => return Err("unexpected statement frame"),
                }
            }
        }

        fn release_ready(&mut self) -> Result<Option<&'static str>, &'static str> {
            let mut wait_error = None;
            let mut start = 0;
            while start < self.lanes.len() {
                let end = (start + self.subgroup_width).min(self.lanes.len());
                let states = &self.lanes[start..end];
                if states
                    .iter()
                    .all(|lane| matches!(lane.state, LaneState::Waiting(_)))
                {
                    let first = match &states[0].state {
                        LaneState::Waiting(w) => w.key.clone(),
                        _ => unreachable!(),
                    };
                    if states
                        .iter()
                        .any(|lane| !matches!(&lane.state, LaneState::Waiting(w) if w.key == first))
                    {
                        wait_error.get_or_insert("mismatched structural exchange waits");
                        start = end;
                        continue;
                    }
                    let waits: Vec<Wait> = states
                        .iter()
                        .map(|lane| match &lane.state {
                            LaneState::Waiting(w) => w.clone(),
                            _ => unreachable!(),
                        })
                        .collect();
                    let mut outputs = Vec::with_capacity(waits.len());
                    for wait in &waits {
                        let source = usize::try_from(wait.source.unwrap_or(0))
                            .map_err(|_| "invalid shuffle source")?;
                        if source >= waits.len() {
                            return Err("shuffle source outside subgroup");
                        }
                        outputs.push(waits[source].payload);
                    }
                    for (lane, output) in self.lanes[start..end].iter_mut().zip(outputs) {
                        let Some(expr) = lane.expression.as_mut() else {
                            return Err("waiting lane has no expression frame");
                        };
                        expr.deliver(output);
                        lane.state = LaneState::Runnable;
                    }
                } else if states
                    .iter()
                    .any(|lane| matches!(lane.state, LaneState::Waiting(_)))
                    && states
                        .iter()
                        .any(|lane| matches!(lane.state, LaneState::Exited | LaneState::Faulted))
                {
                    wait_error.get_or_insert("exchange requires an exited or inactive lane");
                }
                start = end;
            }
            Ok(wait_error)
        }

        fn run(&mut self) -> Result<(), &'static str> {
            loop {
                let wait_error = self.release_ready()?;
                if let Some(lane) = self
                    .lanes
                    .iter()
                    .position(|lane| matches!(lane.state, LaneState::Runnable))
                {
                    self.run_lane(lane)?;
                } else if self
                    .lanes
                    .iter()
                    .all(|lane| matches!(lane.state, LaneState::Exited | LaneState::Faulted))
                {
                    return Ok(());
                } else {
                    return Err(wait_error.unwrap_or("incomplete exchange waits"));
                }
            }
        }
    }

    fn broadcast(value: Expr) -> Expr {
        Expr::Exchange {
            payload: Box::new(value),
            source: None,
        }
    }
    fn shuffle(value: Expr, source: i64) -> Expr {
        Expr::Exchange {
            payload: Box::new(value),
            source: Some(Box::new(Expr::Value(source))),
        }
    }
    fn scheduler(programs: Vec<Vec<Stmt>>, width: usize) -> GroupScheduler {
        GroupScheduler {
            lanes: programs.into_iter().map(LaneFrame::new).collect(),
            subgroup_width: width,
            stores: Vec::new(),
            values: BTreeMap::new(),
        }
    }

    #[test]
    fn scheduler_nested_sites_resume_frames_and_preserve_store_order() {
        let programs = (0..4)
            .map(|lane| {
                vec![
                    Stmt::Store {
                        index: Expr::Value(lane),
                        value: Expr::Value(100 + lane),
                    },
                    Stmt::Store {
                        index: Expr::Value(10 + lane),
                        value: Expr::Add(
                            Box::new(Expr::Value(10 + lane)),
                            Box::new(broadcast(Expr::Value(lane))),
                        ),
                    },
                    Stmt::Store {
                        index: Expr::Value(20 + lane),
                        value: Expr::Load(Box::new(Expr::Value(lane))),
                    },
                    Stmt::Store {
                        index: Expr::Value(30 + lane),
                        value: shuffle(Expr::Value(20 + lane), 1),
                    },
                ]
            })
            .collect();
        let mut scheduler = scheduler(programs, 4);
        scheduler.run().unwrap();
        assert_eq!(
            scheduler.stores,
            vec![
                (0, 0, 100),
                (1, 1, 101),
                (2, 2, 102),
                (3, 3, 103),
                (0, 10, 10),
                (0, 20, 100),
                (1, 11, 11),
                (1, 21, 101),
                (2, 12, 12),
                (2, 22, 102),
                (3, 13, 13),
                (3, 23, 103),
                (0, 30, 21),
                (1, 31, 21),
                (2, 32, 21),
                (3, 33, 21),
            ]
        );
        assert!(scheduler.lanes.iter().all(|lane| lane.ticks == 4));
    }

    #[test]
    fn scheduler_resumes_store_index_before_evaluating_value() {
        let programs = (0..3)
            .map(|lane| {
                vec![Stmt::Store {
                    index: broadcast(Expr::Value(lane)),
                    value: Expr::Value(500 + lane),
                }]
            })
            .collect();
        let mut scheduler = scheduler(programs, 3);
        scheduler.run().unwrap();
        assert_eq!(
            scheduler.stores,
            vec![(0, 0, 500), (1, 0, 501), (2, 0, 502)]
        );
    }

    #[test]
    fn scheduler_subgroups_progress_independently_and_nested_waits_match_paths() {
        let programs = (0..6)
            .map(|lane| {
                if lane < 4 {
                    vec![Stmt::Eval(broadcast(Expr::Value(lane)))]
                } else {
                    vec![
                        Stmt::Store {
                            index: Expr::Value(lane),
                            value: Expr::Value(70 + lane),
                        },
                        Stmt::Eval(broadcast(Expr::Value(lane))),
                    ]
                }
            })
            .collect();
        let mut scheduler = scheduler(programs, 4);
        scheduler.run().unwrap();
        assert_eq!(scheduler.stores, vec![(4, 4, 74), (5, 5, 75)]);
        assert!(
            scheduler
                .lanes
                .iter()
                .all(|lane| matches!(lane.state, LaneState::Exited))
        );
    }

    #[test]
    fn scheduler_dynamic_occurrences_are_distinct_at_one_structural_site() {
        let programs = (0..3)
            .map(|lane| {
                vec![Stmt::Repeat {
                    count: 2,
                    expression: broadcast(Expr::Value(lane)),
                }]
            })
            .collect();
        let mut scheduler = scheduler(programs, 3);
        scheduler.run().unwrap();
        for lane in &scheduler.lanes {
            assert_eq!(lane.occurrences.get(&vec![0, 0]), Some(&2));
            assert_eq!(lane.ticks, 2);
        }
    }

    #[test]
    fn scheduler_rejects_mismatched_and_incomplete_waits_and_exit_waits() {
        let mut mismatch = scheduler(
            vec![
                vec![Stmt::Eval(broadcast(Expr::Value(1)))],
                vec![Stmt::Eval(Expr::Add(
                    Box::new(Expr::Value(0)),
                    Box::new(broadcast(Expr::Value(2))),
                ))],
            ],
            2,
        );
        assert_eq!(mismatch.run(), Err("mismatched structural exchange waits"));
        let mut incomplete = scheduler(
            vec![
                vec![Stmt::Eval(broadcast(Expr::Value(1)))],
                vec![Stmt::Exit],
            ],
            2,
        );
        assert_eq!(
            incomplete.run(),
            Err("exchange requires an exited or inactive lane")
        );
        let mut faulted = scheduler(
            vec![
                vec![Stmt::Eval(broadcast(Expr::Value(1)))],
                vec![Stmt::Fault],
            ],
            2,
        );
        assert_eq!(
            faulted.run(),
            Err("exchange requires an exited or inactive lane")
        );
    }

    #[test]
    fn scheduler_rejects_different_statement_and_store_operand_sites() {
        let exchange = || broadcast(Expr::Value(1));
        let mut statements = scheduler(
            vec![
                vec![Stmt::Eval(exchange())],
                vec![Stmt::Tick, Stmt::Eval(exchange())],
            ],
            2,
        );
        assert_eq!(
            statements.run(),
            Err("mismatched structural exchange waits")
        );

        let mut operands = scheduler(
            vec![
                vec![Stmt::Store {
                    index: exchange(),
                    value: Expr::Value(0),
                }],
                vec![Stmt::Store {
                    index: Expr::Value(0),
                    value: exchange(),
                }],
            ],
            2,
        );
        assert_eq!(operands.run(), Err("mismatched structural exchange waits"));
    }

    #[test]
    fn scheduler_releases_ready_subgroup_before_higher_lane_runs() {
        let programs = vec![
            vec![
                Stmt::Eval(broadcast(Expr::Value(1))),
                Stmt::Store {
                    index: Expr::Value(0),
                    value: Expr::Value(42),
                },
            ],
            vec![Stmt::Eval(broadcast(Expr::Value(2)))],
            vec![Stmt::Store {
                index: Expr::Value(1),
                value: Expr::Load(Box::new(Expr::Value(0))),
            }],
        ];
        let mut scheduler = scheduler(programs, 2);
        scheduler.run().unwrap();
        assert_eq!(scheduler.stores, vec![(0, 0, 42), (2, 1, 42)]);
    }

    #[test]
    fn scheduler_mismatched_waits_do_not_block_other_subgroups_or_errors() {
        for (last, expected) in [
            (Stmt::Error, "synthetic ordinary error"),
            (Stmt::Exit, "mismatched structural exchange waits"),
        ] {
            let mut scheduler = scheduler(
                vec![
                    vec![Stmt::Eval(broadcast(Expr::Value(1)))],
                    vec![Stmt::Eval(Expr::Add(
                        Box::new(Expr::Value(0)),
                        Box::new(broadcast(Expr::Value(2))),
                    ))],
                    vec![
                        Stmt::Eval(broadcast(Expr::Value(3))),
                        Stmt::Store {
                            index: Expr::Value(0),
                            value: Expr::Value(42),
                        },
                    ],
                    vec![Stmt::Eval(broadcast(Expr::Value(4)))],
                    vec![last],
                ],
                2,
            );
            assert_eq!(scheduler.run(), Err(expected));
            assert_eq!(scheduler.stores, vec![(2, 0, 42)]);
            assert!(matches!(scheduler.lanes[3].state, LaneState::Exited));
        }
    }

    #[test]
    fn scheduler_exit_and_fault_waits_defer_rejection_until_runnable_lanes_finish() {
        for terminal in [Stmt::Exit, Stmt::Fault] {
            for (last, expected) in [
                (Stmt::Error, "synthetic ordinary error"),
                (Stmt::Exit, "exchange requires an exited or inactive lane"),
            ] {
                let mut scheduler = scheduler(
                    vec![
                        vec![Stmt::Eval(broadcast(Expr::Value(1)))],
                        vec![terminal.clone()],
                        vec![Stmt::Store {
                            index: Expr::Value(0),
                            value: Expr::Value(42),
                        }],
                        vec![last],
                    ],
                    2,
                );
                assert_eq!(scheduler.run(), Err(expected));
                assert_eq!(scheduler.stores, vec![(2, 0, 42)]);
            }
        }
    }

    #[test]
    fn scheduler_propagates_ordinary_errors_immediately() {
        let mut scheduler = scheduler(
            vec![
                vec![Stmt::Error],
                vec![Stmt::Eval(broadcast(Expr::Value(1)))],
            ],
            2,
        );
        assert_eq!(scheduler.run(), Err("synthetic ordinary error"));
        assert!(matches!(scheduler.lanes[1].state, LaneState::Runnable));
    }

    #[test]
    fn scheduler_faults_are_recorded_and_ticks_do_not_repeat_on_resume() {
        let mut scheduler = scheduler(
            vec![
                vec![Stmt::Tick, Stmt::Eval(broadcast(Expr::Value(4)))],
                vec![Stmt::Tick, Stmt::Eval(broadcast(Expr::Value(8)))],
                vec![Stmt::Fault],
            ],
            2,
        );
        scheduler.run().unwrap();
        assert!(matches!(scheduler.lanes[2].state, LaneState::Faulted));
        assert_eq!(scheduler.lanes[0].ticks, 2);
        assert_eq!(scheduler.lanes[1].ticks, 2);
    }
}

#[test]
fn scheduler_frame_fold_suspends_each_element_and_preserves_index() {
    use radix_kir::build::expr as eb;
    use radix_kir::fold::Domain;

    let fold = Stmt::Fold(Fold {
        op: FoldOp::Sum,
        ty: ScalarType::U32,
        domain: Domain {
            count: Size::lit(3),
            index: VarId(20),
            elem: Box::new(eb::add(Expr::Var(VarId(20)), Expr::SubgroupLane)),
        },
        scope: FoldScope::Serial,
        order: FoldOrder::defined(1),
        result: VarId(21),
    });
    let (flow, _, steps, vars, _) = scheduler_frame_block_run(&[fold], 4, 100);
    assert_eq!(flow, Ok("next".into()));
    assert_eq!(steps, 4);
    assert_eq!(vars.get(&VarId(20)), Some(&Value::Int(2)));
    assert_eq!(vars.get(&VarId(21)), Some(&Value::Int(15)));
}

#[test]
fn scheduler_frame_fold_empty_and_faulting_elements() {
    use radix_kir::build::expr as eb;
    use radix_kir::fold::Domain;

    let make = |count, elem| {
        Stmt::Fold(Fold {
            op: FoldOp::Sum,
            ty: ScalarType::U32,
            domain: Domain {
                count: Size::lit(count),
                index: VarId(20),
                elem: Box::new(elem),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::defined(1),
            result: VarId(21),
        })
    };
    let (flow, _, steps, vars, _) =
        scheduler_frame_block_run(&[make(0, Expr::SubgroupLane)], 4, 100);
    assert_eq!(flow, Ok("next".into()));
    assert_eq!(steps, 1);
    assert_eq!(vars.get(&VarId(21)), Some(&Value::Int(0)));
    let (flow, _, steps, vars, _) = scheduler_frame_block_run(
        &[make(2, eb::div(Expr::SubgroupLane, Expr::u32(0)))],
        4,
        100,
    );
    assert_eq!(flow, Err("fault DivideByZero".into()));
    assert_eq!(steps, 2);
    assert!(!vars.contains_key(&VarId(21)));
}

fn scheduler_actual_run(
    stmts: &[Stmt],
    width: usize,
) -> (
    Result<Vec<(usize, Flow)>, OracleError>,
    Vec<BTreeMap<VarId, Value>>,
    u64,
    Option<FaultReport>,
) {
    scheduler_actual_run_active(stmts, width, &[0, 1, 2, 3])
}

fn scheduler_actual_run_active(
    stmts: &[Stmt],
    width: usize,
    active: &[usize],
) -> (
    Result<Vec<(usize, Flow)>, OracleError>,
    Vec<BTreeMap<VarId, Value>>,
    u64,
    Option<FaultReport>,
) {
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut steps = 0;
    let mut fault = None;
    let mut group = Group {
        kernel_params: &[],
        memory: &mut memory,
        shared: &mut shared,
        scratch: &mut scratch,
        bindings: &bindings,
        workgroup: [4, 1, 1],
        coordinates: [0, 0, 0],
        states: (0..4)
            .map(|_| State {
                vars: BTreeMap::new(),
                var_types: BTreeMap::new(),
                private: Memory::new(),
            })
            .collect(),
        steps: &mut steps,
        config: Config::default(),
        fault: &mut fault,
        lane_base: 0,
        subgroup_width: width,
        legalized: false,
    };
    let result = group.scheduler_block_active(stmts, active);
    let vars = group.states.iter().map(|s| s.vars.clone()).collect();
    let steps = *group.steps;
    drop(group);
    (result, vars, steps, fault)
}

// Compare both routes at the exact production budget, including lane state.
fn scheduler_frame_compare_group_ticks(stmts: &[Stmt], limit: u64) {
    let mut memory = Memory::new();
    let mut shared = Memory::new();
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut steps = 0;
    let mut fault = None;
    let mut group = Group {
        kernel_params: &[],
        memory: &mut memory,
        shared: &mut shared,
        scratch: &mut scratch,
        bindings: &bindings,
        workgroup: [4, 1, 1],
        coordinates: [0, 0, 0],
        states: (0..4)
            .map(|_| State {
                vars: BTreeMap::new(),
                var_types: BTreeMap::new(),
                private: Memory::new(),
            })
            .collect(),
        steps: &mut steps,
        config: Config {
            step_limit: limit,
            ..Config::default()
        },
        fault: &mut fault,
        lane_base: 0,
        subgroup_width: 2,
        legalized: false,
    };
    assert_eq!(group.block(stmts, &[0, 1, 2, 3]).unwrap().len(), 4);
    assert_eq!(*group.steps, limit);
    let vars: Vec<_> = group
        .states
        .iter()
        .map(|state| state.vars.clone())
        .collect();
    *group.steps = 0;
    for state in &mut group.states {
        state.vars.clear();
    }
    assert_eq!(group.scheduler_block(stmts).unwrap().len(), 4);
    assert_eq!(*group.steps, limit);
    for (state, expected) in group.states.iter().zip(vars) {
        assert_eq!(state.vars, expected);
    }
}

#[test]
fn scheduler_frame_multilane_loop_tick_budget_matches_production() {
    use radix_kir::build::expr as eb;
    let stmts = vec![Stmt::For {
        var: VarId(7),
        from: Expr::u32(0),
        to: eb::add(Expr::ThreadId(Axis::X), Expr::u32(1)),
        step: Size::lit(1),
        law: None,
        body: vec![],
    }];
    scheduler_frame_compare_group_ticks(&stmts, 4);
}

#[test]
fn scheduler_frame_nested_loop_ticks_distinguish_outer_iterations() {
    let stmts = vec![Stmt::For {
        var: VarId(7),
        from: Expr::u32(0),
        to: Expr::u32(2),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Loop {
            body: vec![Stmt::Break],
        }],
    }];
    scheduler_frame_compare_group_ticks(&stmts, 12);
}

#[test]
fn scheduler_actual_kir_subgroups_exchange_and_resume_stores() {
    use radix_kir::build::expr as eb;
    let stmts = vec![
        Stmt::Store {
            target: eb::shared_at("s", Expr::ThreadId(Axis::X)),
            value: eb::add(Expr::ThreadId(Axis::X), Expr::u32(10)),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupShuffle {
                value: Box::new(eb::load(eb::shared_at("s", Expr::ThreadId(Axis::X)))),
                src_lane: Box::new(Expr::u32(0)),
            },
        },
        Stmt::Let {
            var: VarId(2),
            value: Expr::SubgroupLane,
        },
    ];
    let (result, vars, steps, _) = scheduler_actual_run(&stmts, 2);
    assert_eq!(result.unwrap().len(), 4);
    for (i, vars) in vars.iter().enumerate() {
        assert_eq!(
            vars.get(&VarId(1)),
            Some(&Value::Int(if i < 2 { 10 } else { 12 }))
        );
        assert_eq!(vars.get(&VarId(2)), Some(&Value::Int((i % 2) as i128)));
    }
    assert_eq!(steps, 12);
}

#[test]
fn scheduler_actual_kir_partial_subgroup_and_source_bounds() {
    let exchange = |source| {
        vec![Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupShuffle {
                value: Box::new(Expr::ThreadId(Axis::X)),
                src_lane: Box::new(Expr::u32(source)),
            },
        }]
    };
    let (result, vars, _, _) = scheduler_actual_run(&exchange(0), 3);
    assert_eq!(result.unwrap().len(), 4);
    for (index, vars) in vars.iter().enumerate() {
        assert_eq!(
            vars.get(&VarId(1)),
            Some(&Value::Int(if index < 3 { 0 } else { 3 }))
        );
    }

    // Lane 1 exists in the first subgroup, but not in the final singleton.
    let (result, vars, _, _) = scheduler_actual_run(&exchange(1), 3);
    assert!(
        matches!(result, Err(OracleError::TypeMismatch { context }) if context == "subgroup source outside subgroup")
    );
    for vars in &vars[..3] {
        assert_eq!(vars.get(&VarId(1)), Some(&Value::Int(1)));
    }
    assert!(!vars[3].contains_key(&VarId(1)));
}

#[test]
fn scheduler_actual_kir_workgroup_broadcast_takes_lane_zeros_value() {
    let stmts = vec![Stmt::Let {
        var: VarId(1),
        value: Expr::WorkgroupBroadcast {
            value: Box::new(Expr::ThreadId(Axis::X)),
        },
    }];
    let (result, vars, _, _) = scheduler_actual_run(&stmts, 4);
    assert_eq!(result.unwrap().len(), 4);
    for vars in &vars[..4] {
        assert_eq!(vars.get(&VarId(1)), Some(&Value::Int(0)));
    }
}

#[test]
fn scheduler_actual_kir_rejects_wait_for_exited_lane() {
    use radix_kir::build::expr as eb;
    let stmts = vec![Stmt::If {
        cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
        then_block: vec![Stmt::Return],
        else_block: vec![Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupBroadcast {
                value: Box::new(Expr::u32(1)),
                lane: Box::new(Expr::u32(0)),
            },
        }],
    }];
    let (result, _, _, _) = scheduler_actual_run(&stmts, 2);
    assert!(matches!(result, Err(OracleError::Unsupported { .. })));
}

#[test]
fn scheduler_actual_kir_nested_exchange_in_repeated_loop() {
    let exchange = |value| Expr::SubgroupShuffle {
        value: Box::new(value),
        src_lane: Box::new(Expr::u32(0)),
    };
    let stmts = vec![Stmt::For {
        var: VarId(2),
        from: Expr::u32(0),
        to: Expr::u32(3),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Let {
            var: VarId(1),
            value: exchange(exchange(Expr::ThreadId(Axis::X))),
        }],
    }];
    let (result, vars, steps, _) = scheduler_actual_run(&stmts, 2);
    assert_eq!(steps, 15);
    assert_eq!(result.unwrap().len(), 4);
    for (i, vars) in vars.iter().enumerate() {
        assert_eq!(vars.get(&VarId(1)), Some(&Value::Int((i / 2 * 2) as i128)));
        assert_eq!(vars.get(&VarId(2)), Some(&Value::Int(2)));
    }
}

#[test]
fn scheduler_actual_kir_mismatch_does_not_block_other_subgroup() {
    use radix_kir::build::expr as eb;
    let broadcast = || Expr::SubgroupBroadcast {
        value: Box::new(Expr::ThreadId(Axis::X)),
        lane: Box::new(Expr::u32(0)),
    };
    let stmts = vec![Stmt::If {
        cond: eb::lt(Expr::ThreadId(Axis::X), Expr::u32(2)),
        then_block: vec![Stmt::If {
            cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
            then_block: vec![Stmt::Let {
                var: VarId(1),
                value: broadcast(),
            }],
            else_block: vec![Stmt::Let {
                var: VarId(1),
                value: broadcast(),
            }],
        }],
        else_block: vec![Stmt::Let {
            var: VarId(1),
            value: broadcast(),
        }],
    }];
    let (result, vars, _, _) = scheduler_actual_run(&stmts, 2);
    assert!(matches!(result, Err(OracleError::Unsupported { .. })));
    assert_eq!(vars[2].get(&VarId(1)), Some(&Value::Int(2)));
    assert_eq!(vars[3].get(&VarId(1)), Some(&Value::Int(2)));
}

#[test]
fn scheduler_actual_kir_fault_detail_and_error_propagation() {
    use radix_kir::build::expr as eb;
    let faulting = vec![Stmt::Fault(radix_kir::ir::FaultRecord {
        code: 42,
        detail: Some(Expr::SubgroupLane),
    })];
    let (result, _, steps, fault) = scheduler_actual_run(&faulting, 2);
    assert_eq!(result.unwrap().len(), 4);
    let fault = fault.unwrap();
    assert_eq!(fault.lane, 0);
    assert!(matches!(
        fault.kind,
        FaultKind::Explicit {
            code: 42,
            detail: Some(Value::Int(0))
        }
    ));
    assert_eq!(steps, 4);

    let stmts = vec![Stmt::If {
        cond: eb::lt(Expr::ThreadId(Axis::X), Expr::u32(2)),
        then_block: vec![Stmt::If {
            cond: eb::eq(Expr::SubgroupLane, Expr::u32(0)),
            then_block: vec![Stmt::Return],
            else_block: vec![Stmt::Let {
                var: VarId(1),
                value: Expr::SubgroupBroadcast {
                    value: Box::new(Expr::u32(1)),
                    lane: Box::new(Expr::u32(0)),
                },
            }],
        }],
        else_block: vec![Stmt::Let {
            var: VarId(1),
            value: Expr::Var(VarId(999)),
        }],
    }];
    let (result, _, _, _) = scheduler_actual_run(&stmts, 2);
    assert!(matches!(
        result,
        Err(OracleError::UndefinedVariable(VarId(999)))
    ));
}

#[test]
fn scheduler_actual_kir_rejects_zero_subgroup_width() {
    let (result, _, _, _) = scheduler_actual_run(&[], 0);
    assert!(matches!(result, Err(OracleError::TypeMismatch { .. })));
}

/// An explicit FMA must round only once in both expression evaluators.
#[test]
fn fma_rounds_once_in_both_expression_evaluators() {
    use radix_kir::build::expr as eb;

    let a32 = f32::from_bits(0x3f80_0001);
    let b32 = f32::from_bits(0x3f7f_fffe);
    let a64 = f64::from_bits(0x3ff0_0000_0000_0001);
    let b64 = f64::from_bits(0x3fef_ffff_ffff_fffe);
    let cases = [
        (
            eb::fma(eb::lit_f32(a32), eb::lit_f32(b32), eb::lit_f32(-1.0)),
            Value::F32(a32.mul_add(b32, -1.0)),
        ),
        (
            eb::fma(eb::lit_f64(a64), eb::lit_f64(b64), eb::lit_f64(-1.0)),
            Value::F64(a64.mul_add(b64, -1.0)),
        ),
    ];
    assert_ne!(a32.mul_add(b32, -1.0), a32 * b32 - 1.0);
    assert_ne!(a64.mul_add(b64, -1.0), a64 * b64 - 1.0);
    for (expr, expected) in cases {
        let mut memory = Memory::new();
        let direct = scheduler_expr_lane(&mut memory, &mut scheduler_expr_vars(), |lane| {
            lane.eval(&expr)
        });
        let resumed = scheduler_expr_unsuspended(&mut memory, &expr, &mut scheduler_expr_vars());
        assert_eq!(
            scheduler_expr_outcome(direct.as_ref()),
            Ok(expected.clone())
        );
        assert_eq!(scheduler_expr_outcome(resumed.as_ref()), Ok(expected));
    }
}

/// Packed FMA and scalar-multiplicand broadcast round per lane, while
/// mismatched lane counts and element carriers remain rejected.
#[test]
fn fma_packed_broadcast_and_rejection_match_both_evaluators() {
    use radix_kir::build::expr as eb;

    let a = f32::from_bits(0x3f80_0001);
    let b = f32::from_bits(0x3f7f_fffe);
    let fused = Value::F32(a.mul_add(b, -1.0));
    let expr = eb::fma(eb::var(VarId(0)), eb::var(VarId(1)), eb::var(VarId(2)));
    let inputs = [
        (
            Value::Vector(vec![Value::F32(a), Value::F32(a)]),
            Value::Vector(vec![Value::F32(b), Value::F32(b)]),
            Value::Vector(vec![Value::F32(-1.0), Value::F32(-1.0)]),
            Some(Value::Vector(vec![fused.clone(), fused.clone()])),
        ),
        (
            Value::F32(a),
            Value::Vector(vec![Value::F32(b), Value::F32(b)]),
            Value::Vector(vec![Value::F32(-1.0), Value::F32(-1.0)]),
            Some(Value::Vector(vec![fused.clone(), fused])),
        ),
        (
            Value::F32(a),
            Value::Vector(vec![Value::F32(b)]),
            Value::Vector(vec![Value::F32(-1.0), Value::F32(-1.0)]),
            None,
        ),
        (
            Value::F32(a),
            Value::Vector(vec![Value::F64(f64::from(b))]),
            Value::Vector(vec![Value::F32(-1.0)]),
            None,
        ),
    ];
    for (a, b, c, expected) in inputs {
        let vars = BTreeMap::from([(VarId(0), a), (VarId(1), b), (VarId(2), c)]);
        let mut memory = Memory::new();
        let direct = scheduler_expr_lane(&mut memory, &mut vars.clone(), |lane| lane.eval(&expr));
        let resumed = scheduler_expr_unsuspended(&mut memory, &expr, &mut vars.clone());
        match expected {
            Some(value) => {
                assert_eq!(scheduler_expr_outcome(direct.as_ref()), Ok(value.clone()));
                assert_eq!(scheduler_expr_outcome(resumed.as_ref()), Ok(value));
            }
            None => {
                assert!(direct.is_err());
                assert_eq!(
                    scheduler_expr_outcome(direct.as_ref()),
                    scheduler_expr_outcome(resumed.as_ref())
                );
            }
        }
    }
}

#[test]
fn scheduler_actual_kir_inactive_lane_blocks_exchange_but_not_other_subgroup() {
    let stmts = vec![Stmt::Let {
        var: VarId(1),
        value: Expr::SubgroupBroadcast {
            value: Box::new(Expr::ThreadId(Axis::X)),
            lane: Box::new(Expr::u32(0)),
        },
    }];
    let (result, vars, _, _) = scheduler_actual_run_active(&stmts, 2, &[0, 2, 3]);
    assert!(matches!(result, Err(OracleError::Unsupported { .. })));
    assert_eq!(vars[2].get(&VarId(1)), Some(&Value::Int(2)));
    assert_eq!(vars[3].get(&VarId(1)), Some(&Value::Int(2)));
    assert!(!vars[1].contains_key(&VarId(1)));
    let (result, _, _, _) = scheduler_actual_run_active(&stmts, 2, &[2, 3]);
    assert_eq!(result.unwrap().len(), 2);
}

#[test]
fn scheduler_actual_kir_stores_and_loads_after_exchange() {
    use radix_kir::build::expr as eb;
    let stmts = vec![
        Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupShuffle {
                value: Box::new(Expr::ThreadId(Axis::X)),
                src_lane: Box::new(Expr::u32(0)),
            },
        },
        Stmt::Store {
            target: eb::shared_at("s", Expr::ThreadId(Axis::X)),
            value: eb::add(Expr::Var(VarId(1)), Expr::ThreadId(Axis::X)),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Let {
            var: VarId(3),
            value: Expr::SubgroupBroadcast {
                value: Box::new(Expr::ThreadId(Axis::X)),
                lane: Box::new(Expr::u32(0)),
            },
        },
        Stmt::Let {
            var: VarId(2),
            value: eb::load(eb::shared_at("s", Expr::Var(VarId(3)))),
        },
    ];
    let (result, vars, steps, _) = scheduler_actual_run(&stmts, 2);
    assert_eq!(result.unwrap().len(), 4);
    assert_eq!(steps, 16);
    for (i, vars) in vars.iter().enumerate() {
        assert_eq!(vars.get(&VarId(2)), Some(&Value::Int((i / 2 * 4) as i128)));
    }
}

fn scheduler_synthetic_pause_group(f: impl FnOnce(&mut Group<'_>)) {
    let mut memory = Memory::new();
    let mut shared = Memory::new().with_buffer("s", Buffer::zeroed(ScalarType::U32, 4));
    let mut scratch = Memory::new();
    let bindings = NamedExtents::new();
    let mut steps = 0;
    let mut fault = None;
    let mut group = Group {
        kernel_params: &[],
        memory: &mut memory,
        shared: &mut shared,
        scratch: &mut scratch,
        bindings: &bindings,
        workgroup: [4, 1, 1],
        coordinates: [0, 0, 0],
        states: (0..4)
            .map(|_| State {
                vars: BTreeMap::new(),
                var_types: BTreeMap::new(),
                private: Memory::new(),
            })
            .collect(),
        steps: &mut steps,
        config: Config::default(),
        fault: &mut fault,
        lane_base: 0,
        subgroup_width: 2,
        legalized: false,
    };
    f(&mut group);
}

#[test]
fn scheduler_synthetic_pause_store_phases_nested_and_rearmed() {
    use radix_kir::build::expr as eb;
    let stmts = vec![Stmt::For {
        var: VarId(7),
        from: Expr::u32(0),
        to: Expr::u32(2),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::If {
            cond: eb::eq(Expr::u32(1), Expr::u32(1)),
            then_block: vec![Stmt::Store {
                target: eb::shared_at("s", eb::load(eb::shared_at("s", Expr::u32(0)))),
                value: eb::load(eb::shared_at("s", Expr::u32(2))),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
            else_block: vec![],
        }],
    }];
    scheduler_synthetic_pause_group(|group| {
        group
            .shared
            .buffers
            .get_mut("s")
            .unwrap()
            .write(0, &Value::Int(1), StorePolicy::Plain)
            .unwrap();
        group
            .shared
            .buffers
            .get_mut("s")
            .unwrap()
            .write(2, &Value::Int(10), StorePolicy::Plain)
            .unwrap();
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0]);
        scheduler.arm(0, StorePause::Value);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(*group.steps, 2); // loop tick and store tick
        group
            .shared
            .buffers
            .get_mut("s")
            .unwrap()
            .write(0, &Value::Int(3), StorePolicy::Plain)
            .unwrap();
        group
            .shared
            .buffers
            .get_mut("s")
            .unwrap()
            .write(2, &Value::Int(11), StorePolicy::Plain)
            .unwrap();
        scheduler.arm(0, StorePause::Write);
        scheduler.release(0);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(*group.steps, 2);
        assert_eq!(
            group.shared.buffer("s").unwrap().read(1).unwrap(),
            Value::Int(0)
        );
        group
            .shared
            .buffers
            .get_mut("s")
            .unwrap()
            .write(2, &Value::Int(12), StorePolicy::Plain)
            .unwrap();
        scheduler.arm(0, StorePause::Write);
        scheduler.release(0);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(
            group.shared.buffer("s").unwrap().read(1).unwrap(),
            Value::Int(11)
        );
        assert_eq!(
            group.shared.buffer("s").unwrap().read(3).unwrap(),
            Value::Int(0)
        );
        assert_eq!(*group.steps, 4);
        scheduler.release(0);
        assert!(!group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(
            group.shared.buffer("s").unwrap().read(3).unwrap(),
            Value::Int(12)
        );
        assert_eq!(scheduler.exits.len(), 1);
        assert_eq!(*group.steps, 4);
    });
}

#[test]
fn scheduler_synthetic_pause_independent_subgroup_and_eventual_mismatch() {
    use radix_kir::build::expr as eb;
    let stmts = vec![Stmt::If {
        cond: eb::eq(Expr::ThreadId(Axis::X), Expr::u32(0)),
        then_block: vec![
            Stmt::Store {
                target: eb::shared_at("s", Expr::u32(0)),
                value: Expr::u32(9),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
            Stmt::Return,
        ],
        else_block: vec![Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupBroadcast {
                value: Box::new(Expr::ThreadId(Axis::X)),
                lane: Box::new(Expr::u32(0)),
            },
        }],
    }];
    scheduler_synthetic_pause_group(|group| {
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0, 1, 2, 3]);
        scheduler.arm(0, StorePause::Write);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert!(matches!(scheduler.states[1], SchedulerStatus::Waiting(..)));
        assert_eq!(group.states[2].vars.get(&VarId(1)), Some(&Value::Int(2)));
        assert_eq!(group.states[3].vars.get(&VarId(1)), Some(&Value::Int(2)));
        scheduler.release(0);
        assert!(matches!(
            group.scheduler_run(&mut scheduler),
            Err(OracleError::Unsupported { .. })
        ));
        assert!(
            scheduler
                .exits
                .iter()
                .any(|(lane, flow)| *lane == 0 && matches!(flow, Flow::Return))
        );
        assert_eq!(
            group.shared.buffer("s").unwrap().read(0).unwrap(),
            Value::Int(9)
        );
    });
}

#[test]
fn scheduler_synthetic_pause_all_parked_and_faults() {
    use radix_kir::build::expr as eb;
    let stmts = vec![
        Stmt::Store {
            target: eb::shared_at("s", Expr::ThreadId(Axis::X)),
            value: Expr::ThreadId(Axis::X),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Fault(radix_kir::ir::FaultRecord {
            code: 42,
            detail: Some(Expr::ThreadId(Axis::X)),
        }),
    ];
    scheduler_synthetic_pause_group(|group| {
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0, 1, 2, 3]);
        for lane in 0..4 {
            scheduler.arm(lane, StorePause::Value);
        }
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert!(
            scheduler
                .states
                .iter()
                .all(|state| matches!(state, SchedulerStatus::Parked))
        );
        assert_eq!(*group.steps, 4);
        scheduler.release(2);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(group.fault.as_ref().unwrap().lane, 2);
        assert_eq!(scheduler.exits[0].0, 2);
        for lane in [0, 1, 3] {
            scheduler.release(lane);
        }
        assert!(!group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(
            scheduler.exits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![2, 0, 1, 3]
        );
        assert_eq!(group.fault.as_ref().unwrap().lane, 0);
        assert_eq!(*group.steps, 8);
    });
}

#[test]
fn scheduler_synthetic_pause_release_completes_exchange_and_orders_writes() {
    use radix_kir::build::expr as eb;
    let stmts = vec![
        Stmt::Store {
            target: eb::shared_at("s", Expr::u32(0)),
            value: Expr::ThreadId(Axis::X),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::SubgroupBroadcast {
                value: Box::new(eb::load(eb::shared_at("s", Expr::u32(0)))),
                lane: Box::new(Expr::u32(0)),
            },
        },
    ];
    scheduler_synthetic_pause_group(|group| {
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0, 1]);
        scheduler.arm(0, StorePause::Write);
        scheduler.arm(1, StorePause::Write);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        scheduler.release(1);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(
            group.shared.buffer("s").unwrap().read(0).unwrap(),
            Value::Int(1)
        );
        assert!(matches!(scheduler.states[1], SchedulerStatus::Waiting(..)));
        scheduler.release(0);
        assert!(!group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(
            group.shared.buffer("s").unwrap().read(0).unwrap(),
            Value::Int(0)
        );
        assert_eq!(group.states[0].vars.get(&VarId(1)), Some(&Value::Int(0)));
        assert_eq!(group.states[1].vars.get(&VarId(1)), Some(&Value::Int(0)));
        assert_eq!(*group.steps, 4);
    });
}

#[test]
fn scheduler_synthetic_pause_does_not_defer_errors() {
    use radix_kir::build::expr as eb;
    let stmts = vec![Stmt::If {
        cond: eb::eq(Expr::ThreadId(Axis::X), Expr::u32(0)),
        then_block: vec![Stmt::Store {
            target: eb::shared_at("s", Expr::u32(0)),
            value: Expr::u32(9),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }],
        else_block: vec![Stmt::Let {
            var: VarId(1),
            value: Expr::Var(VarId(999)),
        }],
    }];
    scheduler_synthetic_pause_group(|group| {
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0, 1]);
        scheduler.arm(0, StorePause::Write);
        assert!(matches!(
            group.scheduler_run(&mut scheduler),
            Err(OracleError::UndefinedVariable(VarId(999)))
        ));
        assert!(matches!(scheduler.states[0], SchedulerStatus::Parked));
        assert_eq!(
            group.shared.buffer("s").unwrap().read(0).unwrap(),
            Value::Int(0)
        );
    });
}

#[test]
fn scheduler_synthetic_pause_cycle_preserves_break() {
    use radix_kir::build::expr as eb;
    let stmts = vec![
        Stmt::Loop {
            body: vec![
                Stmt::Store {
                    target: eb::shared_at("s", Expr::u32(0)),
                    value: Expr::u32(7),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
                Stmt::Break,
            ],
        },
        Stmt::Return,
    ];
    scheduler_synthetic_pause_group(|group| {
        let mut scheduler = TestScheduler::new(&stmts, 4, &[0]);
        scheduler.arm(0, StorePause::Write);
        assert!(group.scheduler_run(&mut scheduler).unwrap());
        assert_eq!(*group.steps, 2);
        scheduler.release(0);
        assert!(!group.scheduler_run(&mut scheduler).unwrap());
        assert!(matches!(scheduler.exits.as_slice(), [(0, Flow::Return)]));
        assert_eq!(*group.steps, 4);
        assert_eq!(
            group.shared.buffer("s").unwrap().read(0).unwrap(),
            Value::Int(7)
        );
    });
}

#[test]
fn scheduler_boolean_fold_identities_and_values() {
    use radix_kir::build::expr as eb;
    use radix_kir::fold::Domain;

    for (op, count, value, expected) in [
        (FoldOp::All, 0, false, true),
        (FoldOp::Any, 0, true, false),
        (FoldOp::All, 3, true, true),
        (FoldOp::All, 3, false, false),
        (FoldOp::Any, 3, true, true),
        (FoldOp::Any, 3, false, false),
    ] {
        let fold = Stmt::Fold(Fold {
            op,
            ty: ScalarType::Bool,
            domain: Domain {
                count: Size::lit(count),
                index: VarId(20),
                elem: Box::new(eb::lit_bool(value)),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::defined(1),
            result: VarId(21),
        });
        let (flow, _, _, vars, _) = scheduler_frame_block_run(&[fold], 4, 100);
        assert_eq!(flow, Ok("next".into()));
        assert_eq!(vars.get(&VarId(21)), Some(&Value::Bool(expected)));
    }
}
