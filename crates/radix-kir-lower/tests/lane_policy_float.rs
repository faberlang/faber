//! Policy-float lanes: `trapping<f32>` slots and cells lower, a trapping
//! store faults on a non-finite value, and a value read from a trapping
//! float cell or local carries the finite fact to an extremum, whose NaN
//! selects are gone. A saturating cell evaluates as the bare float and
//! neither faults nor carries the fact. The kernels are hand-built MIR,
//! lowered by the product's lane lowering and run on the oracle. End-to-end
//! `@ kernel` admission stays behind the semantic kernel-legality gate, so
//! these hand-built kernels are the proofs until that rule lifts.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ir::CompareOp;
use radix_kir::program::StageWork;
use radix_kir::semantics::NumericError;
use radix_kir::{Expr, FAULT_FATAL_ARITHMETIC, Program, ScalarType, Stmt, Target};
use radix_kir_oracle::FaultKind;
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirCollectionOp, MirConstant, MirIntrinsic, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId,
};
use radix_types::{FloatPolicy, IndexExpr, NumericWidth, Primitive, Type, TypeId};

fn local_place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn temp_place(id: u32) -> MirPlace {
    MirPlace::temp(MirTempId(id))
}

fn f32_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32)
}

fn f64_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F64)
}

fn policy_f32(types: &mut Types, policy: FloatPolicy) -> TypeId {
    types
        .table
        .intern(Type::PolicyFloat(policy, NumericWidth::F32))
}

/// `place ← lhs.maximum(rhs)`.
fn maximum(place: MirPlace, ty: TypeId, lhs: MirOperand, rhs: MirOperand, body: &mut Body) {
    body.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Maximum),
                args: vec![lhs, rhs],
                return_ty: mir(ty),
            },
        },
        span: Span::default(),
    });
}

/// `t2 = b0[0] * b0[1] * b0[0]`: two multiplies of large finite values
/// overflow the f32 carrier, so the stored value is a computed infinity.
fn computed_infinity(types: &mut Types, cell_ty: TypeId, body: &mut Body, dest: MirPlace) {
    let plain = f32_ty(types);
    let (a, b) = (body.local(plain), body.local(plain));
    let (t1, t2) = (body.temp(plain), body.temp(plain));
    body.copy(local_place(a), plain, cell_operand(INPUT, 0));
    body.copy(local_place(b), plain, cell_operand(INPUT, 1));
    body.binary(temp_place(t1), plain, MirBinOp::Mul, local(a), local(b));
    body.binary(temp_place(t2), plain, MirBinOp::Mul, temp(t1), local(a));
    body.copy(dest, cell_ty, temp(t2));
}

fn cell_output() -> MirPlace {
    cell(OUTPUT, 0)
}

fn lowered(types: &mut Types, input_elem: TypeId, out_elem: TypeId, body: Body) -> Program {
    let in_tensor = types.tensor(input_elem);
    lower_kernel_on(
        types,
        in_tensor,
        CELLS,
        input_elem,
        out_elem,
        body,
        &Target::cranelift(),
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

fn kernel_body(program: &Program) -> &[Stmt] {
    match &program.stages[0].work {
        StageWork::Kernel(kernel) => &kernel.body,
        other => panic!("expected a kernel stage, got {other:?}"),
    }
}

/// The NaN selects of an extremum recognize their operand by itself: `a != a`.
fn expr_has_self_ne(expr: &Expr) -> bool {
    match expr {
        Expr::Compare(CompareOp::Ne, l, r) if l == r => true,
        Expr::Unary(_, v) => expr_has_self_ne(v),
        Expr::Arith(_, l, r)
        | Expr::Fma(l, r, _)
        | Expr::MulHi(l, r)
        | Expr::Word { a: l, b: r, .. }
        | Expr::Overflows { a: l, b: r, .. } => expr_has_self_ne(l) || expr_has_self_ne(r),
        Expr::Compare(_, l, r) => expr_has_self_ne(l) || expr_has_self_ne(r),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => expr_has_self_ne(cond) || expr_has_self_ne(then) || expr_has_self_ne(otherwise),
        Expr::Convert { value, .. } => expr_has_self_ne(value),
        Expr::Math { args, .. } | Expr::Decimal { args, .. } => args.iter().any(expr_has_self_ne),
        _ => false,
    }
}

fn block_has_self_ne(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::Store { value, .. } => {
            expr_has_self_ne(value)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            expr_has_self_ne(cond) || block_has_self_ne(then_block) || block_has_self_ne(else_block)
        }
        _ => false,
    })
}

fn has_self_ne(program: &Program) -> bool {
    block_has_self_ne(kernel_body(program))
}

/// A computed infinity stored into a `trapping<f32>` cell faults with the
/// KIR non-finite trap; the same kernel over finite values stores the value.
#[test]
fn a_computed_infinity_stored_into_a_trapping_f32_cell_faults() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    computed_infinity(&mut types, trap, &mut body, cell_output());
    let program = lowered(&mut types, plain, trap, body);
    let big = i64::from(f32::to_bits(3.0e38));
    let outcome = run_program(&program, ScalarType::F32, &[big, big], ScalarType::F32);
    assert_eq!(
        outcome.fault,
        Some(FaultKind::Trap(NumericError::NonFinite {
            to: ScalarType::F32
        }))
    );

    // The finite twin: same lowering, values pass and land.
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    computed_infinity(&mut types, trap, &mut body, cell_output());
    let program = lowered(&mut types, plain, trap, body);
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(3.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(27.0)));
}

/// A saturating cell evaluates as the bare float: an infinity stores as the
/// infinity it is, with no fault.
#[test]
fn a_saturating_f32_cell_stores_an_infinity_without_a_fault() {
    let mut types = Types::new();
    let sat = policy_f32(&mut types, FloatPolicy::Saturating);
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    computed_infinity(&mut types, sat, &mut body, cell_output());
    let program = lowered(&mut types, plain, sat, body);
    let big = i64::from(f32::to_bits(3.0e38));
    let outcome = run_program(&program, ScalarType::F32, &[big, big], ScalarType::F32);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(f32::INFINITY)));
}

/// The finite fact is trapping-only: a saturating cell evaluates as the bare
/// float and proves nothing, so its extremum keeps the NaN selects.
#[test]
fn an_extremum_of_saturating_f32_cell_reads_keeps_the_nan_selects() {
    let mut types = Types::new();
    let sat = policy_f32(&mut types, FloatPolicy::Saturating);
    let mut body = Body::new();
    let result = body.local(sat);
    maximum(
        local_place(result),
        sat,
        cell_operand(INPUT, 0),
        cell_operand(INPUT, 1),
        &mut body,
    );
    body.copy(cell(OUTPUT, 0), sat, local(result));
    let program = lowered(&mut types, sat, sat, body);
    assert!(has_self_ne(&program), "a saturating read proves nothing");
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(9.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));
}

/// An extremum of two reads of a `trapping<f32>` tensor has no NaN selects
/// (the finite fact each load carries), and computes the same value as the
/// plain `f32` twin, whose NaN selects stay.
#[test]
fn an_extremum_of_trapping_f32_cell_reads_drops_the_nan_selects() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let mut body = Body::new();
    let result = body.local(trap);
    maximum(
        local_place(result),
        trap,
        cell_operand(INPUT, 0),
        cell_operand(INPUT, 1),
        &mut body,
    );
    body.copy(cell(OUTPUT, 0), trap, local(result));
    let program = lowered(&mut types, trap, trap, body);
    assert!(
        !has_self_ne(&program),
        "a trapping cell read is known finite: no NaN selects"
    );
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(9.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));

    // The plain twin keeps the NaN selects and agrees on the value.
    let mut types = Types::new();
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    let result = body.local(plain);
    maximum(
        local_place(result),
        plain,
        cell_operand(INPUT, 0),
        cell_operand(INPUT, 1),
        &mut body,
    );
    body.copy(cell(OUTPUT, 0), plain, local(result));
    let program = lowered(&mut types, plain, plain, body);
    assert!(has_self_ne(&program), "a plain read proves nothing");
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(9.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));
}

/// The finite fact also rides on a trapping-float local: an extremum of two
/// locals whose stores checked drops the NaN selects.
#[test]
fn an_extremum_of_trapping_f32_locals_drops_the_nan_selects() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let mut body = Body::new();
    let (a, b, result) = (body.local(trap), body.local(trap), body.local(trap));
    body.copy(local_place(a), trap, cell_operand(INPUT, 0));
    body.copy(local_place(b), trap, cell_operand(INPUT, 1));
    maximum(local_place(result), trap, local(a), local(b), &mut body);
    body.copy(cell(OUTPUT, 0), trap, local(result));
    let program = lowered(&mut types, trap, trap, body);
    assert!(
        !has_self_ne(&program),
        "a trapping local's store checked: no NaN selects"
    );
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(9.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));
}

/// A finite float literal is a proven-finite operand too: an extremum of a
/// `trapping<f32>` read and a finite literal has no NaN selects, and computes
/// the literal when it is larger.
#[test]
fn a_finite_constant_with_a_trapping_f32_read_drops_the_nan_selects() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let mut body = Body::new();
    let result = body.local(trap);
    maximum(
        local_place(result),
        trap,
        cell_operand(INPUT, 0),
        MirOperand::Constant(MirConstant::Float(7.0)),
        &mut body,
    );
    body.copy(cell(OUTPUT, 0), trap, local(result));
    let program = lowered(&mut types, trap, trap, body);
    assert!(
        !has_self_ne(&program),
        "a finite literal is known finite: no NaN selects"
    );
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(7.0)));
}

/// An infinite literal proves nothing: beside a `trapping<f32>` read the
/// extremum keeps its NaN selects and still returns the infinity.
#[test]
fn an_infinite_constant_with_a_trapping_f32_read_keeps_the_nan_selects() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    let result = body.local(plain);
    maximum(
        local_place(result),
        plain,
        cell_operand(INPUT, 0),
        MirOperand::Constant(MirConstant::Float(f64::INFINITY)),
        &mut body,
    );
    body.copy(cell(OUTPUT, 0), plain, local(result));
    let program = lowered(&mut types, trap, plain, body);
    assert!(
        has_self_ne(&program),
        "an infinity is not proven finite: NaN selects stay"
    );
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(f32::INFINITY)));
}

/// A trapping local's store checks too: an infinity stored into a
/// `trapping<f32>` local faults with the fatal arithmetic fault.
#[test]
fn a_trapping_f32_local_store_of_an_infinity_faults() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let mut body = Body::new();
    let slot = body.local(trap);
    let (a, b) = (body.local(plain), body.local(plain));
    let (t1, t2) = (body.temp(plain), body.temp(plain));
    body.copy(local_place(a), plain, cell_operand(INPUT, 0));
    body.copy(local_place(b), plain, cell_operand(INPUT, 1));
    body.binary(temp_place(t1), plain, MirBinOp::Mul, local(a), local(b));
    body.binary(temp_place(t2), plain, MirBinOp::Mul, temp(t1), local(a));
    body.copy(local_place(slot), trap, temp(t2));
    let program = lowered(&mut types, plain, trap, body);
    let big = i64::from(f32::to_bits(3.0e38));
    let outcome = run_program(&program, ScalarType::F32, &[big, big], ScalarType::F32);
    assert_eq!(
        outcome.fault,
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })
    );
}

/// The trapping check sees the value after it lands on the slot's carrier: a
/// finite f64 stored into a `trapping<f32>` local is coerced first, and one
/// that overflows to an f32 infinity faults instead of storing it (its f64
/// value passes an unchecked `|v| < inf` comparison of the source). A small
/// f64 stores through as the f32 it rounds to.
#[test]
fn a_trapping_f32_local_store_of_an_overflowing_f64_faults() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let wide = f64_ty(&mut types);
    let mut body = Body::new();
    let src = body.local(wide);
    let slot = body.local(trap);
    body.copy(local_place(src), wide, cell_operand(INPUT, 0));
    body.copy(local_place(slot), trap, local(src));
    body.copy(cell(OUTPUT, 0), trap, local(slot));
    let program = lowered(&mut types, wide, trap, body);
    // 1e300 is finite as an f64 and overflows to an infinity as an f32.
    let overflowing = 1e300_f64.to_bits() as i64;
    let outcome = run_program(&program, ScalarType::F64, &[overflowing], ScalarType::F32);
    assert_eq!(
        outcome.fault,
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })
    );

    // The finite twin: 3.0 as an f64 lands as the f32 3.0.
    let outcome = run_program(
        &program,
        ScalarType::F64,
        &[3.0_f64.to_bits() as i64],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(3.0)));
}

/// The lane count of the vector-cell tensors these tests use.
const LANES: u64 = 4;

/// A vector type of `lanes` lanes of `lane`.
fn vector_of(types: &mut Types, lane: TypeId, lanes: u64) -> TypeId {
    let width = types.table.intern_index(IndexExpr::Literal(lanes));
    types.table.vector_with_width(lane, width)
}

/// Lane `lane` of row `row` of the input vector tensor, as an operand.
fn lane_operand(row: i64, lane: i64) -> MirOperand {
    MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![
            MirProjection::Index(int(row)),
            MirProjection::Index(int(lane)),
        ],
    })
}

/// Lane `lane` of row `row` of the output vector tensor, as a place.
fn output_lane(row: i64, lane: i64) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
        projections: vec![
            MirProjection::Index(int(row)),
            MirProjection::Index(int(lane)),
        ],
    }
}

/// An extremum of two lanes of a `trapping<f32>` vec4 cell has no NaN
/// selects (each lane read carries the finite fact, as a scalar cell read
/// does), and computes the same value as its plain-`f32` twin, whose NaN
/// selects stay.
#[test]
fn an_extremum_of_trapping_f32_vector_lanes_drops_the_nan_selects() {
    let input = [
        i64::from(f32::to_bits(3.0)),
        i64::from(f32::to_bits(9.0)),
        i64::from(f32::to_bits(1.0)),
        i64::from(f32::to_bits(2.0)),
    ];

    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let vector = vector_of(&mut types, trap, LANES);
    let mut body = Body::new();
    let result = body.local(trap);
    maximum(
        local_place(result),
        trap,
        lane_operand(0, 0),
        lane_operand(0, 1),
        &mut body,
    );
    body.copy(cell_output(), trap, local(result));
    let program = lowered(&mut types, vector, trap, body);
    assert!(
        !has_self_ne(&program),
        "a trapping lane read is known finite: no NaN selects"
    );
    let outcome = run_program(&program, ScalarType::F32, &input, ScalarType::F32);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));

    // The plain twin keeps the NaN selects and agrees on the value.
    let mut types = Types::new();
    let plain = f32_ty(&mut types);
    let vector = vector_of(&mut types, plain, LANES);
    let mut body = Body::new();
    let result = body.local(plain);
    maximum(
        local_place(result),
        plain,
        lane_operand(0, 0),
        lane_operand(0, 1),
        &mut body,
    );
    body.copy(cell_output(), plain, local(result));
    let program = lowered(&mut types, vector, plain, body);
    assert!(has_self_ne(&program), "a plain lane read proves nothing");
    let outcome = run_program(&program, ScalarType::F32, &input, ScalarType::F32);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], i64::from(f32::to_bits(9.0)));
}

/// The finite vector-lane path must preserve the signed-zero tie in both
/// directions and both operand orders, even without the NaN selects.
#[test]
fn trapping_vector_lane_extrema_preserve_signed_zero() {
    for (op, expected) in [
        (MirCollectionOp::Maximum, 0.0_f32.to_bits()),
        (MirCollectionOp::Minimum, (-0.0_f32).to_bits()),
    ] {
        for (a, b) in [(0.0_f32, -0.0_f32), (-0.0_f32, 0.0_f32)] {
            let mut types = Types::new();
            let trap = policy_f32(&mut types, FloatPolicy::Trapping);
            let vector = vector_of(&mut types, trap, LANES);
            let mut body = Body::new();
            let result = body.local(trap);
            body.statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(local_place(result)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args: vec![lane_operand(0, 0), lane_operand(0, 1)],
                        return_ty: mir(trap),
                    },
                },
                span: Span::default(),
            });
            body.copy(cell_output(), trap, local(result));
            let program = lowered(&mut types, vector, trap, body);
            assert!(!has_self_ne(&program));
            let input = [i64::from(a.to_bits()), i64::from(b.to_bits()), 0, 0];
            let outcome = run_program(&program, ScalarType::F32, &input, ScalarType::F32);
            assert_eq!(outcome.fault, None);
            assert_eq!(outcome.out[0], i64::from(expected));
        }
    }
}

/// The neighboring unproven vector lanes still propagate a NaN from either
/// operand for both extrema.
#[test]
fn plain_vector_lane_extrema_propagate_nan() {
    for op in [MirCollectionOp::Maximum, MirCollectionOp::Minimum] {
        for (a, b) in [(f32::NAN, 1.0_f32), (1.0_f32, f32::NAN)] {
            let mut types = Types::new();
            let plain = f32_ty(&mut types);
            let vector = vector_of(&mut types, plain, LANES);
            let mut body = Body::new();
            let result = body.local(plain);
            body.statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(local_place(result)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args: vec![lane_operand(0, 0), lane_operand(0, 1)],
                        return_ty: mir(plain),
                    },
                },
                span: Span::default(),
            });
            body.copy(cell_output(), plain, local(result));
            let program = lowered(&mut types, vector, plain, body);
            assert!(has_self_ne(&program));
            let input = [i64::from(a.to_bits()), i64::from(b.to_bits()), 0, 0];
            let outcome = run_program(&program, ScalarType::F32, &input, ScalarType::F32);
            assert_eq!(outcome.fault, None);
            assert!(f32::from_bits(outcome.out[0] as u32).is_nan());
        }
    }
}

/// A trapping vector-lane store faults on a non-finite lane: the packed lane
/// store carries the cell's policy through the same trapping store a scalar
/// cell store uses, so the fact each lane read binds stays sound.
#[test]
fn a_trapping_f32_vector_lane_store_of_an_infinity_faults() {
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let vector = vector_of(&mut types, trap, LANES);
    let mut body = Body::new();
    computed_infinity(&mut types, trap, &mut body, output_lane(0, 2));
    let program = lowered(&mut types, plain, vector, body);
    let big = i64::from(f32::to_bits(3.0e38));
    let outcome = run_program(&program, ScalarType::F32, &[big, big], ScalarType::F32);
    assert_eq!(
        outcome.fault,
        Some(FaultKind::Trap(NumericError::NonFinite {
            to: ScalarType::F32
        }))
    );

    // The finite twin: the value lands in the lane it targeted.
    let mut types = Types::new();
    let trap = policy_f32(&mut types, FloatPolicy::Trapping);
    let plain = f32_ty(&mut types);
    let vector = vector_of(&mut types, trap, LANES);
    let mut body = Body::new();
    computed_infinity(&mut types, trap, &mut body, output_lane(0, 2));
    let program = lowered(&mut types, plain, vector, body);
    let outcome = run_program(
        &program,
        ScalarType::F32,
        &[i64::from(f32::to_bits(3.0)), i64::from(f32::to_bits(3.0))],
        ScalarType::F32,
    );
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[2], i64::from(f32::to_bits(27.0)));
}

fn pointwise_extremum_program(
    op: MirCollectionOp,
    width: NumericWidth,
    target: &Target,
    tier: radix_kir::KernelTier,
) -> Program {
    let mut types = Types::new();
    let float = types.table.sized_numeric(Primitive::Float, width);
    let tensor = types.tensor(float);
    let mut body = Body::new();
    let result = body.local(float);
    body.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(local_place(result)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: vec![cell_operand(INPUT, 0), cell_operand(INPUT, 1)],
                return_ty: mir(float),
            },
        },
        span: Span::default(),
    });
    body.copy(cell(OUTPUT, 0), float, local(result));
    // The harness's MIR needs parameter locals declared for projected places.
    for id in [INPUT, OUTPUT] {
        body.locals.push(radix_mir::MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: mir(tensor),
            mutable: true,
            span: Span::default(),
        });
    }
    lower_kernel_on_tier(&mut types, tensor, CELLS, float, float, body, target, tier).unwrap()
}

#[test]
fn pointwise_extrema_backend_modes() {
    use radix_kir::{Determinism, KernelTier};
    for op in [MirCollectionOp::Maximum, MirCollectionOp::Minimum] {
        for width in [NumericWidth::F32, NumericWidth::F64] {
            for (tier, deterministic) in [
                (KernelTier::Unsafe, false),
                (KernelTier::Unsafe, true),
                (KernelTier::Default, false),
                (KernelTier::Relaxed, false),
                (KernelTier::Relaxed, true),
            ] {
                let target = Target::nvptx_sm80();
                let mut program = pointwise_extremum_program(op, width, &target, tier);
                program.determinism = if deterministic {
                    Determinism::Deterministic
                } else {
                    Determinism::Bounded
                };
                radix_kir::validate(&program, &target).unwrap();
            }
        }
        for (tier, deterministic) in [
            (KernelTier::Unsafe, false),
            (KernelTier::Unsafe, true),
            (KernelTier::Default, false),
            (KernelTier::Relaxed, false),
        ] {
            let target = Target::metal();
            let mut program = pointwise_extremum_program(op, NumericWidth::F32, &target, tier);
            program.determinism = if deterministic {
                Determinism::Deterministic
            } else {
                Determinism::Bounded
            };
            radix_kir::validate(&program, &target).unwrap();
        }
    }
}

#[test]
fn pointwise_extrema_strict_special_values() {
    use radix_kir::{Determinism, KernelTier};
    for (op, negative_zero) in [
        (MirCollectionOp::Maximum, false),
        (MirCollectionOp::Minimum, true),
    ] {
        for width in [NumericWidth::F32, NumericWidth::F64] {
            for tier in [KernelTier::Default, KernelTier::Unsafe] {
                let target = Target::nvptx_sm80();
                let mut program = pointwise_extremum_program(op, width, &target, tier);
                program.determinism = Determinism::Deterministic;
                let (scalar, nan, one, pos, neg) = if width == NumericWidth::F32 {
                    (
                        ScalarType::F32,
                        i64::from(f32::NAN.to_bits()),
                        i64::from(1.0f32.to_bits()),
                        0,
                        i64::from((-0.0f32).to_bits()),
                    )
                } else {
                    (
                        ScalarType::F64,
                        f64::NAN.to_bits() as i64,
                        1.0f64.to_bits() as i64,
                        0,
                        (-0.0f64).to_bits() as i64,
                    )
                };
                for input in [[nan, one], [one, nan]] {
                    let result = run_program(&program, scalar, &input, scalar);
                    let is_nan = if scalar == ScalarType::F32 {
                        f32::from_bits(result.out[0] as u32).is_nan()
                    } else {
                        f64::from_bits(result.out[0] as u64).is_nan()
                    };
                    assert!(is_nan, "{op:?} {width:?} {tier:?} {input:?}");
                }
                let subnormal = 1;
                let other = if negative_zero { one } else { pos };
                for input in [[subnormal, other], [other, subnormal]] {
                    let result = run_program(&program, scalar, &input, scalar);
                    assert_eq!(
                        result.out[0], subnormal,
                        "{op:?} {width:?} {tier:?} {input:?}"
                    );
                }
                for input in [[pos, neg], [neg, pos]] {
                    let result = run_program(&program, scalar, &input, scalar);
                    let expected = if negative_zero { neg } else { pos };
                    assert_eq!(
                        result.out[0], expected,
                        "{op:?} {width:?} {tier:?} {input:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn pointwise_extrema_half_remain_expanded() {
    use radix_kir::KernelTier;
    for op in [MirCollectionOp::Maximum, MirCollectionOp::Minimum] {
        for width in [NumericWidth::F16, NumericWidth::BF16] {
            for target in [Target::nvptx_sm80(), Target::metal()] {
                let program = pointwise_extremum_program(op, width, &target, KernelTier::Unsafe);
                radix_kir::validate(&program, &target).unwrap();
            }
        }
    }
}
