//! An `f32` remainder, `exp` and `ln` in a lane kernel: a kernel rounds at its
//! declared width on every device, so the remainder names no `f64` on Apple
//! Metal, and `exp` and `ln` name no `f64` on any target.
//!
//! * The remainder is `fmod` of two binary32 values (exact in binary32) and
//!   one correction add whose double rounding through binary64 is innocuous,
//!   so the binary32 program and the binary64 program write the same bits for
//!   every operand pair, checked here on the oracle over a sweep.
//! * `exp` and `ln` are the target's own `f32` functions, within the kernel
//!   tolerance of the binary64 result rounded to `f32`; the runner's domain and
//!   finiteness faults are decided by the binary32 operand and fire for the
//!   same operands, on Metal and on the CPU device's Cranelift printer alike.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::capability::{Feature, required};
use radix_kir::{FAULT_FATAL_ARITHMETIC, Program, ScalarType, Target};
use radix_kir_oracle::FaultKind;
use radix_mir::{MirBinOp, MirConstant, MirConversionFlavor, MirOperand, MirUnOp};
use radix_types::{NumericWidth, Primitive};

/// The single-lane kernel `out[0] = in[0] op in[1]` over `f32` cells, lowered
/// for `target`.
fn binary_kernel(op: MirBinOp, target: &Target) -> Program {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let tensor = types.tensor(f32_ty);
    let mut body = Body::new();
    body.binary(
        cell(OUTPUT, 0),
        f32_ty,
        op,
        cell_operand(INPUT, 0),
        cell_operand(INPUT, 1),
    );
    lower_kernel_on(&mut types, tensor, CELLS, f32_ty, f32_ty, body, target)
        .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

/// The single-lane kernel `out[0] = op(in[0])` over `f32` cells.
fn unary_kernel(op: MirUnOp, target: &Target) -> Program {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let tensor = types.tensor(f32_ty);
    let mut body = Body::new();
    body.unary(cell(OUTPUT, 0), f32_ty, op, cell_operand(INPUT, 0));
    lower_kernel_on(&mut types, tensor, CELLS, f32_ty, f32_ty, body, target)
        .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

fn bits(values: &[f32]) -> Vec<i64> {
    values.iter().map(|v| i64::from(v.to_bits())).collect()
}

/// The output cell `0` of a run over `input`, as an `f32`, and the fault.
fn run(program: &Program, input: &[f32]) -> (f32, Option<FaultKind>) {
    let outcome = run_program(program, ScalarType::F32, &bits(input), ScalarType::F32);
    (f32::from_bits(outcome.out[0] as u32), outcome.fault)
}

fn needs_binary64(program: &Program) -> bool {
    required(program)
        .iter()
        .any(|requirement| requirement.feature == Feature::Float64)
}

/// Every target the kernel printers are exercised on here: the GPU printers
/// and the CPU device's Cranelift printer.
fn every_target() -> Vec<Target> {
    vec![
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ]
}

/// The fault the runner's `exp`/`ln` contract raises.
fn fatal_arithmetic() -> Option<FaultKind> {
    Some(FaultKind::Explicit {
        code: FAULT_FATAL_ARITHMETIC,
        detail: None,
    })
}

#[test]
fn an_f32_remainder_needs_no_binary64_and_gives_the_binary64_bits() {
    let metal = binary_kernel(MirBinOp::Mod, &Target::metal());
    let host = binary_kernel(MirBinOp::Mod, &Target::cranelift());
    assert!(!needs_binary64(&metal), "{:?}", required(&metal));
    assert!(needs_binary64(&host), "the baseline is the binary64 form");
    let operands = [
        0.0_f32,
        -0.0,
        1.0,
        -1.0,
        0.3,
        -0.3,
        2.5,
        -2.5,
        7.0,
        -7.0,
        1.0e-30,
        -1.0e-30,
        3.0e7,
        -3.0e7,
        1.0e20,
        -1.0e20,
        123456.789,
        0.1,
        16777216.0,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut compared = 0;
    for a in operands {
        for b in operands {
            let (narrow, narrow_fault) = run(&metal, &[a, b]);
            let (wide, wide_fault) = run(&host, &[a, b]);
            assert_eq!(narrow_fault, wide_fault, "{a} % {b}");
            assert!(
                narrow.to_bits() == wide.to_bits() || (narrow.is_nan() && wide.is_nan()),
                "{a} % {b}: binary32 {narrow} ({:#x}), binary64 {wide} ({:#x})",
                narrow.to_bits(),
                wide.to_bits()
            );
            compared += 1;
        }
    }
    assert_eq!(compared, operands.len() * operands.len());
}

#[test]
fn the_remainder_takes_the_divisors_sign() {
    let metal = binary_kernel(MirBinOp::Mod, &Target::metal());
    assert_eq!(run(&metal, &[5.5, 2.0]).0, 1.5);
    assert_eq!(run(&metal, &[-5.5, 2.0]).0, 0.5);
    assert_eq!(run(&metal, &[5.5, -2.0]).0, -0.5);
    assert_eq!(run(&metal, &[-4.0, 2.0]).0.to_bits(), 0.0_f32.to_bits());
    assert_eq!(run(&metal, &[-4.0, -2.0]).0.to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn an_f32_exp_and_ln_need_no_binary64_on_every_target() {
    for target in every_target() {
        for op in [MirUnOp::Exp, MirUnOp::Log] {
            let program = unary_kernel(op, &target);
            assert!(
                !needs_binary64(&program),
                "{op:?} on {}: {:?}",
                target.id,
                required(&program)
            );
        }
    }
}

#[test]
fn exp_and_ln_are_within_tolerance_of_the_binary64_result() {
    for target in [Target::metal(), Target::cranelift()] {
        let exp = unary_kernel(MirUnOp::Exp, &target);
        for x in [-20.0_f32, -1.0, -0.5, 0.0, 0.25, 1.0, 10.0, 60.0, 88.0] {
            let (value, fault) = run(&exp, &[x]);
            assert_eq!(fault, None, "exp({x}) on {}", target.id);
            let want = f64::from(x).exp() as f32;
            assert!(
                (value - want).abs() <= want.abs() * 4.0 * f32::EPSILON,
                "exp({x}) on {} = {value}, want {want}",
                target.id
            );
        }
        let ln = unary_kernel(MirUnOp::Log, &target);
        for x in [1.0e-30_f32, 0.001, 0.5, 1.0, 2.0, 10.0, 1.0e30] {
            let (value, fault) = run(&ln, &[x]);
            assert_eq!(fault, None, "ln({x}) on {}", target.id);
            let want = f64::from(x).ln() as f32;
            assert!(
                (value - want).abs() <= want.abs() * 4.0 * f32::EPSILON + 1.0e-7,
                "ln({x}) on {} = {value}, want {want}",
                target.id
            );
        }
    }
}

#[test]
fn ln_faults_where_the_runner_does() {
    for target in [Target::metal(), Target::cranelift()] {
        let ln = unary_kernel(MirUnOp::Log, &target);
        for x in [
            0.0_f32,
            -0.0,
            -1.0,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::INFINITY,
        ] {
            assert_eq!(
                run(&ln, &[x]).1,
                fatal_arithmetic(),
                "ln({x}) on {}",
                target.id
            );
        }
        // A finite positive operand is in the domain and stays finite.
        for x in [f32::MIN_POSITIVE, 0.5, 1.0, f32::MAX] {
            assert_eq!(run(&ln, &[x]).1, None, "ln({x}) on {}", target.id);
        }
    }
}

#[test]
fn exp_faults_exactly_where_the_runner_does() {
    for target in [Target::metal(), Target::cranelift()] {
        let exp = unary_kernel(MirUnOp::Exp, &target);
        // `exp(100)` overflows binary32 but not binary64: the runner stores
        // infinity and does not fault.
        assert_eq!(
            run(&exp, &[100.0]),
            (f32::INFINITY, None),
            "exp(100) on {}",
            target.id
        );
        // Above the binary64 limit it faults; a NaN does too.
        for x in [710.0_f32, 1.0e6, f32::INFINITY, f32::NAN] {
            assert_eq!(
                run(&exp, &[x]).1,
                fatal_arithmetic(),
                "exp({x}) on {}",
                target.id
            );
        }
        for x in [709.0_f32, 709.78, f32::NEG_INFINITY, -1000.0] {
            assert_eq!(run(&exp, &[x]).1, None, "exp({x}) on {}", target.id);
        }
    }
}

#[test]
fn zero_f64_cast_to_f32_needs_no_binary64_on_metal() {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F64);
    let tensor = types.tensor(f32_ty);
    let mut body = Body::new();
    body.convert(
        cell(OUTPUT, 0),
        MirOperand::Constant(MirConstant::Float(0.0)),
        f64_ty,
        f32_ty,
        MirConversionFlavor::Runtime,
        None,
    );
    let metal = lower_kernel_on(
        &mut types,
        tensor,
        CELLS,
        f32_ty,
        f32_ty,
        body,
        &Target::metal(),
    )
    .expect("0.0 -> f32 lowers for Metal");
    assert!(!needs_binary64(&metal), "{:?}", required(&metal));
    assert_eq!(run(&metal, &[0.0]).0.to_bits(), 0.0_f32.to_bits());
}
