//! Scalar math stays at its declared width through lane lowering and PTX emission.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::capability::{Feature, required};
use radix_kir::{Determinism, KernelTier, Program, Target};
use radix_mir::{MirCollectionOp, MirLocalId, MirPlace};
use radix_types::{MirMathFunction, NumericWidth, Primitive};

fn kernel(
    function: MirMathFunction,
    input: NumericWidth,
    output: NumericWidth,
    tier: KernelTier,
) -> Program {
    kernel_on(function, input, output, tier, &Target::nvptx_sm80())
}

fn kernel_on(
    function: MirMathFunction,
    input: NumericWidth,
    output: NumericWidth,
    tier: KernelTier,
    target: &Target,
) -> Program {
    let mut types = Types::new();
    let src = types.table.sized_numeric(Primitive::Float, input);
    let dst = types.table.sized_numeric(Primitive::Float, output);
    let tensor = types.tensor(src);
    let mut body = Body::new();
    let slot = body.local(dst);
    body.round(
        MirPlace::local(MirLocalId(slot)),
        cell_operand(INPUT, 0),
        dst,
        MirCollectionOp::ScalarMath(function),
    );
    body.copy(cell(OUTPUT, 0), dst, local(slot));
    lower_kernel_on_tier(&mut types, tensor, CELLS, src, dst, body, target, tier)
        .expect("scalar math lowers")
}

fn validate_nvptx(program: &Program) {
    let target = Target::nvptx_sm80();
    radix_kir::validate(program, &target).expect("valid KIR");
}

#[test]
fn scalar_transcendentals_use_declared_width() {
    for function in [
        MirMathFunction::Rsqrt,
        MirMathFunction::Exp,
        MirMathFunction::Ln,
        MirMathFunction::Log10,
        MirMathFunction::Sin,
        MirMathFunction::Cos,
        MirMathFunction::Tan,
        MirMathFunction::Atan,
        MirMathFunction::Asin,
        MirMathFunction::Acos,
        MirMathFunction::Sinh,
        MirMathFunction::Cosh,
        MirMathFunction::Tanh,
        MirMathFunction::Exp2,
        MirMathFunction::Log2,
    ] {
        for output in [NumericWidth::F32, NumericWidth::F16, NumericWidth::BF16] {
            let program = kernel(function, NumericWidth::F32, output, KernelTier::Default);
            assert!(
                !required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{function:?} -> {output:?}: {:?}",
                required(&program)
            );
        }
        for (input, output) in [
            (NumericWidth::F64, NumericWidth::F32),
            (NumericWidth::F32, NumericWidth::F64),
        ] {
            let program = kernel(function, input, output, KernelTier::Default);
            assert!(
                required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{function:?} {input:?} -> {output:?}"
            );
        }
    }
}

#[test]
fn scalar_transcendentals_stay_narrow_on_all_kernel_targets() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ] {
        for tier in [KernelTier::Default, KernelTier::Unsafe] {
            let program = kernel_on(
                MirMathFunction::Sin,
                NumericWidth::F32,
                NumericWidth::F32,
                tier,
                &target,
            );
            assert!(
                !required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{} {tier:?}: {:?}",
                target.id,
                required(&program)
            );
        }
    }
}

#[test]
fn scalar_transcendentals_reach_ptx_math_tiers() {
    for function in [
        MirMathFunction::Sin,
        MirMathFunction::Cos,
        MirMathFunction::Exp,
        MirMathFunction::Ln,
        MirMathFunction::Tanh,
        MirMathFunction::Rsqrt,
    ] {
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            let program = kernel(function, NumericWidth::F32, NumericWidth::F32, tier);
            validate_nvptx(&program);
            assert!(
                !required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{function:?} {tier:?}"
            );
        }
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let mut program = kernel(
                function,
                NumericWidth::F32,
                NumericWidth::F32,
                KernelTier::Default,
            );
            program.determinism = determinism;
            validate_nvptx(&program);
            assert!(
                !required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{function:?} {determinism:?}"
            );
        }
        if function != MirMathFunction::Tanh {
            let program = kernel(
                function,
                NumericWidth::F64,
                NumericWidth::F64,
                KernelTier::Unsafe,
            );
            validate_nvptx(&program);
            assert!(
                required(&program)
                    .iter()
                    .any(|r| r.feature == Feature::Float64),
                "{function:?} f64"
            );
        }
    }
}

#[test]
fn narrow_hyperbolic_values_preserve_range_and_small_inputs() {
    use radix_kir::ScalarType;
    use radix_kir_oracle::{Buffer, Memory, Value, run};

    for function in [MirMathFunction::Sinh, MirMathFunction::Cosh] {
        let program = kernel(
            function,
            NumericWidth::F32,
            NumericWidth::F32,
            KernelTier::Default,
        );
        for x in [
            -f32::INFINITY,
            -89.0_f32,
            -1.0,
            -0.001,
            -1.0e-8,
            -0.0,
            0.0,
            1.0e-8,
            0.001,
            0.5,
            1.0,
            10.0,
            89.0,
            90.0,
            f32::INFINITY,
            f32::NAN,
        ] {
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(
                        ScalarType::F32,
                        [x.to_le_bytes().as_slice(), &[0; 28]].concat(),
                    ),
                )
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, CELLS as usize));
            run(&program, &mut memory).expect("oracle runs lowered kernel");
            let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
                panic!("f32 output")
            };
            let expected = if function == MirMathFunction::Sinh {
                x.sinh()
            } else {
                x.cosh()
            };
            if expected.is_nan() {
                assert!(actual.is_nan(), "{function:?}({x}) = {actual}");
            } else if !expected.is_finite() || expected == 0.0 {
                assert_eq!(actual.to_bits(), expected.to_bits(), "{function:?}({x})");
            } else {
                assert!(
                    (actual / expected - 1.0).abs() < 0.00001,
                    "{function:?}({x}) = {actual}, expected {expected}"
                );
            }
        }
    }
}
