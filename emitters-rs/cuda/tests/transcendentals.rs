//! What the transcendentals print as: expansions by default, hardware
//! approximations under `relaxed` and `unsafe`, never libdevice.

use crate::common::lint::lint;
use crate::common::pointwise::pointwise;
use crate::common::recipes::{self, nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{math1, math2};
use radix_kir::ir::MathFn;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier};

const COVERED: [MathFn; 11] = [
    MathFn::Exp,
    MathFn::Exp2,
    MathFn::Log,
    MathFn::Log2,
    MathFn::Sin,
    MathFn::Cos,
    MathFn::Tanh,
    MathFn::Erf,
    MathFn::Pow,
    MathFn::Rsqrt,
    MathFn::Atan2,
];

fn text_of(func: MathFn, tier: KernelTier, determinism: Determinism) -> String {
    let program = pointwise(tier, determinism, |x, z| {
        if func.arity() == 2 {
            math2(func, x, z)
        } else {
            math1(func, x)
        }
    });
    let printed = PtxPrinter::nvptx()
        .print(&program, &nvptx())
        .unwrap_or_else(|e| panic!("{}: {e}", func.name()));
    let text = printed.artifact.text().expect("text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{}: {e}\n{text}", func.name()));
    text
}

#[test]
fn the_default_tier_prints_exact_instructions_only() {
    for func in COVERED {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let text = text_of(func, KernelTier::Default, determinism);
            assert!(
                !text.contains("approx") && !text.contains("ftz"),
                "{} printed an approximation:\n{text}",
                func.name()
            );
            assert!(
                !text.contains("libdevice") && !text.contains("call"),
                "{text}"
            );
            // The expansion is real code, not a stub: it fuses.
            if func != MathFn::Rsqrt {
                assert!(text.contains("fma.rn.f"), "{}\n{text}", func.name());
            }
        }
    }
}

#[test]
fn the_default_expansion_is_the_same_in_both_determinisms() {
    for func in COVERED {
        assert_eq!(
            text_of(func, KernelTier::Default, Determinism::Bounded),
            text_of(func, KernelTier::Default, Determinism::Deterministic),
            "{}",
            func.name()
        );
    }
}

#[test]
fn relaxed_and_unsafe_print_the_hardware_approximations() {
    let expect = [
        (MathFn::Exp, "ex2.approx.ftz.f32"),
        (MathFn::Exp2, "ex2.approx.ftz.f32"),
        (MathFn::Log, "lg2.approx.ftz.f32"),
        (MathFn::Log2, "lg2.approx.ftz.f32"),
        (MathFn::Sin, "sin.approx.ftz.f32"),
        (MathFn::Cos, "cos.approx.ftz.f32"),
        (MathFn::Tanh, "tanh.approx.f32"),
        (MathFn::Rsqrt, "rsqrt.approx.ftz.f32"),
        (MathFn::Pow, "ex2.approx.ftz.f32"),
    ];
    for (func, instruction) in expect {
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            let text = text_of(func, tier, Determinism::Bounded);
            assert!(
                text.contains(instruction),
                "{} at {tier:?}\n{text}",
                func.name()
            );
            assert!(
                !text.contains("fma.rn"),
                "{} at {tier:?}\n{text}",
                func.name()
            );
        }
    }
    // PTX has no approximate erf or atan2: each prints the same expansion at
    // every tier.
    for func in [MathFn::Erf, MathFn::Atan2] {
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            assert_eq!(
                text_of(func, tier, Determinism::Bounded),
                text_of(func, KernelTier::Default, Determinism::Bounded),
                "{} at {tier:?}",
                func.name()
            );
        }
    }
}

#[test]
fn relaxed_approximations_do_not_leave_a_contractible_multiply_in_a_deterministic_program() {
    // `exp`, `log` and `pow` scale or combine with a multiply around the
    // hardware instruction; under `Deterministic` it carries `.rn` so the
    // backend cannot fuse it, and a bounded program keeps the plain form.
    for func in [MathFn::Exp, MathFn::Log, MathFn::Pow] {
        let bounded = text_of(func, KernelTier::Relaxed, Determinism::Bounded);
        assert!(
            bounded.contains("mul.ftz.f32"),
            "{}\n{bounded}",
            func.name()
        );
        let det = text_of(func, KernelTier::Relaxed, Determinism::Deterministic);
        assert!(det.contains("mul.rn.ftz.f32"), "{}\n{det}", func.name());
        assert!(!det.contains("mul.ftz.f32"), "{}\n{det}", func.name());
    }
}

#[test]
fn every_softmax_recipe_prints_and_lints() {
    let cases = recipes::softmax_statistics();
    assert!(cases.len() > 20);
    for case in cases {
        let printed = PtxPrinter::nvptx()
            .print(&case.program, &nvptx())
            .unwrap_or_else(|e| panic!("{}: {e}", case.label));
        let text = printed.artifact.text().expect("text");
        lint(text).unwrap_or_else(|e| panic!("{}: {e}", case.label));
        assert!(text.contains("fma.rn.f32"), "{}", case.label);
    }
}

#[test]
fn the_expansion_bounds_are_the_target_tables() {
    use radix_kir::ScalarType;
    use radix_kir_math::{Function, Ty, bound};
    let target = nvptx();
    for function in Function::ALL {
        let func = match function {
            Function::Exp => MathFn::Exp,
            Function::Exp2 => MathFn::Exp2,
            Function::Log => MathFn::Log,
            Function::Log2 => MathFn::Log2,
            Function::Sin => MathFn::Sin,
            Function::Cos => MathFn::Cos,
            Function::Tanh => MathFn::Tanh,
            Function::Erf => MathFn::Erf,
            Function::Pow => MathFn::Pow,
            Function::Rsqrt => MathFn::Rsqrt,
            Function::Atan2 => MathFn::Atan2,
        };
        assert_eq!(
            target.math_ulp_bound(func, ScalarType::F32),
            Some(bound(function, Ty::F32).unwrap().ulps),
            "{}",
            func.name()
        );
    }
}

#[test]
fn the_covered_f64_functions_print_exact_instructions_only() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::{Access, Launch, ScalarType, Size, Target};
    let target = Target::nvptx_sm80();
    for func in [
        MathFn::Exp,
        MathFn::Exp2,
        MathFn::Log,
        MathFn::Log2,
        MathFn::Rsqrt,
        MathFn::Sin,
        MathFn::Cos,
    ] {
        for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
            let mut kernel = KernelBuilder::new("wide");
            let x = kernel.buffer("x", ScalarType::F64, Access::Read);
            let y = kernel.buffer("y", ScalarType::F64, Access::Write);
            let tid = expr::thread_x();
            kernel.store(y.at(tid.clone()), math1(func, x.load(tid)));
            let mut program = ProgramBuilder::new("wide", &target, tier);
            program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
            let printed = PtxPrinter::nvptx()
                .print(&program.build(), &target)
                .unwrap_or_else(|e| panic!("{}: {e}", func.name()));
            let text = printed.artifact.text().expect("text");
            lint(text).unwrap_or_else(|e| panic!("{}: {e}\n{text}", func.name()));
            assert!(!text.contains("approx") && !text.contains("ftz"), "{text}");
            assert!(text.contains(".f64"), "{text}");
        }
    }
}
