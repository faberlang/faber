//! Explicit `MathFn::SinCos` MSL printing assertions migrated from
//! `radix-mir-lower/src/lower/sincos_kir_print_test.rs`.
//!
//! Verifies that `MathFn::SinCos` prints a single shared `kir_math_sincos_pair`
//! helper + invocation across `f32`, `f16`, and `bf16` in every tier and
//! determinism mode, and refuses `f64` by name on Metal.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::build::expr::{self, math1};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{Expr, MathFn};
use radix_kir::printer::Printer;
use radix_kir::{Access, Determinism, KernelTier, Launch, ScalarType, Size, Target, validate};

#[test]
fn explicit_sincos_prints_one_shared_pair_helper_in_each_tier_and_refuses_f64() {
    let modes = [
        (KernelTier::Default, Determinism::Bounded),
        (KernelTier::Default, Determinism::Deterministic),
        (KernelTier::Relaxed, Determinism::Bounded),
        (KernelTier::Unsafe, Determinism::Bounded),
    ];
    let metal = Target::metal();
    for ty in [
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        for (tier, determinism) in modes {
            let mut k = KernelBuilder::new("explicit_sincos");
            let input = k.buffer("x", ty, Access::Read);
            let sin_out = k.buffer("s", ty, Access::Write);
            let cos_out = k.buffer("c", ty, Access::Write);
            let i = expr::thread_x();
            let raw = input.load(i.clone());
            let pair = k.bind(math1(MathFn::SinCos, raw));
            let s = Expr::Extract {
                vector: Box::new(pair.clone()),
                lane: 0,
            };
            let c = Expr::Extract {
                vector: Box::new(pair),
                lane: 1,
            };
            k.store(sin_out.at(i.clone()), s);
            k.store(cos_out.at(i), c);
            let mut p = ProgramBuilder::new("explicit_sincos", &metal, tier);
            p.determinism(determinism);
            p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
            let program = p.build();

            let printed = MetalPrinter.print(&program, &metal);
            if ty == ScalarType::F64 {
                let error = printed
                    .expect_err("Metal must not silently narrow a binary64 sincos pair")
                    .to_string();
                assert!(error.contains("float64"), "{error}");
            } else {
                validate(&program, &metal).expect("Metal sincos KIR validates");
                let printed = printed.expect("MSL pair");
                let text = printed.artifact.text().unwrap();
                assert_eq!(
                    text.matches("kir_math_sincos_pair(").count(),
                    2,
                    "one helper definition, one invocation ({ty:?} {tier:?} {determinism:?}):\n{text}"
                );
                let pair_var = text
                    .lines()
                    .find_map(|line| {
                        let (binding, _) = line.trim().split_once(" = kir_math_sincos_pair(")?;
                        binding.strip_prefix("const float2 ")
                    })
                    .expect("paired float2 binding");
                for member in ["x", "y"] {
                    assert!(
                        text.contains(&format!("{pair_var}.{member}")),
                        "expected {pair_var}.{member} in:\n{text}"
                    );
                }
            }
        }
    }
}

#[test]
fn sincos_in_single_lane_scalar_kernel_prints_shared_pair_helper() {
    let metal = Target::metal();
    let mut k = KernelBuilder::new("scalar_sincos");
    let input = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let zero = expr::lit_u32(0);
    let pair = k.bind(math1(MathFn::SinCos, input.load(zero.clone())));
    let s = Expr::Extract {
        vector: Box::new(pair.clone()),
        lane: 0,
    };
    let c = Expr::Extract {
        vector: Box::new(pair),
        lane: 1,
    };
    k.store(out.at(zero), expr::add(s, c));
    let mut p = ProgramBuilder::new("scalar_sincos", &metal, KernelTier::Default);
    p.determinism(Determinism::Bounded);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = p.build();
    validate(&program, &metal).expect("valid KIR");
    let printed = MetalPrinter
        .print(&program, &metal)
        .expect("scalar kernel MSL");
    let text = printed.artifact.text().unwrap();
    assert_eq!(
        text.matches("kir_math_sincos_pair(").count(),
        2,
        "one helper definition, one invocation:\n{text}"
    );
}
