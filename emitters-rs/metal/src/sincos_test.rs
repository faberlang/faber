//! Same-SSA sine/cosine fusion in the Metal text printer.

use crate::kir::MetalPrinter;
use radix_kir::build::{
    KernelBuilder, ProgramBuilder,
    expr::{self, div, math1},
};
use radix_kir::ir::MathFn;
use radix_kir::printer::Printer;
use radix_kir::{Access, Determinism, KernelTier, Launch, ScalarType, Size, Target};

fn text(same: bool, tier: KernelTier, determinism: Determinism) -> String {
    let mut k = KernelBuilder::new("sincos_div");
    let input = k.buffer("x", ScalarType::F32, Access::Read);
    let output = k.buffer("out", ScalarType::F32, Access::Write);
    let i = expr::thread_x();
    let x = k.bind(input.load(i.clone()));
    let y = if same {
        x.clone()
    } else {
        k.bind(input.load(i.clone()))
    };
    k.store(
        output.at(i),
        div(math1(MathFn::Sin, x), math1(MathFn::Cos, y)),
    );
    let target = Target::metal();
    let mut p = ProgramBuilder::new("sincos", &target, tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    MetalPrinter
        .print(&p.build(), &target)
        .unwrap()
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

#[test]
fn sincos_fusion_metal_tiers() {
    for determinism in [Determinism::Bounded, Determinism::Deterministic] {
        let fused = text(true, KernelTier::Default, determinism);
        assert!(fused.contains("static inline float kir_math_sincos_div(float a0)"));
        assert!(fused.contains("#pragma clang fp contract(off)"));
        assert!(!fused.contains("unsupported conversion") && !fused.contains("double"));
        let separate = text(false, KernelTier::Default, determinism);
        assert!(!separate.contains("kir_math_sincos_div"));
        assert!(separate.contains("precise::sin") && separate.contains("precise::cos"));
    }
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        let fast = text(true, tier, Determinism::Bounded);
        assert!(!fast.contains("kir_math_sincos_div"));
        assert!(fast.contains("fast::sin") && fast.contains("fast::cos"));
    }
}

fn pair_text(same: bool, reverse: bool, tier: KernelTier, determinism: Determinism) -> String {
    let mut k = KernelBuilder::new("adjacent_pair");
    let input = k.buffer("x", ScalarType::F32, Access::Read);
    let sin_out = k.buffer("s", ScalarType::F32, Access::Write);
    let cos_out = k.buffer("c", ScalarType::F32, Access::Write);
    let i = expr::thread_x();
    let x = k.bind(input.load(i.clone()));
    let y = if same {
        x.clone()
    } else {
        k.bind(input.load(i.clone()))
    };
    let (s, c) = if reverse {
        let c = k.bind(math1(MathFn::Cos, y));
        let s = k.bind(math1(MathFn::Sin, x));
        (s, c)
    } else {
        let s = k.bind(math1(MathFn::Sin, x));
        let c = k.bind(math1(MathFn::Cos, y));
        (s, c)
    };
    k.store(sin_out.at(i.clone()), s);
    k.store(cos_out.at(i), c);
    let target = Target::metal();
    let mut p = ProgramBuilder::new("pair", &target, tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    MetalPrinter
        .print(&p.build(), &target)
        .unwrap()
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

#[test]
fn adjacent_sincos_fusion_metal() {
    for reverse in [false, true] {
        for det in [Determinism::Bounded, Determinism::Deterministic] {
            let fused = pair_text(true, reverse, KernelTier::Default, det);
            assert!(fused.contains("static inline float2 kir_math_sincos_pair(float a0)"));
            assert!(fused.contains("return float2("));
            assert!(fused.contains("kir_sc_v") && fused.contains(".x;") && fused.contains(".y;"));
            assert!(!fused.contains("double"));
            let (first, second) = if reverse { ("y", "x") } else { ("x", "y") };
            assert!(
                fused.contains(&format!("const float v1 = kir_sc_v1.{first};")),
                "{fused}"
            );
            assert!(
                fused.contains(&format!("const float v2 = kir_sc_v1.{second};")),
                "{fused}"
            );
            let separate = pair_text(false, reverse, KernelTier::Default, det);
            assert!(!separate.contains("kir_math_sincos_pair"));
        }
    }
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        let fast = pair_text(true, false, tier, Determinism::Bounded);
        assert!(!fast.contains("kir_math_sincos_pair"));
        assert!(fast.contains("fast::sin") && fast.contains("fast::cos"));
    }
}
