//! Fusion of a same-SSA sine/cosine pair by the PTX printer.

use crate::common::{lint::lint, recipes::nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::{
    KernelBuilder, ProgramBuilder,
    expr::{self, div, math1},
};
use radix_kir::ir::MathFn;
use radix_kir::printer::Printer;
use radix_kir::{Access, Determinism, KernelTier, Launch, ScalarType, Size};

fn text(ty: ScalarType, same: bool, tier: KernelTier, determinism: Determinism) -> String {
    let mut k = KernelBuilder::new("sincos_div");
    let input = k.buffer("x", ty, Access::Read);
    let output = k.buffer("out", ty, Access::Write);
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
    let target = nvptx();
    let mut p = ProgramBuilder::new("sincos", &target, tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap().to_owned();
    lint(&text).unwrap();
    text
}

#[test]
fn sincos_fusion_ptx_tiers() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let fused = text(ty, true, KernelTier::Default, determinism);
            let separate = text(ty, false, KernelTier::Default, determinism);
            let fmas = fused.matches("fma.rn.").count();
            assert!(fmas > 0 && separate.matches("fma.rn.").count() > fmas);
        }
    }
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        let fast = text(ScalarType::F32, true, tier, Determinism::Bounded);
        assert!(fast.contains("sin.approx.ftz.f32") && fast.contains("cos.approx.ftz.f32"));
    }
}

fn pair_text(
    ty: ScalarType,
    same: bool,
    reverse: bool,
    tier: KernelTier,
    determinism: Determinism,
) -> String {
    let mut k = KernelBuilder::new("adjacent_pair");
    let input = k.buffer("x", ty, Access::Read);
    let sin_out = k.buffer("s", ty, Access::Write);
    let cos_out = k.buffer("c", ty, Access::Write);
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
    let target = nvptx();
    let mut p = ProgramBuilder::new("pair", &target, tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap().to_owned();
    lint(&text).unwrap();
    text
}

#[test]
fn adjacent_sincos_fusion_ptx() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        for reverse in [false, true] {
            for det in [Determinism::Bounded, Determinism::Deterministic] {
                let fused = pair_text(ty, true, reverse, KernelTier::Default, det);
                let separate = pair_text(ty, false, reverse, KernelTier::Default, det);
                let count = fused.matches("fma.rn.").count();
                assert!(count > 0 && count < separate.matches("fma.rn.").count());
                assert_eq!(fused.matches("st.global").count(), 2);
            }
        }
    }
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        let fast = pair_text(ScalarType::F32, true, false, tier, Determinism::Bounded);
        assert!(fast.contains("sin.approx.ftz.f32") && fast.contains("cos.approx.ftz.f32"));
    }
}

/// Explicit `MathFn::SinCos` uses one shared polynomial expansion in every
/// tier and determinism mode across `f32`, `f64`, `f16`, and `bf16` (the half
/// formats widen to `f32` before `sincos` and narrow back at the stores).
#[test]
fn explicit_sincos_prints_one_shared_expansion_in_each_tier() {
    use radix_kir::ir::Expr;
    let modes = [
        (KernelTier::Default, Determinism::Bounded),
        (KernelTier::Default, Determinism::Deterministic),
        (KernelTier::Relaxed, Determinism::Bounded),
        (KernelTier::Unsafe, Determinism::Bounded),
    ];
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
            let target = nvptx();
            let mut p = ProgramBuilder::new("explicit_sincos", &target, tier);
            p.determinism(determinism);
            p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
            let printed = PtxPrinter::nvptx()
                .print(&p.build(), &target)
                .expect("PTX pair");
            let text = printed.artifact.text().unwrap();
            lint(text).unwrap();
            assert!(
                text.contains("fma.rn.")
                    && !text.contains("sin.approx")
                    && !text.contains("cos.approx"),
                "{ty:?} {tier:?} {determinism:?}: {text}"
            );
            assert!(
                text.matches("st.global.").count() >= 2,
                "both outputs must be stored for {ty:?}: {text}"
            );
        }
    }
}
