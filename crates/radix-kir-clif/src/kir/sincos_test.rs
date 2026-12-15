//! Same-input sine/cosine fusion in the CPU printer.

use super::ClifPrinter;
use super::lane_tests::{grid, native};
use radix_kir::build::{
    KernelBuilder, ProgramBuilder,
    expr::{self, div, math1},
};
use radix_kir::ir::MathFn;
use radix_kir::param::Access;
use radix_kir::printer::{Artifact, Printer};
use radix_kir::{KernelTier, Program, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory};

fn program(ty: ScalarType, same: bool, tier: KernelTier) -> Program {
    let mut k = KernelBuilder::new("sincos_div");
    k.lane_domain();
    let input = k.buffer("input", ty, Access::Read);
    let output = k.buffer("output", ty, Access::Write);
    let i = k.bind(expr::thread_x());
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
    let mut p = ProgramBuilder::new("sincos", &Target::cranelift(), tier);
    p.stage(k.finish(), grid(4));
    p.build()
}

fn text(program: &Program) -> String {
    let printed = ClifPrinter.print(program, &Target::cranelift()).unwrap();
    let Artifact::Text(text) = printed.artifact else {
        panic!("expected text")
    };
    text
}

#[test]
fn sincos_fusion_shares_reduction_and_preserves_values() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        let fused = program(ty, true, KernelTier::Default);
        let separate = program(ty, false, KernelTier::Default);
        // The Payne-Hanek reduction contains many fused operations. Two distinct
        // SSA values must retain both copies; one SSA value emits only one.
        let fused_fmas = text(&fused).matches(" fma ").count();
        let separate_fmas = text(&separate).matches(" fma ").count();
        assert!(
            fused_fmas > 0 && separate_fmas > fused_fmas,
            "{fused_fmas} {separate_fmas}"
        );
        let input = if ty == ScalarType::F32 {
            Buffer::from_f32(&[-0.0, 1.0, 1e30, f32::INFINITY])
        } else {
            let bytes: Vec<u8> = [-0.0f64, 1.0, 1e300, f64::INFINITY]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
            Buffer::from_bytes(ScalarType::F64, bytes)
        };
        let memory = Memory::new()
            .with_buffer("input", input)
            .with_buffer("output", Buffer::zeroed(ty, 4));
        let got = native(&fused, &memory, &[(0, 4)]);
        let expected = native(&separate, &memory, &[(0, 4)]);
        assert_eq!(got.buffers["output"], expected.buffers["output"]);
    }
}

#[test]
fn sincos_fusion_cpu_tiers() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        let mut deterministic = program(ty, true, KernelTier::Default);
        deterministic.determinism = radix_kir::Determinism::Deterministic;
        let mut distinct = program(ty, false, KernelTier::Default);
        distinct.determinism = radix_kir::Determinism::Deterministic;
        assert!(
            text(&deterministic).matches(" fma ").count()
                < text(&distinct).matches(" fma ").count()
        );
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            let printed = text(&program(ty, true, tier));
            assert!(printed.contains("call fn"));
            assert_eq!(printed.matches(" fma ").count(), 0);
        }
    }
}

fn pair_program(ty: ScalarType, same: bool, reverse: bool, tier: KernelTier) -> Program {
    let mut k = KernelBuilder::new("adjacent_sincos");
    k.lane_domain();
    let input = k.buffer("input", ty, Access::Read);
    let sin_out = k.buffer("sin", ty, Access::Write);
    let cos_out = k.buffer("cos", ty, Access::Write);
    let i = k.bind(expr::add(
        expr::mul(expr::group_x(), expr::group_size_x()),
        expr::thread_x(),
    ));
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
    let mut p = ProgramBuilder::new("pair", &Target::cranelift(), tier);
    p.stage(k.finish(), grid(8));
    p.build()
}

#[test]
fn adjacent_sincos_fusion_cpu() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        for reverse in [false, true] {
            let fused = pair_program(ty, true, reverse, KernelTier::Default);
            let separate = pair_program(ty, false, reverse, KernelTier::Default);
            let fused_fmas = text(&fused).matches(" fma ").count();
            let separate_fmas = text(&separate).matches(" fma ").count();
            assert!(fused_fmas > 0 && fused_fmas < separate_fmas);
            let input = if ty == ScalarType::F32 {
                Buffer::from_f32(&[
                    -0.0,
                    0.0,
                    1.0,
                    std::f32::consts::FRAC_PI_2,
                    1e30,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                ])
            } else {
                let bytes = [
                    -0.0f64,
                    0.0,
                    1.0,
                    std::f64::consts::FRAC_PI_2,
                    1e300,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NAN,
                ]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
                Buffer::from_bytes(ty, bytes)
            };
            let memory = Memory::new()
                .with_buffer("input", input)
                .with_buffer("sin", Buffer::zeroed(ty, 8))
                .with_buffer("cos", Buffer::zeroed(ty, 8));
            let got = native(&fused, &memory, &[(0, 8)]);
            let expected = native(&separate, &memory, &[(0, 8)]);
            assert_eq!(got.buffers["sin"], expected.buffers["sin"]);
            assert_eq!(got.buffers["cos"], expected.buffers["cos"]);
        }
    }
}

#[test]
fn adjacent_sincos_fusion_cpu_tiers() {
    for ty in [ScalarType::F32, ScalarType::F64] {
        let mut pair = pair_program(ty, true, false, KernelTier::Default);
        let mut separate = pair_program(ty, false, false, KernelTier::Default);
        pair.determinism = radix_kir::Determinism::Deterministic;
        separate.determinism = radix_kir::Determinism::Deterministic;
        assert!(text(&pair).matches(" fma ").count() < text(&separate).matches(" fma ").count());
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            let printed = text(&pair_program(ty, true, false, tier));
            assert_eq!(printed.matches(" fma ").count(), 0);
            assert!(printed.contains("call fn"));
        }
    }
}
