//! `fmod` prints as a call of one exact `.func` per module, for `f32` and `f64`,
//! and the `f32` one matches Rust's `%` bit for bit in the simulator.

use crate::common::lint::lint;
use crate::common::ptx_sim::Module;
use crate::common::recipes::nvptx;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::MathFn;
use radix_kir::printer::Printer;
use radix_kir::{Access, KernelTier, Launch, ScalarType, Size};

fn remainder_program(ty: ScalarType, tier: KernelTier) -> radix_kir::Program {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("remainder");
    let x = kernel.buffer("x", ty, Access::Read);
    let z = kernel.buffer("z", ty, Access::Read);
    let y = kernel.buffer("y", ty, Access::Write);
    let tid = expr::thread_x();
    kernel.store(
        y.at(tid.clone()),
        expr::math2(MathFn::Fmod, x.load(tid.clone()), z.load(tid)),
    );
    let mut program = ProgramBuilder::new("remainder", &target, tier);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    program.build()
}

fn print(ty: ScalarType) -> String {
    print_at(ty, KernelTier::Default)
}

fn print_at(ty: ScalarType, tier: KernelTier) -> String {
    let printed = PtxPrinter::nvptx()
        .print(&remainder_program(ty, tier), &nvptx())
        .expect("fmod prints");
    let text = printed.artifact.text().expect("text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    text
}

#[test]
fn an_f64_remainder_calls_the_library_function_once() {
    let text = print(ScalarType::F64);
    assert_eq!(text.matches(") kir_fmod_f64(").count(), 1);
    assert_eq!(
        text.matches("call (kir_fr), kir_fmod_f64").count(),
        1,
        "{text}"
    );
    assert!(
        !text.contains("cvt.f64.f32"),
        "an f64 operand is not widened"
    );
    assert!(!text.contains("kir_fmod_f32"), "no f32 library: {text}");
}

#[test]
fn an_f32_remainder_calls_a_32_bit_library_without_widening() {
    let text = print(ScalarType::F32);
    assert_eq!(text.matches(") kir_fmod_f32(").count(), 1, "{text}");
    assert_eq!(
        text.matches("call (kir_fr), kir_fmod_f32").count(),
        1,
        "{text}"
    );
    assert!(!text.contains("kir_fmod_f64"), "no f64 library: {text}");
    assert!(!text.contains("cvt.f64.f32"), "no widening: {text}");
    assert!(!text.contains("cvt.rn.f32.f64"), "no narrowing: {text}");
    assert!(
        text.contains("clz.b32"),
        "the library is on b32 words: {text}"
    );
}

#[test]
fn the_f32_remainder_is_the_same_exact_library_at_every_tier() {
    let default = print_at(ScalarType::F32, KernelTier::Default);
    let f64_default = print_at(ScalarType::F64, KernelTier::Default);
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        assert_eq!(
            print_at(ScalarType::F32, tier),
            default,
            "the exact f32 remainder changes at {tier:?}"
        );
        assert_eq!(
            print_at(ScalarType::F64, tier),
            f64_default,
            "the exact f64 remainder changes at {tier:?}"
        );
    }
    assert!(!default.contains(".approx"), "{default}");
}

#[test]
fn a_program_without_a_remainder_carries_no_library() {
    let text = {
        let target = nvptx();
        let mut kernel = KernelBuilder::new("copy");
        let x = kernel.buffer("x", ScalarType::F32, Access::Read);
        let y = kernel.buffer("y", ScalarType::F32, Access::Write);
        let tid = expr::thread_x();
        kernel.store(y.at(tid.clone()), x.load(tid));
        let mut program = ProgramBuilder::new("copy", &target, KernelTier::Default);
        program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        let printed = PtxPrinter::nvptx()
            .print(&program.build(), &target)
            .expect("prints");
        printed.artifact.text().expect("text").to_owned()
    };
    assert!(!text.contains("kir_fmod_f64"), "{text}");
    assert!(!text.contains("kir_fmod_f32"), "{text}");
}

// ---- the f32 library against Rust's `%` ------------------------------------

fn simulate_f32(module: &Module, x: f32, y: f32) -> f32 {
    let out = module.call_returning(
        "kir_fmod_f32",
        &[
            ("kir_x", x.to_bits().to_le_bytes().to_vec()),
            ("kir_y", y.to_bits().to_le_bytes().to_vec()),
            ("kir_r", 0u32.to_le_bytes().to_vec()),
        ],
        "kir_r",
    );
    f32::from_bits(u32::from_le_bytes(out[..4].try_into().unwrap()))
}

/// Bit-exact agreement, except that any NaN matches any NaN.
fn agrees(got: f32, want: f32) -> bool {
    (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits()
}

#[test]
fn the_f32_library_matches_rust_on_special_cases() {
    let module = Module::parse(&print(ScalarType::F32));
    let subnormal_min = f32::from_bits(1);
    let subnormal_max = f32::from_bits(0x007F_FFFF);
    let nan = f32::from_bits(0x7FC0_0001);
    let values = [
        0.0,
        -0.0,
        subnormal_min,
        -subnormal_min,
        subnormal_max,
        -subnormal_max,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        nan,
        -nan,
        f32::MAX,
        -f32::MAX,
        1.0,
        -1.0,
        3.5,
        -3.5,
        1e-30,
        1e30,
    ];
    let mut failures = Vec::new();
    for x in values {
        for y in values {
            let got = simulate_f32(&module, x, y);
            let want = x % y;
            if !agrees(got, want) {
                failures.push(format!(
                    "{:08x} % {:08x}: library {:08x}, rust {:08x}",
                    x.to_bits(),
                    y.to_bits(),
                    got.to_bits(),
                    want.to_bits()
                ));
            }
        }
    }
    // The widest exponent gap: the largest finite dividend over the smallest
    // subnormal divisor, and its neighbour one step in.
    for x in [f32::MAX, -f32::MAX, f32::from_bits(0x7F7F_FFFF)] {
        for y in [subnormal_min, -subnormal_min, f32::from_bits(0x0080_0000)] {
            for (a, b) in [(x, y), (y, x)] {
                let got = simulate_f32(&module, a, b);
                let want = a % b;
                if !agrees(got, want) {
                    failures.push(format!(
                        "{:08x} % {:08x}: library {:08x}, rust {:08x}",
                        a.to_bits(),
                        b.to_bits(),
                        got.to_bits(),
                        want.to_bits()
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} results differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn the_f32_library_matches_rust_over_a_deterministic_sweep() {
    let module = Module::parse(&print(ScalarType::F32));
    // A 64-bit xorshift: deterministic, and no dependency outside the crate.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for _ in 0..4096 {
        let x = f32::from_bits(next() as u32);
        let y = f32::from_bits(next() as u32);
        let got = simulate_f32(&module, x, y);
        let want = x % y;
        checked += 1;
        if !agrees(got, want) {
            failures.push(format!(
                "{:08x} % {:08x}: library {:08x}, rust {:08x}",
                x.to_bits(),
                y.to_bits(),
                got.to_bits(),
                want.to_bits()
            ));
        }
    }
    assert_eq!(checked, 4096);
    assert!(
        failures.is_empty(),
        "{} of {checked} results differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
