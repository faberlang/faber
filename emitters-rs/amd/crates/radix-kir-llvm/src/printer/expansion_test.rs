//! The printed expansions and the `fmod` helper, run on the host against the reference evaluator.
//!
//! The helper text is plain LLVM IR (no target intrinsic), so a host `clang` compiles it with a C
//! driver and the results are compared bit for bit with `radix_kir_math::eval` (and, for `fmod`,
//! with the host's remainder). These are toolchain tests: they need `clang` on `PATH`.

use super::*;
use radix_kir_math::eval::Evaluator;
use std::io::Write;
use std::process::{Command, Stdio};

const DRIVER: &str = r#"
#include <stdio.h>
#include <stdint.h>
extern uint64_t probe(uint64_t, uint64_t);
int main(void) {
    unsigned long long a, b;
    while (scanf("%llu %llu", &a, &b) == 2) printf("%llu\n", (unsigned long long)probe(a, b));
    return 0;
}
"#;

/// Compile `module` (which defines `probe(i64, i64) -> i64`) with the host `clang` and run it on
/// `inputs`, returning each result's bits.
fn run_probe(name: &str, module: &str, inputs: &[(u64, u64)]) -> Vec<u64> {
    let dir = tempfile::tempdir().expect("temp dir");
    let ir = dir.path().join(format!("{name}.ll"));
    let driver = dir.path().join("driver.c");
    let exe = dir.path().join("probe");
    std::fs::write(&ir, module).expect("write ir");
    std::fs::write(&driver, DRIVER).expect("write driver");
    let status = Command::new("clang")
        .arg("-O1")
        .arg("-Wno-override-module")
        .arg(&ir)
        .arg(&driver)
        .arg("-o")
        .arg(&exe)
        .status()
        .expect("a host clang");
    assert!(status.success(), "clang failed on:\n{module}");
    let mut child = Command::new(&exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("run probe");
    let mut stdin = child.stdin.take().expect("stdin");
    let text = inputs
        .iter()
        .map(|(a, b)| format!("{a} {b}\n"))
        .collect::<Vec<_>>()
        .concat();
    let writer = std::thread::spawn(move || {
        stdin.write_all(text.as_bytes()).expect("write inputs");
    });
    let output = child.wait_with_output().expect("probe output");
    writer.join().expect("writer");
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .expect("text")
        .lines()
        .map(|line| line.parse().expect("a result"))
        .collect()
}

/// The `probe` wrapper around `callee` taking `params` and returning `ret`, over `i64` words.
fn wrapper(callee: &str, params: &[Ty], ret: Ty) -> String {
    let mut lines = Vec::new();
    lines.push("define i64 @probe(i64 %a, i64 %b) {\n".to_owned());
    let mut args = Vec::new();
    for (index, ty) in params.iter().enumerate() {
        let word = if index == 0 { "%a" } else { "%b" };
        let name = format!("%x{index}");
        match ty {
            Ty::F32 => {
                lines.push(format!("  {name}.i = trunc i64 {word} to i32\n"));
                lines.push(format!("  {name} = bitcast i32 {name}.i to float\n"));
            }
            Ty::F64 => lines.push(format!("  {name} = bitcast i64 {word} to double\n")),
            other => panic!("no probe wrapper for {other:?}"),
        }
        args.push(format!("{} {name}", ty.llvm()));
    }
    lines.push(format!(
        "  %r = call {} {callee}({})\n",
        ret.llvm(),
        args.join(", ")
    ));
    match ret {
        Ty::F32 => lines.push(
            "  %ri = bitcast float %r to i32\n  %rw = zext i32 %ri to i64\n  ret i64 %rw\n"
                .to_owned(),
        ),
        _ => lines.push("  %rw = bitcast double %r to i64\n  ret i64 %rw\n".to_owned()),
    }
    lines.push("}\n".to_owned());
    lines.concat()
}

/// A deterministic battery of bit patterns of `ty`: specials and a spread of magnitudes.
/// The `f32` row is the printer's own `f64`-to-`f32` step, so the cast is the behavior under test.
#[allow(clippy::cast_possible_truncation)]
fn battery(ty: Ty) -> Vec<u64> {
    let mut values: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        3.0,
        0.1,
        -0.1,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        std::f64::consts::TAU,
        10.0,
        88.0,
        -88.0,
        100.0,
        -100.0,
        700.0,
        -700.0,
        1e-5,
        -1e-5,
        1e-30,
        1e-40,
        1e-310,
        1e5,
        1e6,
        1e10,
        -1e10,
        1e30,
        1e300,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        123_456.789,
        0.99,
        1.000_000_1,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for _ in 0..1500 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let magnitude = f64::from(i32::try_from(state % 41).expect("small")) - 20.0;
        let unit =
            f64::from(u32::try_from((state >> 20) & 0xFF_FFFF).expect("24 bits")) / 16_777_216.0;
        let value = (unit * 2.0 - 1.0) * 2f64.powf(magnitude);
        values.push(value);
    }
    values
        .into_iter()
        .map(|value| match ty {
            Ty::F32 => u64::from((value as f32).to_bits()),
            _ => value.to_bits(),
        })
        .collect()
}

/// Whether two results are the same bits, or both NaN (the expansion's NaN payload is its own).
fn same(ty: Ty, a: u64, b: u64) -> bool {
    if a == b {
        return true;
    }
    match ty {
        Ty::F32 => {
            f32::from_bits(u32::try_from(a).expect("f32 bits")).is_nan()
                && f32::from_bits(u32::try_from(b).expect("f32 bits")).is_nan()
        }
        _ => f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan(),
    }
}

fn check_expansion(function: radix_kir_math::Function, ty: Ty) {
    let prog = expansion::program(function, ty).expect("an expansion");
    let name = expansion::symbol(function, ty);
    let params = vec![ty; prog.inputs.len()];
    let mut module = String::new();
    for declaration in expansion::declarations(&prog) {
        module.push_str(&declaration);
        module.push('\n');
    }
    module.push_str(&expansion::function_text(&prog, &name, "").expect("the helper prints"));
    module.push_str(&wrapper(&name, &params, ty));
    let words = battery(ty);
    let inputs: Vec<(u64, u64)> = words
        .iter()
        .enumerate()
        .map(|(index, word)| (*word, words[(index * 7 + 3) % words.len()]))
        .collect();
    let got = run_probe(function.name(), &module, &inputs);
    let mut evaluator = Evaluator::new();
    for ((a, b), got) in inputs.iter().zip(got) {
        let wanted = evaluator.run(&prog, &[*a, *b][..prog.inputs.len()])[0];
        assert!(
            same(ty, got, wanted),
            "{} {}({a:#x}, {b:#x}): device {got:#x}, reference {wanted:#x}\n{module}",
            ty.name(),
            function.name()
        );
    }
}

#[test]
#[ignore = "toolchain test: compiles and runs the helpers with a host clang"]
fn every_f32_expansion_matches_the_reference_evaluator_bit_for_bit() {
    for function in radix_kir_math::Function::ALL {
        check_expansion(function, Ty::F32);
    }
}

#[test]
#[ignore = "toolchain test: compiles and runs the helpers with a host clang"]
fn every_f64_expansion_matches_the_reference_evaluator_bit_for_bit() {
    for function in radix_kir_math::Function::ALL {
        if function.expand_f64().is_some() {
            check_expansion(function, Ty::F64);
        }
    }
}

/// The helper's `ret` carries the return type, not just the register: `ret %v3` alone is not
/// valid LLVM IR.
#[test]
fn the_helper_ret_carries_its_return_type() {
    for (function, ty) in [
        (radix_kir_math::Function::Rsqrt, Ty::F32),
        (radix_kir_math::Function::Exp, Ty::F64),
    ] {
        let prog = expansion::program(function, ty).expect("an expansion");
        let text = expansion::function_text(&prog, &expansion::symbol(function, ty), "")
            .expect("the helper prints");
        let ret_ty = if ty == Ty::F32 { "float" } else { "double" };
        let ret = format!("  ret {ret_ty} %");
        assert!(text.contains(&ret), "missing `{ret}` in:\n{text}");
        assert!(!text.contains("\n  ret %"), "bare register ret in:\n{text}");
    }
}

#[test]
#[ignore = "toolchain test: compiles and runs the helpers with a host clang"]
fn the_fmod_helper_is_the_host_remainder_bit_for_bit() {
    let mut module = String::new();
    module.push_str(fmod::DECLARATION);
    module.push('\n');
    module.push_str(&fmod::text(""));
    module.push_str(&wrapper(fmod::SYMBOL, &[Ty::F64, Ty::F64], Ty::F64));
    let mut words = battery(Ty::F64);
    // Denormal and exact-multiple cases the random spread rarely meets.
    words.extend([5e-324, 1e-320, 2.5e-308, 7.0, 3.5, -3.5, 1e22, 1.0 / 3.0].map(f64::to_bits));
    let mut inputs = Vec::new();
    for (index, a) in words.iter().enumerate() {
        for step in [1, 5, 11] {
            inputs.push((*a, words[(index * step + 2) % words.len()]));
        }
    }
    let got = run_probe("fmod", &module, &inputs);
    for ((a, b), got) in inputs.iter().zip(got) {
        let wanted = (f64::from_bits(*a) % f64::from_bits(*b)).to_bits();
        assert!(
            same(Ty::F64, got, wanted),
            "fmod({}, {}): {:#x}, host {wanted:#x}",
            f64::from_bits(*a),
            f64::from_bits(*b),
            got
        );
    }
}

#[test]
fn a_program_with_math_links_no_device_library_and_defines_its_helpers_once() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::ir::MathFn;
    use radix_kir::{Access, KernelTier, Launch, Printer as _, ScalarType, Size};
    let target = radix_kir::Target::amdgcn_gfx942();
    let mut kernel = KernelBuilder::new("transcend");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let y = kernel.buffer("y", ScalarType::F32, Access::Write);
    let tid = expr::thread_x();
    let load = || x.load(tid.clone());
    kernel.store(
        y.at(tid.clone()),
        expr::math2(
            MathFn::Fmod,
            expr::add(
                expr::math1(MathFn::Exp, load()),
                expr::math1(MathFn::Exp, load()),
            ),
            expr::add(
                expr::math1(MathFn::Cos, load()),
                expr::math1(MathFn::Log, load()),
            ),
        ),
    );
    let mut program = ProgramBuilder::new("transcend", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = LlvmPrinter::amdgcn_gfx942()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    assert!(
        !text.contains("@__ocml_") && !text.contains("@__ockl_"),
        "{text}"
    );
    assert_eq!(
        text.matches("define internal float @kir.math.exp.f32")
            .count(),
        1
    );
    assert_eq!(
        text.matches("define internal double @kir.fmod.f64").count(),
        1
    );
    assert!(text.contains("call float @kir.math.exp.f32"), "{text}");
}
