//! The LLVM KIR printer on AMDGCN `gfx942`: the forms the CUDA cut's PTX printer gained, each
//! printed for AMD with no `ROCm` device library and (as a toolchain test) compiled by `llc` for the
//! target. The semantics of the shared forms are held by the printer's own tests (`kir_test`)
//! and, for the transcendentals and `fmod`, by the host runs in `kir::expansion_test`.

use crate::printer::LlvmPrinter;
use radix_kir::build::expr::{self, convert, lit_f32, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{MathFn, StorePolicy};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::types::AccessWidth;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use std::process::{Command, Stdio};

fn target() -> Target {
    Target::amdgcn_gfx942()
}

fn finish(kernel: KernelBuilder, launch: Launch) -> Program {
    let target = target();
    let mut program = ProgramBuilder::new("t", &target, KernelTier::Default);
    program.stage(kernel.finish(), launch);
    program.build()
}

fn print(program: &Program) -> String {
    let printed = LlvmPrinter::amdgcn_gfx942()
        .print(program, &target())
        .unwrap_or_else(|error| panic!("{error}"));
    printed.artifact.text().expect("text").to_owned()
}

/// `y[tid] = op(x[tid], z[tid])` over `ty` cells.
fn binary(
    ty: ScalarType,
    op: impl FnOnce(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr,
) -> Program {
    binary_with(ty, StorePolicy::Plain, op)
}

/// As [`binary`], storing under `policy` (an exact integer result may leave the cell).
fn binary_with(
    ty: ScalarType,
    policy: StorePolicy,
    op: impl FnOnce(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr,
) -> Program {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ty, Access::Read);
    let z = kernel.buffer("z", ty, Access::Read);
    let y = kernel.buffer("y", ty, Access::Write);
    kernel.store_with(
        y.at(thread_x()),
        op(x.load(thread_x()), z.load(thread_x())),
        AccessWidth::W1,
        policy,
    );
    finish(kernel, Launch::linear(Size::lit(64), Size::lit(1)))
}

fn unary(ty: ScalarType, func: MathFn) -> Program {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ty, Access::Read);
    let y = kernel.buffer("y", ty, Access::Write);
    kernel.store(y.at(thread_x()), expr::math1(func, x.load(thread_x())));
    finish(kernel, Launch::linear(Size::lit(64), Size::lit(1)))
}

/// A store of `x[tid]` (an `from` cell) into a `to` cell under `policy`.
fn cell_store(from: ScalarType, to: ScalarType, policy: StorePolicy) -> Program {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", from, Access::Read);
    let y = kernel.buffer("y", to, Access::Write);
    kernel.store_with(
        y.at(thread_x()),
        x.load(thread_x()),
        AccessWidth::W1,
        policy,
    );
    finish(kernel, Launch::linear(Size::lit(64), Size::lit(1)))
}

fn arg_fold(op: FoldOp, scope: FoldScope, lanes: u32) -> Program {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    let found = kernel.fold(
        op,
        ScalarType::U32,
        scope,
        FoldOrder::defined(lanes),
        Size::lit(1000),
        |at| x.load(at),
    );
    kernel.store(y.at(lit_u32(0)), found);
    finish(
        kernel,
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(1)),
    )
}

/// A bool shared array and a bool program scratch array, written and read back as bytes.
fn bool_arrays() -> Program {
    let target = target();
    let mut program = ProgramBuilder::new("t", &target, KernelTier::Default);
    let scratch = program.scratch(
        "marks",
        ScalarType::Bool,
        Size::lit(8),
        radix_kir::ScratchInit::Zero,
    );
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let marks = scratch;
    let flags = kernel.shared("flags", ScalarType::Bool, Size::lit(8));
    kernel.store(flags.at(lit_u32(1)), expr::lit_bool(true));
    kernel.store(marks.at(lit_u32(2)), expr::not(flags.load(lit_u32(1))));
    kernel.store(
        out.at(lit_u32(0)),
        expr::select(
            expr::and(flags.load(lit_u32(1)), expr::not(marks.load(lit_u32(2)))),
            lit_u32(1),
            lit_u32(0),
        ),
    );
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

/// Every program here, by name.
fn programs() -> Vec<(String, Program)> {
    let mut out: Vec<(String, Program)> = Vec::new();
    out.push((
        "fmod_f32".into(),
        binary(ScalarType::F32, |a, b| expr::math2(MathFn::Fmod, a, b)),
    ));
    for func in [
        MathFn::Exp,
        MathFn::Exp2,
        MathFn::Log,
        MathFn::Log2,
        MathFn::Sin,
        MathFn::Cos,
        MathFn::Tanh,
        MathFn::Erf,
        MathFn::Rsqrt,
    ] {
        out.push((format!("{}_f32", func.name()), unary(ScalarType::F32, func)));
    }
    out.push((
        "pow_f32".into(),
        binary(ScalarType::F32, |a, b| expr::math2(MathFn::Pow, a, b)),
    ));
    out.push((
        "atan2_f32".into(),
        binary(ScalarType::F32, |a, b| expr::math2(MathFn::Atan2, a, b)),
    ));
    for (from, to) in [
        (ScalarType::I32, ScalarType::U8),
        (ScalarType::I32, ScalarType::I8),
        (ScalarType::I32, ScalarType::U16),
        (ScalarType::I64, ScalarType::I16),
        (ScalarType::U8, ScalarType::I32),
        (ScalarType::I16, ScalarType::I64),
    ] {
        for policy in [
            StorePolicy::Wrapping,
            StorePolicy::Saturating,
            StorePolicy::Trapping,
        ] {
            // A widening store fits whatever the policy.
            out.push((
                format!("cell_{from}_{to}_{policy:?}"),
                cell_store(from, to, policy),
            ));
        }
    }
    for (name, op) in [("argmax", FoldOp::ArgMax), ("argmin", FoldOp::ArgMin)] {
        out.push((
            format!("{name}_subgroup"),
            arg_fold(op, FoldScope::Subgroup, 64),
        ));
        out.push((
            format!("{name}_workgroup"),
            arg_fold(op, FoldScope::Workgroup, 256),
        ));
    }
    // A divisor proven nonzero (a literal): integer division floors.
    for ty in [
        ScalarType::I32,
        ScalarType::I64,
        ScalarType::U32,
        ScalarType::U64,
    ] {
        for divisor in [3, -3] {
            if divisor < 0 && matches!(ty, ScalarType::U32 | ScalarType::U64) {
                continue;
            }
            let at = |op: fn(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr| {
                binary_with(ty, StorePolicy::Wrapping, move |a, _| {
                    op(a, expr::lit_int(ty, divisor))
                })
            };
            out.push((format!("div_{ty}_{divisor}"), at(expr::div)));
            out.push((format!("rem_{ty}_{divisor}"), at(expr::rem)));
        }
    }
    out.push((
        "exact_32".into(),
        binary(ScalarType::I32, |a, b| {
            convert(expr::add(a, b), ScalarType::I32)
        }),
    ));
    out.push(("bool_arrays".into(), bool_arrays()));
    let _ = lit_f32;
    out
}

#[test]
fn every_form_prints_for_amd_with_no_device_library() {
    for (name, program) in programs() {
        let text = print(&program);
        assert!(
            !text.contains("@__ocml_") && !text.contains("@__ockl_"),
            "{name} links a device library:\n{text}"
        );
    }
}

#[test]
fn amdgcn_gfx942_refuses_f64_by_capability() {
    use radix_kir::capability::Feature;
    use radix_kir::printer::PrintError;

    let amd = target();
    assert!(!amd.supports(Feature::Float64));
    let mut f64_programs = vec![(
        "fmod_f64".to_owned(),
        binary(ScalarType::F64, |a, b| expr::math2(MathFn::Fmod, a, b)),
    )];
    for func in [
        MathFn::Exp,
        MathFn::Exp2,
        MathFn::Log,
        MathFn::Log2,
        MathFn::Sin,
        MathFn::Cos,
        MathFn::Tanh,
        MathFn::Erf,
        MathFn::Rsqrt,
    ] {
        f64_programs.push((format!("{}_f64", func.name()), unary(ScalarType::F64, func)));
    }
    for (name, program) in f64_programs {
        match LlvmPrinter::amdgcn_gfx942().print(&program, &amd) {
            Err(PrintError::Refused { missing }) => {
                assert!(
                    missing
                        .missing
                        .iter()
                        .any(|req| req.feature == Feature::Float64),
                    "{name}: expected float64 refusal, got {}",
                    missing.render()
                );
            }
            other => panic!("{name}: expected capability refusal, got {other:?}"),
        }
    }
}

#[test]
fn bool_scratch_and_shared_arrays_are_laid_out_as_bytes() {
    let text = print(&bool_arrays());
    assert!(text.contains("[8 x i8] poison"), "{text}");
    assert!(
        text.contains("getelementptr inbounds i8, ptr addrspace(1)"),
        "{text}"
    );
    assert!(
        !text.contains("x i1]")
            && !text.contains("i1, ptr addrspace(1)")
            && !text.contains("i1, ptr addrspace(3)"),
        "{text}"
    );
}

#[test]
fn an_arg_fold_returns_the_winning_index_not_the_value() {
    let subgroup = print(&arg_fold(FoldOp::ArgMax, FoldScope::Subgroup, 64));
    assert!(subgroup.contains("kir.outranks.max.f32"), "{subgroup}");
    assert!(subgroup.contains("readfirstlane"), "{subgroup}");
    let workgroup = print(&arg_fold(FoldOp::ArgMin, FoldScope::Workgroup, 256));
    assert!(workgroup.contains("kir.outranks.min.f32"), "{workgroup}");
    assert!(
        workgroup.contains("load i32, ptr addrspace(3)"),
        "the index array is read: {workgroup}"
    );
}

/// Each printed program compiles with `llc` for `gfx942`.
#[test]
#[ignore = "toolchain test: compiles every printed program with llc -march=amdgcn -mcpu=gfx942"]
fn every_form_compiles_for_gfx942() {
    let dir = tempfile::tempdir().expect("temp dir");
    for (name, program) in programs() {
        let text = print(&program);
        let source = dir.path().join(format!("{name}.ll"));
        std::fs::write(&source, &text).expect("write ir");
        let output = Command::new("llc")
            .args(["-march=amdgcn", "-mcpu=gfx942", "-O2", "-filetype=null"])
            .arg(&source)
            .stderr(Stdio::piped())
            .output()
            .expect("llc on PATH");
        assert!(
            output.status.success(),
            "{name} does not compile:\n{}\n{text}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The printed AMDGCN text of a one-workgroup kernel as host IR: the address spaces collapse,
/// and each work-item register reads a global the driver sets per lane. Only a kernel with no
/// cooperative operation (a barrier, a lane shuffle, a fold) runs this way.
fn as_host_ir(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with("target ")
            || line.starts_with("attributes #0")
            || line.starts_with("declare ") && line.contains("@llvm.amdgcn.")
        {
            continue;
        }
        let line = line
            .replace("define amdgpu_kernel void", "define void")
            .replace(" #0", "")
            .replace(" \"amdgpu-flat-work-group-size\"=\"1,64\"", "")
            .replace("ptr addrspace(1)", "ptr")
            .replace("@llvm.amdgcn.workitem.id.x", "@shim.tid.x")
            .replace("@llvm.amdgcn.workgroup.id.x", "@shim.zero")
            .replace("@llvm.amdgcn.workitem.id.y", "@shim.zero")
            .replace("@llvm.amdgcn.workitem.id.z", "@shim.zero")
            .replace("@llvm.amdgcn.workgroup.id.y", "@shim.zero")
            .replace("@llvm.amdgcn.workgroup.id.z", "@shim.zero");
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str(
        "@g_tid = global i32 0\n\
         define i32 @shim.tid.x() {\n  %v = load i32, ptr @g_tid\n  ret i32 %v\n}\n\
         define i32 @shim.zero() {\n  ret i32 0\n}\n",
    );
    out
}

/// Run the kernel `kir_k` of `program` over `lanes` lanes on the host with the inputs `x` and
/// `z` (raw cells), returning the cells of `y`.
fn run_on_host(
    program: &Program,
    lanes: usize,
    cell_bytes: [usize; 3],
    x: &[u8],
    z: &[u8],
) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("k.ll"), as_host_ir(&print(program))).expect("write ir");
    let driver = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
extern int g_tid;
extern void kir_k(void*, void*, void*);
int main(int argc, char **argv) {{
    int lanes = {lanes};
    char *x = calloc(lanes, {x}), *z = calloc(lanes, {z}), *y = calloc(lanes, {y});
    FILE *f = fopen(argv[1], "rb"); fread(x, {x}, lanes, f); fclose(f);
    f = fopen(argv[2], "rb"); fread(z, {z}, lanes, f); fclose(f);
    for (g_tid = 0; g_tid < lanes; g_tid++) kir_k(x, z, y);
    fwrite(y, {y}, lanes, stdout);
    return 0;
}}
"#,
        x = cell_bytes[0],
        z = cell_bytes[1],
        y = cell_bytes[2]
    );
    std::fs::write(dir.path().join("driver.c"), driver).expect("write driver");
    let exe = dir.path().join("run");
    let status = Command::new("clang")
        .args(["-O1", "-Wno-override-module"])
        .arg(dir.path().join("k.ll"))
        .arg(dir.path().join("driver.c"))
        .arg("-o")
        .arg(&exe)
        .status()
        .expect("a host clang");
    assert!(status.success(), "{}", as_host_ir(&print(program)));
    std::fs::write(dir.path().join("x.bin"), x).expect("write x");
    std::fs::write(dir.path().join("z.bin"), z).expect("write z");
    let output = Command::new(&exe)
        .arg(dir.path().join("x.bin"))
        .arg(dir.path().join("z.bin"))
        .output()
        .expect("run");
    assert!(output.status.success());
    output.stdout
}

/// Floor division and remainder of `a` by `b` in exact integers, `0` for a zero divisor and for
/// the quotient that is no `i64`.
fn floor_div_rem(a: i128, b: i128) -> (i128, i128) {
    if b == 0 {
        return (0, 0);
    }
    let q = a.div_euclid(b) - i128::from(b < 0 && a.rem_euclid(b) != 0);
    (q, a - q * b)
}

fn signed_values() -> Vec<i64> {
    let mut values = vec![
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        7,
        -7,
        100,
        -100,
        i64::from(i32::MAX),
        i64::from(i32::MIN),
        1 << 40,
        -(1 << 40),
        i64::MAX,
        i64::MIN,
    ];
    values.sort_unstable();
    values
}

/// Integer division and remainder on the host: floor semantics, a zero divisor and the quotient
/// of the lowest word by `-1` kept defined as zero, for 32- and 64-bit signed and unsigned cells.
#[test]
#[ignore = "toolchain test: compiles and runs the printed kernel with a host clang"]
fn integer_division_floors_and_stays_defined_on_the_host() {
    for (ty, bytes) in [
        (ScalarType::I32, 4),
        (ScalarType::I64, 8),
        (ScalarType::U32, 4),
        (ScalarType::U64, 8),
    ] {
        let (low, high): (i128, i128) = match ty {
            ScalarType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
            ScalarType::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
            ScalarType::U32 => (0, i128::from(u32::MAX)),
            _ => (0, i128::from(u64::MAX)),
        };
        let values: Vec<i128> = signed_values()
            .into_iter()
            .map(i128::from)
            .chain([i128::from(u32::MAX), i128::from(u64::MAX), 4_000_000_000])
            .filter(|v| (low..=high).contains(v))
            .collect();
        let pairs: Vec<(i128, i128)> = values
            .iter()
            .flat_map(|a| values.iter().map(move |b| (*a, *b)))
            .collect();
        let cell = |v: i128| -> Vec<u8> { v.to_le_bytes()[..bytes].to_vec() };
        let x: Vec<u8> = pairs.iter().flat_map(|(a, _)| cell(*a)).collect();
        let z: Vec<u8> = pairs.iter().flat_map(|(_, b)| cell(*b)).collect();
        for (name, quotient) in [("div", true), ("rem", false)] {
            let program = binary_with(ty, StorePolicy::Wrapping, |a, b| {
                if quotient {
                    expr::div(a, b)
                } else {
                    expr::rem(a, b)
                }
            });
            let got = run_on_host(&program, pairs.len(), [bytes; 3], &x, &z);
            for (index, (a, b)) in pairs.iter().enumerate() {
                let (q, r) = floor_div_rem(*a, *b);
                // The quotient of the lowest 64-bit word by -1 is no 64-bit value: it prints as 0.
                let q = if ty == ScalarType::I64 && q > i128::from(i64::MAX) {
                    0
                } else {
                    q
                };
                let wanted = if quotient { q } else { r };
                // The cell holds the exact result reduced to its width (a wrapping store).
                let expected = cell(wanted);
                let actual = &got[index * bytes..(index + 1) * bytes];
                assert_eq!(actual, &expected[..], "{ty} {name}({a}, {b}) = {wanted}");
            }
        }
    }
}

/// A narrow cell on the host: a store into an 8- or 16-bit cell wraps or saturates the exact
/// value; a widening load is exact.
#[test]
#[ignore = "toolchain test: compiles and runs the printed kernel with a host clang"]
fn narrow_cells_wrap_and_saturate_at_the_store_on_the_host() {
    let values: Vec<i64> = vec![
        0,
        1,
        -1,
        127,
        128,
        -128,
        -129,
        255,
        256,
        32767,
        32768,
        -32768,
        -32769,
        65535,
        65536,
        i64::from(i32::MAX),
        -(1 << 31),
    ];
    let x: Vec<u8> = values
        .iter()
        .flat_map(|v| i32::try_from(*v).unwrap().to_le_bytes())
        .collect();
    let z = x.clone();
    for (to, bytes, low, high) in [
        (ScalarType::U8, 1usize, 0_i64, 255_i64),
        (ScalarType::I8, 1, -128, 127),
        (ScalarType::U16, 2, 0, 65535),
        (ScalarType::I16, 2, -32768, 32767),
    ] {
        for policy in [StorePolicy::Wrapping, StorePolicy::Saturating] {
            let mut kernel = KernelBuilder::new("k");
            let x_buf = kernel.buffer("x", ScalarType::I32, Access::Read);
            let _z_buf = kernel.buffer("z", ScalarType::I32, Access::Read);
            let y = kernel.buffer("y", to, Access::Write);
            kernel.store_with(
                y.at(thread_x()),
                x_buf.load(thread_x()),
                AccessWidth::W1,
                policy,
            );
            let program = finish(kernel, Launch::linear(Size::lit(64), Size::lit(1)));
            let got = run_on_host(&program, values.len(), [4, 4, bytes], &x, &z);
            for (index, value) in values.iter().enumerate() {
                let wanted = if policy == StorePolicy::Saturating {
                    (*value).clamp(low, high)
                } else {
                    let span = high - low + 1;
                    (*value - low).rem_euclid(span) + low
                };
                let expected = wanted.to_le_bytes();
                let actual = &got[index * bytes..(index + 1) * bytes];
                assert_eq!(actual, &expected[..bytes], "{to} {policy:?} of {value}");
            }
        }
    }
}

#[test]
fn print_programs_merges_module_and_deduplicates_helpers_and_entries() {
    let p1 = unary(ScalarType::F32, MathFn::Exp);
    let p2 = unary(ScalarType::F32, MathFn::Exp);
    let make_shared = || {
        let mut kernel = KernelBuilder::new("shared_k");
        let x = kernel.buffer("x", ScalarType::F32, Access::Read);
        let y = kernel.buffer("y", ScalarType::F32, Access::Write);
        let s = kernel.shared("buf", ScalarType::F32, Size::lit(64));
        kernel.store(s.at(thread_x()), x.load(thread_x()));
        kernel.store(y.at(thread_x()), s.load(thread_x()));
        finish(kernel, Launch::linear(Size::lit(64), Size::lit(1)))
    };
    let p3 = make_shared();
    let p4 = make_shared();

    let target = target();
    let empty = LlvmPrinter::amdgcn_gfx942()
        .print_programs(&[], &target)
        .unwrap();
    assert_eq!(empty.matches("target triple = ").count(), 1, "{empty}");
    assert!(!empty.contains("attributes #0"), "{empty}");
    assert!(!empty.contains("define amdgpu_kernel"), "{empty}");

    let merged = LlvmPrinter::amdgcn_gfx942()
        .print_programs(&[&p1, &p2, &p3, &p4], &target)
        .unwrap();
    assert_eq!(
        merged.matches("target datalayout = ").count(),
        1,
        "{merged}"
    );
    assert_eq!(merged.matches("target triple = ").count(), 1, "{merged}");
    assert_eq!(merged.matches("attributes #0 = ").count(), 1, "{merged}");
    assert_eq!(
        merged.matches("define amdgpu_kernel void @").count(),
        4,
        "{merged}"
    );
    assert!(
        merged.contains("define amdgpu_kernel void @kir_k("),
        "{merged}"
    );
    assert!(
        merged.contains("define amdgpu_kernel void @kir_k_2("),
        "{merged}"
    );
    assert!(
        merged.contains("define amdgpu_kernel void @kir_shared_k("),
        "{merged}"
    );
    assert!(
        merged.contains("define amdgpu_kernel void @kir_shared_k_2("),
        "{merged}"
    );
    assert_eq!(
        merged
            .matches("define internal float @kir.math.exp.f32(")
            .count(),
        1,
        "{merged}"
    );
    assert_eq!(
        merged
            .matches("declare i32 @llvm.amdgcn.workitem.id.x()")
            .count(),
        1,
        "{merged}"
    );
    assert!(
        merged.contains("@sh.kir_shared_k.buf = internal addrspace(3) global [64 x float]"),
        "{merged}"
    );
    assert!(
        merged.contains("@sh.kir_shared_k_2.buf = internal addrspace(3) global [64 x float]"),
        "{merged}"
    );
    let single = print(&p1);
    let single_via_programs = LlvmPrinter::amdgcn_gfx942()
        .print_programs(&[&p1], &target)
        .unwrap();
    assert_eq!(single_via_programs, single);
}
