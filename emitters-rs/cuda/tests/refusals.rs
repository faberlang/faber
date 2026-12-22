//! What the printer does not print, refused by name.

use crate::common::recipes;
use faber_emit_cuda::PtxPrinter;
use radix_kir::KernelTier;
use radix_kir::build::expr::{lit_u32, math1, math2, shl};
use radix_kir::ir::MathFn;
use radix_kir::printer::{PrintError, Printer, RefusalClass};

fn feature(error: PrintError) -> String {
    match error {
        PrintError::NotImplemented {
            feature, printer, ..
        } => {
            assert_eq!(printer, "ptx");
            feature
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
}

#[test]
fn an_f64_transcendental_is_refused_by_name() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::{Access, Launch, ScalarType, Size, Target};
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("wide");
    let x = kernel.buffer("x", ScalarType::F64, Access::Read);
    let y = kernel.buffer("y", ScalarType::F64, Access::Write);
    let tid = expr::thread_x();
    kernel.store(y.at(tid.clone()), math1(MathFn::Tanh, x.load(tid)));
    let mut program = ProgramBuilder::new("wide", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let error = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_err();
    let feature = feature(error);
    assert!(
        feature.contains("tanh") && feature.contains("f64"),
        "{feature}"
    );
}

#[test]
fn an_exact_left_shift_is_refused_by_name() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::{Access, Launch, ScalarType, Size, Target};
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("shifts");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.store(y.at(expr::thread_x()), shl(expr::thread_x(), lit_u32(3)));
    let mut program = ProgramBuilder::new("shifts", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let error = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_err();
    assert!(feature(error).contains("exact left shift"));
}

#[test]
fn another_target_is_not_printed() {
    let case = recipes::scans().remove(0);
    let error = PtxPrinter::nvptx()
        .print(&case.program, &radix_kir::Target::metal())
        .unwrap_err();
    assert!(feature(error).contains("target"));
}

/// `hypot` has no PTX expansion yet: the refusal names the function, carries
/// the printer's not-yet issue, and is class NotYet.
#[test]
fn math_hypot_is_refused_as_a_not_yet_gap_by_name() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::{Access, Launch, ScalarType, Size, Target};
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("span");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let y = kernel.buffer("y", ScalarType::F32, Access::Read);
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let tid = expr::thread_x();
    kernel.store(
        out.at(tid.clone()),
        math2(MathFn::Hypot, y.load(tid.clone()), x.load(tid)),
    );
    let mut program = ProgramBuilder::new("span", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let error = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_err();
    match error {
        PrintError::NotImplemented {
            feature,
            printer,
            issue,
            class,
        } => {
            assert_eq!(printer, "ptx");
            assert_eq!(issue, "ptx_not_yet");
            assert_eq!(class, RefusalClass::NotYet);
            assert!(feature.contains("hypot"), "{feature}");
        }
        other => panic!("expected a not-yet refusal, got {other:?}"),
    }
}

/// The PTX printer's not-implemented refusal carries a not-yet diagnostic issue.
#[test]
fn not_implemented_refusals_carry_a_not_yet_issue() {
    let error = PrintError::not_implemented("a construct", "ptx");
    assert_eq!(error.issue(), Some("ptx_not_yet"));
    assert!(
        error
            .issue()
            .is_some_and(|issue| issue.ends_with("_not_yet"))
    );
}
