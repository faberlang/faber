//! The Cranelift KIR printer seam refuses every program by name.

use crate::kir::ClifPrinter;
use radix_kir::build::expr::{lit_f32, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printer};
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};

fn copy_program(target: &Target) -> Program {
    let mut k = KernelBuilder::new("copy");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_f32(1.0));
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn a_valid_program_is_not_implemented_by_name() {
    let target = Target::cranelift();
    assert_eq!(ClifPrinter.kind(), target.kind);
    let error = ClifPrinter
        .print(&copy_program(&target), &target)
        .unwrap_err();
    assert_eq!(
        error,
        PrintError::NotImplemented {
            feature: "printer".into(),
            printer: "clif"
        }
    );
}

#[test]
fn an_invalid_program_is_refused_as_invalid_first() {
    let target = Target::cranelift();
    let mut k = KernelBuilder::new("bad");
    k.break_();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(matches!(
        ClifPrinter.print(&p.build(), &target),
        Err(PrintError::Invalid(_))
    ));
}

#[test]
fn a_target_of_another_kind_is_not_implemented() {
    let metal = Target::metal();
    let error = ClifPrinter
        .print(&copy_program(&metal), &metal)
        .unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, printer: "clif" } if feature.contains("metal")),
        "{error:?}"
    );
}
