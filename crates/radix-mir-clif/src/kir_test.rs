//! The Cranelift KIR printer seam: what it admits is tested beside the
//! lowering (`kir/lane_test.rs`); this file keeps the refusals that come
//! before any lowering.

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

fn wide_intermediate_program(target: &Target) -> Program {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, Expr};

    let mut k = KernelBuilder::new("wide_intermediate");
    let a = k.scalar("a", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let sum = Expr::arith(ArithOp::Add, a, lit_int(ScalarType::I64, 1));
    let value = Expr::arith(ArithOp::Div, sum, lit_int(ScalarType::I64, 2));
    k.store(out.at(lit_u32(0)), value);
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn a_signed_word_intermediate_outside_i64_is_refused_by_capability_name() {
    use radix_kir::capability::Feature;

    let target = Target::cranelift();
    match ClifPrinter.print(&wide_intermediate_program(&target), &target) {
        Err(PrintError::Refused { missing }) => assert!(
            missing
                .missing
                .iter()
                .any(|requirement| requirement.feature == Feature::WideIntegerCarrier),
            "{}",
            missing.render()
        ),
        other => panic!("expected wide-carrier refusal, got {other:?}"),
    }
}

#[test]
fn a_valid_program_prints() {
    let target = Target::cranelift();
    assert_eq!(ClifPrinter.kind(), target.kind);
    let printed = ClifPrinter.print(&copy_program(&target), &target).unwrap();
    assert_eq!(printed.stages.len(), 1);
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
        matches!(&error, PrintError::NotImplemented { feature, printer: "clif", .. } if feature.contains("metal")),
        "{error:?}"
    );
}

/// The Cranelift printer's not-implemented refusal carries a not-yet diagnostic issue.
#[test]
fn not_implemented_refusals_carry_a_not_yet_issue() {
    let error = PrintError::not_implemented("a construct", "clif");
    assert_eq!(error.issue(), Some("clif_not_yet"));
    assert!(
        error
            .issue()
            .is_some_and(|issue| issue.ends_with("_not_yet"))
    );
}
