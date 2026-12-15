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

/// The Cranelift target has no workgroup-scope shared memory, so it refuses a
/// workgroup broadcast by name instead of lowering one serially.
#[test]
fn a_workgroup_broadcast_is_refused_by_name() {
    use radix_kir::build::expr::workgroup_broadcast;

    let target = Target::cranelift();
    let mut k = KernelBuilder::new("broadcast");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), workgroup_broadcast(lit_f32(1.0)));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(256), Size::lit(1)));
    let error = ClifPrinter.print(&p.build(), &target).unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, printer: "clif", .. } if feature.contains("a workgroup broadcast") && feature.contains("shared memory")),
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

#[test]
fn shared_half_libcalls_match_kir_semantics() {
    let symbols = crate::libm_symbols();
    let find = |name| symbols.iter().find(|(n, _)| *n == name).unwrap().1;
    // These symbols are registered with the signatures used by both printers.
    let widen: extern "C" fn(u32) -> f32 =
        unsafe { std::mem::transmute(find("faber_kernel_half_to_f32")) };
    let narrow: extern "C" fn(f32) -> u32 =
        unsafe { std::mem::transmute(find("faber_kernel_f32_to_half")) };
    for bits in 0..=u16::MAX {
        let expected = radix_kir::semantics::half_to_f32(bits);
        assert_eq!(
            widen(u32::from(bits)).to_bits(),
            expected.to_bits(),
            "{bits:#06x}"
        );
        assert_eq!(
            narrow(expected),
            u32::from(radix_kir::semantics::f32_to_f16(
                expected,
                radix_kir::ir::Rounding::NearestEven
            )),
            "{bits:#06x}"
        );
    }
    for bits in [
        0x3300_0000,
        0x3380_0000,
        0x3f80_1000,
        0x3f80_3000,
        0x477f_f000,
        0x7f80_0001,
        0xffc1_2345,
    ] {
        let value = f32::from_bits(bits);
        assert_eq!(
            narrow(value),
            u32::from(radix_kir::semantics::f32_to_f16(
                value,
                radix_kir::ir::Rounding::NearestEven
            )),
            "{bits:#010x}"
        );
    }
}
