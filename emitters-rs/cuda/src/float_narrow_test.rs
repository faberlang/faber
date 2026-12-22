use crate::PtxPrinter;
use radix_kir::build::expr::{convert, lit_int, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

fn emit(value: i128, source: ScalarType, dest: ScalarType) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("float_narrow");
    let out = k.buffer("out", dest, Access::Write);
    let value = k.bind(lit_int(source, value));
    k.store(out.at(lit_u32(0)), convert(value, dest));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    PtxPrinter
        .print(&p.build(), &target)
        .expect("print")
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

fn emit_unbounded(source: ScalarType, dest: ScalarType) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("float_unbounded");
    let value = k.scalar("value", source);
    let out = k.buffer("out", dest, Access::Write);
    k.store(out.at(lit_u32(0)), convert(value, dest));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    PtxPrinter
        .print(&p.build(), &target)
        .expect("print")
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

#[test]
fn float_narrow_range_boundaries() {
    for dest in [ScalarType::F32, ScalarType::F64] {
        let suffix = if dest == ScalarType::F32 {
            "f32"
        } else {
            "f64"
        };
        for (n, source, input) in [
            (i32::MIN as i128, ScalarType::I64, "s32"),
            (i32::MAX as i128, ScalarType::I64, "s32"),
            (i32::MAX as i128 + 1, ScalarType::I64, "u32"),
            (i32::MAX as i128 + 1, ScalarType::U64, "u32"),
            (u32::MAX as i128, ScalarType::I64, "u32"),
            (u32::MAX as i128, ScalarType::U64, "u32"),
            (i32::MIN as i128 - 1, ScalarType::I64, "s64"),
            (u32::MAX as i128 + 1, ScalarType::I64, "s64"),
            (u32::MAX as i128 + 1, ScalarType::U64, "u64"),
        ] {
            let text = emit(n, source, dest);
            let needle = format!("cvt.rn.{suffix}.{input}");
            assert!(text.contains(&needle), "{n}: {needle}\n{text}");
        }
        for (source, input) in [(ScalarType::I64, "s64"), (ScalarType::U64, "u64")] {
            let text = emit_unbounded(source, dest);
            let needle = format!("cvt.rn.{suffix}.{input}");
            assert!(text.contains(&needle), "{needle}\n{text}");
        }
    }
}

#[test]
fn float_narrow_word_locals() {
    for dest in [ScalarType::F32, ScalarType::F64] {
        for (source, wide, input) in [
            (ScalarType::I32, ScalarType::I64, "s32"),
            (ScalarType::U32, ScalarType::U64, "u32"),
            (ScalarType::U32, ScalarType::I64, "u32"),
        ] {
            let target = Target::nvptx_sm80();
            let mut k = KernelBuilder::new("word_to_float");
            let value = k.scalar("value", source);
            let value = k.bind(convert(value, wide));
            let out = k.buffer("out", dest, Access::Write);
            k.store(out.at(lit_u32(0)), convert(value, dest));
            let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
            let printed = PtxPrinter.print(&p.build(), &target).expect("print");
            let text = printed.artifact.text().expect("text");
            let suffix = if dest == ScalarType::F32 {
                "f32"
            } else {
                "f64"
            };
            let needle = format!("cvt.rn.{suffix}.{input}");
            assert!(text.contains(&needle), "{needle}\n{text}");
            if source == ScalarType::U32 {
                assert!(!text.contains("cvt.u64.u32"), "{text}");
                assert!(!text.contains("cvt.s64.u32"), "{text}");
            }
        }
    }
}

#[test]
fn float_narrow_reduces_proven_unsigned_arithmetic() {
    use radix_kir::build::expr::{add, thread_x};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("arithmetic_to_float");
    let x = k.bind(convert(thread_x(), ScalarType::U64));
    let y = k.bind(convert(thread_x(), ScalarType::U64));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), convert(add(x, y), ScalarType::F32));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let printed = PtxPrinter.print(&p.build(), &target).expect("print");
    let text = printed.artifact.text().expect("text");
    assert!(text.contains("add.u32"), "{text}");
    assert!(text.contains("cvt.rn.f32.s32"), "{text}");
    assert!(!text.contains("add.u64"), "{text}");
}

#[test]
fn float_narrow_preserves_rounding_and_policy() {
    use radix_kir::build::expr::convert_with;
    use radix_kir::ir::{Rounding, StorePolicy};
    for (policy, rounding, needle) in [
        (StorePolicy::Plain, Rounding::TowardZero, "cvt.rz.f32.s32"),
        (
            StorePolicy::Saturating,
            Rounding::NearestEven,
            "cvt.rn.f32.s32",
        ),
    ] {
        let target = Target::nvptx_sm80();
        let mut k = KernelBuilder::new("rounded_float");
        let value = k.bind(lit_int(ScalarType::I64, -17));
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(
            out.at(lit_u32(0)),
            convert_with(value, ScalarType::F32, policy, rounding),
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = PtxPrinter.print(&p.build(), &target).expect("print");
        let text = printed.artifact.text().expect("text");
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

#[test]
fn float_narrow_keeps_signed_arithmetic_in_its_carrier() {
    use radix_kir::build::expr::add;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("signed_arithmetic_to_float");
    let x = k.bind(lit_int(ScalarType::I64, i32::MAX as i128));
    let y = k.bind(lit_int(ScalarType::I64, 1));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), convert(add(x, y), ScalarType::F32));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter.print(&p.build(), &target).expect("print");
    let text = printed.artifact.text().expect("text");
    assert!(text.contains("add.s64"), "{text}");
    assert!(text.contains("cvt.rn.f32.u32"), "{text}");
}
