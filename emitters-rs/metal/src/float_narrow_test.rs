use crate::kir::MetalPrinter;
use radix_kir::build::expr::{convert, lit_int, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

fn emit(value: i128, source: ScalarType, dest: ScalarType) -> String {
    let target = Target::metal();
    let mut k = KernelBuilder::new("float_narrow");
    let out = k.buffer("out", dest, Access::Write);
    let value = k.bind(lit_int(source, value));
    k.store(out.at(lit_u32(0)), convert(value, dest));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    MetalPrinter
        .print(&p.build(), &target)
        .expect("print")
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

fn emit_unbounded(source: ScalarType, dest: ScalarType) -> String {
    let target = Target::metal();
    let mut k = KernelBuilder::new("float_unbounded");
    let value = k.scalar("value", source);
    let out = k.buffer("out", dest, Access::Write);
    k.store(out.at(lit_u32(0)), convert(value, dest));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    MetalPrinter
        .print(&p.build(), &target)
        .expect("print")
        .artifact
        .text()
        .unwrap()
        .to_owned()
}

#[test]
fn float_narrow_range_boundaries() {
    for (n, source, needle) in [
        (i32::MIN as i128, ScalarType::I64, "((float)((int)"),
        (i32::MAX as i128, ScalarType::I64, "((float)((int)"),
        (i32::MAX as i128 + 1, ScalarType::I64, "((float)((uint)"),
        (i32::MAX as i128 + 1, ScalarType::U64, "((float)((uint)"),
        (u32::MAX as i128, ScalarType::I64, "((float)((uint)"),
        (u32::MAX as i128, ScalarType::U64, "((float)((uint)"),
        (i32::MIN as i128 - 1, ScalarType::I64, "((float)v"),
        (u32::MAX as i128 + 1, ScalarType::I64, "((float)v"),
        (u32::MAX as i128 + 1, ScalarType::U64, "((float)v"),
    ] {
        let text = emit(n, source, ScalarType::F32);
        assert!(text.contains(needle), "{n}: {needle}\n{text}");
    }
    for source in [ScalarType::I64, ScalarType::U64] {
        let text = emit_unbounded(source, ScalarType::F32);
        assert!(text.contains("((float)"), "{text}");
        assert!(!text.contains("((float)((int)"), "{text}");
        assert!(!text.contains("((float)((uint)"), "{text}");
    }
}

#[test]
fn float_narrow_word_locals() {
    for (source, wide, needle) in [
        (ScalarType::I32, ScalarType::I64, "((float)((int)"),
        (ScalarType::U32, ScalarType::U64, "((float)((uint)"),
    ] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("word_to_float");
        let value = k.scalar("value", source);
        let value = k.bind(convert(value, wide));
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(out.at(lit_u32(0)), convert(value, ScalarType::F32));
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = MetalPrinter.print(&p.build(), &target).expect("print");
        let text = printed.artifact.text().expect("text");
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}
