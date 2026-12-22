use crate::printer::LlvmPrinter;
use radix_kir::build::expr::lit_u32;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::printer::Printer;
use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn bool_scalar_launch_argument_prints_as_byte() {
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("bool_scalar");
        let flag = k.scalar("flag", ScalarType::Bool);
        let out = k.buffer("out", ScalarType::Bool, Access::Write);
        k.store(out.at(lit_u32(0)), flag);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).unwrap();
        let text = printed.artifact.text().unwrap();
        assert!(text.contains("load i8"));
        assert!(text.contains("icmp ne i8"));
    }
}
