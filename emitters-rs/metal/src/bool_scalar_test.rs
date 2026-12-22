use crate::kir::MetalPrinter;
use radix_kir::build::expr::lit_u32;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::printer::Printer;
use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn bool_scalar_launch_argument_prints_as_byte() {
    for target in [Target::metal(), Target::metal4()] {
        let mut k = KernelBuilder::new("bool_scalar");
        let flag = k.scalar("flag", ScalarType::Bool);
        let out = k.buffer("out", ScalarType::Bool, Access::Write);
        k.store(out.at(lit_u32(0)), flag);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = MetalPrinter.print(&p.build(), &target).unwrap();
        assert!(printed.artifact.text().unwrap().contains("constant uchar*"));
        assert!(printed.artifact.text().unwrap().contains("!= 0"));
    }
}
