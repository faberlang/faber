use radix_kir::build::{KernelBuilder, ProgramBuilder, expr::thread_x};
use radix_kir::printer::{PrintError, Printer, RefusalClass};
use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn bool_scalar_is_refused_with_parameter_and_target() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("choose");
    let flag = k.scalar("negate", ScalarType::Bool);
    let out = k.buffer("out", ScalarType::Bool, Access::Write);
    k.store(out.at(thread_x()), flag);
    let mut p = ProgramBuilder::new("choose", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let error = crate::AmdDirectPrinter::gfx942()
        .print(&p.build(), &target)
        .unwrap_err();
    match error {
        PrintError::NotImplemented { feature, class, .. } => {
            assert_eq!(class, RefusalClass::NotYet);
            assert!(feature.contains("negate"));
            assert!(feature.contains(&target.id.to_string()));
        }
        other => panic!("unexpected refusal: {other:?}"),
    }
}
