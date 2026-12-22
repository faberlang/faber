use crate::binding::plan;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::{Access, ConstantSlot};
use radix_kir::printer::{BindingSource, Printer};
use radix_kir::uniformity::Uniformity;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_llvm::LlvmPrinter;

#[test]
fn binding_plan_matches_llvm() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("a-b");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    k.extent("x", 0);
    k.constants("constants", vec![ConstantSlot::Window("w".into())]);
    k.scalar("scale", ScalarType::F32);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    let kernel = k.finish();
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    p.stage(kernel.clone(), launch.clone());
    p.stage(kernel, launch);
    let p = p.build();
    let plans = plan(&p, &target).unwrap();
    let llvm = LlvmPrinter::amdgcn_gfx942().print(&p, &target).unwrap();
    assert_eq!(
        plans
            .iter()
            .map(|(p, _)| p.printed_stage())
            .collect::<Vec<_>>(),
        llvm.stages
    );
    assert_eq!(plans[0].0.entry, "kir_a_b");
    assert_eq!(plans[1].0.entry, "kir_a_b_2");
    let args = &plans[0].0.kernargs;
    assert_eq!(
        args.iter().map(|a| a.offset).collect::<Vec<_>>(),
        [0, 8, 16]
    );
    assert!(matches!(
        args[1].binding.source,
        BindingSource::Constants(_)
    ));
    assert_eq!(plans[0].1.of_expr(&expr::thread_x()), Uniformity::Varying);
    assert_eq!(
        plans[0].1.of_expr(&x.load(expr::lit_u32(0))),
        Uniformity::Uniform
    );
}

#[test]
fn binding_plan_propagates_admission_errors() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), expr::lit_f32(1.0));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let mut p = p.build();
    assert!(matches!(
        plan(&p, &Target::metal()),
        Err(radix_kir::printer::PrintError::NotImplemented { .. })
    ));
    p.stages[0].launch.workgroup[0] = Size::lit(0);
    assert!(matches!(
        plan(&p, &target),
        Err(radix_kir::printer::PrintError::Invalid(_))
    ));
}

#[test]
fn binding_plan_scratch_fault_and_uniformity() {
    use crate::binding::KernargKind;
    use radix_kir::program::ScratchInit;
    let target = Target::amdgcn_gfx942();
    let mut p = ProgramBuilder::new("scratch", &target, KernelTier::Default);
    let stable = p.scratch("stable", ScalarType::F32, Size::lit(64), ScratchInit::Zero);
    let written = p.scratch("written", ScalarType::F32, Size::lit(64), ScratchInit::Zero);
    p.scratch("unused", ScalarType::F32, Size::lit(64), ScratchInit::Zero);
    let mut k = KernelBuilder::new("scratch");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(expr::thread_x()), stable.load(expr::lit_u32(0)));
    k.store(written.at(expr::thread_x()), stable.load(expr::thread_x()));
    k.fault(1, None);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let p = p.build();
    let plans = plan(&p, &target).unwrap();
    let llvm = LlvmPrinter::amdgcn_gfx942().print(&p, &target).unwrap();
    assert_eq!(plans[0].0.printed_stage(), llvm.stages[0]);
    assert_eq!(
        plans[0]
            .0
            .kernargs
            .iter()
            .map(|arg| arg.kind())
            .collect::<Vec<_>>(),
        [
            KernargKind::Buffer,
            KernargKind::Scratch,
            KernargKind::Scratch,
            KernargKind::FaultRecord
        ]
    );
    assert_eq!(
        plans[0].1.of_expr(&stable.load(expr::lit_u32(0))),
        Uniformity::Uniform
    );
    assert_eq!(
        plans[0].1.of_expr(&written.load(expr::lit_u32(0))),
        Uniformity::Varying
    );
}

#[test]
fn binding_plan_propagates_capability_refusal() {
    use radix_kir::capability::Feature;
    use radix_kir::printer::PrintError;
    let target = Target::amdgcn_gfx942();
    assert!(!target.supports(Feature::Float64));
    let mut k = KernelBuilder::new("double");
    let x = k.buffer("x", ScalarType::F64, Access::Read);
    let y = k.buffer("y", ScalarType::F64, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    match plan(&p.build(), &target) {
        Err(PrintError::Refused { missing }) => assert!(
            missing
                .missing
                .iter()
                .any(|r| r.feature == Feature::Float64)
        ),
        other => panic!("expected capability refusal: {other:?}"),
    }
}

#[test]
fn binding_plan_fault_record_requires_fault_statement() {
    use radix_kir::ir::StorePolicy;
    use radix_kir::types::AccessWidth;
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("trapping");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    k.store_with(
        y.at(expr::thread_x()),
        x.load(expr::thread_x()),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let plans = plan(&p.build(), &target).unwrap();
    assert!(
        plans[0]
            .0
            .kernargs
            .iter()
            .all(|arg| !matches!(arg.binding.source, BindingSource::FaultRecord))
    );
}
