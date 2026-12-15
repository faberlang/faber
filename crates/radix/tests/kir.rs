//! KIR is available from the façade without selecting an emitter feature.
#[test]
fn facade_exposes_the_owned_kernel_ir_and_validator() {
    let t = radix::kir::Target::metal();
    let p = radix::kir::build::ProgramBuilder::new("facade", &t, radix::kir::KernelTier::Default)
        .build();
    let report = radix::kir::validate(&p, &t).expect("empty program");
    assert_eq!(report.not_run, []);
}
