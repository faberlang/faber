//! Metal MSL emission check for `crux_rows` cross-entropy lowering.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::printer::Printer;
use radix_kir::validate::validate;
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::crux_rows::{self, CruxRowsSpec};
use radix_kir_lower::kernel_plan::{ComputePrecision, PlanEpsilon};

fn emit_crux_rows(rows: u32, width: u32) -> String {
    let target = Target::metal();
    let spec = CruxRowsSpec {
        name: "ce".into(),
        logits: "logits".into(),
        targets: "targets".into(),
        scratch: "ce.partials".into(),
        output: "out".into(),
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F32),
        determinism: Determinism::Bounded,
        tier: KernelTier::Default,
    };
    let program = crux_rows::build(&spec, rows, width, &target).expect("build");
    validate(&program, &target).expect("validate");
    let printed = MetalPrinter.print(&program, &target).expect("print");
    printed.artifact.text().expect("msl text").to_owned()
}

#[test]
fn crux_rows_metal_emits_valid_msl() {
    for (rows, width) in [(256, 2), (2, 2), (1, 3)] {
        let msl = emit_crux_rows(rows, width);
        assert!(msl.contains("as_type<uint>"), "{rows}x{width}:\n{msl}");
        assert!(msl.contains("as_type<float>"), "{rows}x{width}:\n{msl}");
        assert!(!msl.contains("double"), "{rows}x{width}:\n{msl}");
        assert!(!msl.contains("fast::"), "{rows}x{width}:\n{msl}");
        assert!(!msl.contains("ldexp("), "{rows}x{width}:\n{msl}");
    }
    let msl = emit_crux_rows(256, 2);
    // Guard against DAZ float-zero comparisons on subnormal target inputs.
    assert!(
        !msl.contains("b_targets[((ulong)((ulong)v0 + (ulong)((ulong)v8)))] == 0.0f"),
        "{msl}"
    );
    assert!(
        !msl.contains("b_targets[((ulong)((ulong)v0 + (ulong)((ulong)v10)))] == 0.0f"),
        "{msl}"
    );
    if let Ok(path) = std::env::var("DUMP_CE_MSL") {
        std::fs::write(path, &msl).expect("dump msl");
    }
}
