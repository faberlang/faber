#![cfg(feature = "private-tests")]
//! A module-level `const tensor<f16, [N]>` lookup table read inside a `thread lane`
//! kernel reaches the Cranelift KIR printer as an initialized `PrivateArray` of
//! `f16` cells.
//!
//! The lane lowering fits each half constant to its storage format
//! (`Constant::Float { ty: F16, .. }`); the printer packs those cells through
//! `f32`, the route the language gives `f16` (storage only, never narrowed from
//! `f64` in one step). The route is the package device's: emission, then the
//! lane lowering, then the Cranelift printer.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;

const SOURCE: &str = r#"
const tensor<f16, [4]> F16_TENSOR = [0.0, 0.5, 1.0, 1.5] ↦ tensor<f16, [4]>

@ public
kernel k_tensor<size N>(tensor<u32, [N]> codes, mut tensor<f32, [N]> out) → void {
    for from codes at [i] thread lane let c {
        out[[i]] ← F16_TENSOR[c] ↦ f32
    }
}

main {
    let tensor<u32, [4]> codes ← [0, 1, 2, 3] ↦ tensor<u32, [4]>
    mut tensor<f32, [4]> out ← tf32[4] {}
    k_tensor(codes, mut out)
    print out[[0]]
    print out[[3]]
}
"#;

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::MirClif)),
        "f16-const-lut.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

#[test]
fn an_f16_const_tensor_lookup_in_a_lane_kernel_prints_for_cranelift() {
    let unit = analyze(SOURCE);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("the device program materializes");
    let (position, kernel_unit) = device
        .kernels
        .iter()
        .enumerate()
        .find(|(_, unit)| unit.entry == "k2")
        .expect("the lookup kernel is in the device program");
    let emission = &emissions[position];
    let context = lowered.validated.validation();
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, .. } =
        &kernel_unit.plan
    else {
        panic!("the lookup kernel is a lane grid: {:?}", kernel_unit.plan);
    };
    let recoverable = Vec::new();
    let checked_slots = Vec::new();
    let program = radix_kir_lower::lane::lower_lane_kernel_with_prelaunch(
        &radix_kir_lower::lane::LaneKernel {
            name: &kernel_unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context,
            domain: Some(*source_resource),
            rank: *rank,
            nested_workgroup: *nested_workgroup,
            functions: &lowered.validated.program().functions,
            recoverable: &recoverable,
            checked_slots: &checked_slots,
        },
        None,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("the lane kernel lowers");
    // The table is a read-only private array of four f16 cells.
    let [stage] = program.stages.as_slice() else {
        panic!("one stage: {} stages", program.stages.len());
    };
    let radix_kir::StageWork::Kernel(kernel) = &stage.work else {
        panic!("the stage is a kernel body");
    };
    let [array] = kernel.private.as_slice() else {
        panic!("one private lookup table: {:?}", kernel.private);
    };
    assert_eq!(array.elem, radix_kir::Type::Scalar(radix_kir::ScalarType::F16));
    assert_eq!(array.init.as_ref().map(Vec::len), Some(4));
    radix_kir::printer::Printer::print(&radix_kir_clif::kir::ClifPrinter, &program, &radix_kir::Target::cranelift())
        .unwrap_or_else(|error| panic!("the Cranelift printer packs {array:?}: {error:?}"));
}
