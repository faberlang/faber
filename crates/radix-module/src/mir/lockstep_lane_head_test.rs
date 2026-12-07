//! Source to CPU KIR regression independent of the command-line package runner.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_kir::param::BoundParam;
use radix_kir::printer::BindingSource;
use radix_kir_clif::abi::{PackedArgRepr, STATUS_KIND, STATUS_OK};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    launch_geometry::geometry_for_call,
};
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, LaneGridAxis};

#[test]
fn lockstep_lane_head_executes_one_cpu_invocation_per_tuple() {
    let fixture = include_str!("../../../../corpus/reference/keyword/itera/filum-lockstep-head.fab");
    let program = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let source = format!("+++\nlocale = \"en\"\n+++\n{program}");
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::MirClif)),
        "lockstep-head.fab",
        &source,
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{errors:?}"));
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let context = lowered.validated.validation();
    let target = radix_kir::Target::cranelift();
    for (name, shape, expected) in [
        ("aligned_first", [2, 3], [104, 105, 106, 209, 210, 211]),
        ("range_first", [3, 2], [104, 209, 105, 210, 106, 211]),
    ] {
        let (position, unit) = device
            .kernels
            .iter()
            .enumerate()
            .find(|(_, kernel)| kernel.entry == name)
            .expect(name);
        let emission = &emissions[position];
        let CollectionKernelPlan::LaneGrid { source_resource, rank, head_axes, .. } = &unit.plan else {
            panic!("{name} did not lower to a device lane grid: {:?}", unit.plan);
        };
        assert_eq!(head_axes, &shape.map(LaneGridAxis::Literal));
        let geometry =
            geometry_for_call(unit, &[vec![2], vec![2], shape.into_iter().map(u64::from).collect()]).unwrap();
        assert_eq!(geometry.grid[0], 6_u32.div_ceil(geometry.block[0]));
        let kernel = radix_kir_lower::lane::LaneKernel {
            name,
            function: &emission.function,
            signature: &emission.signature,
            context,
            domain: *source_resource,
            rank: *rank,
            nested_workgroup: None,
            functions: &lowered.validated.program().functions,
            recoverable: &[],
            checked_slots: &[],
        };
        let kir = radix_kir_lower::lane::lower_lane_head_kernel(
            &kernel,
            None,
            &target,
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
            4,
            head_axes,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &target, 0).expect("compile CPU lane stage");
        let first = [10_i32, 20];
        let second = [4_i32, 9];
        let initial = [0_i32; 6];
        let mut output = initial;
        let rows: Vec<_> = stage
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Param(BoundParam::Buffer { name, .. }) if name == "b0" || name == "b1" => {
                    let source = if name == "b0" { &first } else { &second };
                    PackedArgRepr { read: source.as_ptr().cast(), scratch: std::ptr::null_mut(), len: 8, element: 0 }
                }
                BindingSource::Param(BoundParam::Buffer { name, .. }) if name == "b2" => PackedArgRepr {
                    read: initial.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: 24,
                    element: 4,
                },
                other => panic!("unexpected binding {other:?}"),
            })
            .collect();
        // Deliberately request padding lanes as well; they must not fetch or write.
        let mut status = [u32::MAX; 3];
        // SAFETY: all three bindings point to live arrays, and only the disjoint
        // output scratch is writable. The status array is the ABI's three words.
        unsafe { (stage.entry())(0, 9, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status[STATUS_KIND], STATUS_OK, "{name}: {status:?}");
        assert_eq!(output, expected, "{name}");
    }
}
