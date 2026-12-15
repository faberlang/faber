//! `corpus/device/c4-lane-inner-loop` from its corpus source through the
//! product's own pipeline (parse, source checking, MIR lowering, the device
//! program plan, the default-tier lowering of each GPU target) and the KIR
//! oracle: the in-lane stand-in for the device runs of an existing
//! `thread lane` row. Each of the case's five lane kernels, lowered as `metal`
//! and as `nvptx-sm80` launch it and run as that target in the KIR oracle,
//! writes the case's `+++ text stdout` oracle cell by cell without a fault,
//! with the serial inner loop of a lane body planned as an ordinary loop. The
//! device runs stay with the hardware hosts.
use radix_hir::LibraryRegistry;
use radix_kir::ScalarType;
use radix_kir::ir::StorePolicy;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

#[path = "common/main_without_prints.rs"]
mod main_without_prints;

const CASE: &str = include_str!("../../../corpus/device/c4-lane-inner-loop/src/main.fab");

/// Each kernel of the case, the shape of the tensor it writes, and the line
/// of the `+++ text stdout` oracle that holds that tensor.
const KERNELS: [(&str, [usize; 2], usize); 5] = [
    ("sum_after", [6, 1], 0),
    ("sum_inside", [6, 1], 1),
    ("row_looped", [6, 4], 2),
    ("row_repeated", [6, 4], 3),
    ("components", [6, 6], 4),
];

/// The case's source tensor, `src` in `main`.
const SRC: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    main_without_prints::body(case)
}

/// The case's `+++ text stdout` oracle, one `f32` vector per line.
fn stdout_oracle() -> Vec<Vec<f32>> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(", ")
                .map(|cell| cell.parse::<f32>().expect("an f32 cell of the oracle"))
                .collect()
        })
        .collect()
}

/// Runs `f` on the `main.fab` case `CASE` lowers to: the validated MIR, its
/// interner, the device program's kernel units and their emissions, in the
/// product's own order.
fn with_lane_kernels<R>(
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a [radix_kir_lower::KernelUnit],
        &'a [radix_kir_lower::KernelEmission],
    ) -> R,
) -> R {
    let source = console_free_body(CASE);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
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
    assert_eq!(
        device.kernels.len(),
        KERNELS.len(),
        "the package lowers its five lane kernels: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels,
        &emissions,
    )
}

/// The index of the kernel unit lowering the MIR function named `kernel`.
fn kernel_index(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix_lexer::Interner,
    kernels: &[radix_kir_lower::KernelUnit],
    kernel: &str,
) -> usize {
    kernels
        .iter()
        .position(|unit| {
            validated.program().functions.iter().any(|function| {
                function.id == unit.function
                    && function
                        .name
                        .is_some_and(|name| interner.resolve(name) == kernel)
            })
        })
        .unwrap_or_else(|| panic!("the package lowers `{kernel}`"))
}

/// An `f32` buffer holding `values`, one cell each.
fn f32_buffer(values: &[f32]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::F32(*value), StorePolicy::Trapping)
            .expect("a cell of the fixture");
    }
    buffer
}

/// The first `cells` values of the buffer `b1`, each an `f32` cell.
fn read_f32s(memory: &Memory, cells: usize) -> Vec<f32> {
    (0..cells)
        .map(
            |index| match memory.buffer("b1").unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("b1[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// The kernel `kernel` of the case, run in the KIR oracle as `target` launches
/// it over `SRC` held in its source tensor `b0`: the cells it wrote to its
/// output tensor `b1`, of `shape`. A refusal at the default tier, a fault or
/// a failed launch panics.
fn lane_kernel_writes(target: &radix_kir::Target, kernel: &str, shape: [usize; 2]) -> Vec<f32> {
    use radix_kir::Determinism;

    with_lane_kernels(|validated, interner, metadata, kernels, emissions| {
        let index = kernel_index(validated, interner, kernels, kernel);
        let cells = shape[0] * shape[1];
        // The lane grid's call-site geometry takes each resource's shape: the
        // lane axis, and for a rank-2 output its columns.
        let source_axis = SRC.len() as u64;
        let output = if shape[1] > 1 {
            vec![shape[0] as u64, shape[1] as u64]
        } else {
            vec![source_axis]
        };
        radix_kir_lower::device_program::launch_geometry::geometry_for_call(
            &kernels[index],
            &[vec![source_axis], output],
        )
        .unwrap_or_else(|error| panic!("{}: `{kernel}` launches: {error:?}", target.id));
        let programs = radix_kir_lower::profile::lower_kernel(
            validated,
            metadata,
            &kernels[index],
            &emissions[index],
            target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: `{kernel}` lowers: {error:?}", target.id));
        assert_eq!(
            programs.len(),
            1,
            "{}: `{kernel}`: one launch class",
            target.id
        );
        let mut memory = Memory::new()
            .with_buffer("b0", f32_buffer(&SRC))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, cells))
            .with_extent("b0", 0, SRC.len() as u64)
            .with_extent("b1", 0, shape[0] as u64);
        if shape[1] > 1 {
            memory = memory.with_extent("b1", 1, shape[1] as u64);
        }
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| {
                panic!(
                    "{}: `{kernel}`: the oracle runs the kernel: {error:?}",
                    target.id
                )
            });
        assert_eq!(run.fault, None, "{}: `{kernel}` does not fault", target.id);
        read_f32s(&memory, cells)
    })
}

/// Every kernel plans as a lane grid over its one source axis: no thread
/// group, no workgroup fold, however the inner loop of a lane body is written.
#[test]
fn the_inner_loops_of_a_lane_body_plan_as_ordinary_loops() {
    with_lane_kernels(|validated, interner, _, kernels, _| {
        for (kernel, ..) in KERNELS {
            let index = kernel_index(validated, interner, kernels, kernel);
            assert!(
                matches!(
                    &kernels[index].plan,
                    CollectionKernelPlan::LaneGrid {
                        rank: 1,
                        nested_workgroup: None,
                        group_outer_axes: None,
                        ..
                    }
                ),
                "`{kernel}` plans as a lane grid over one axis: {:?}",
                kernels[index].plan
            );
        }
    });
}

/// The five GPU-shaped kernels, each run as `metal` and as `nvptx-sm80`
/// launch it, write the case's `+++ text stdout` oracle: `v * (1 + 2 + 3 +
/// 4)` per lane whether the store follows or sits inside the inner loop, the
/// lane's value across its row scaled by `[1, 2, 3, 4]`, the cell rewritten
/// four times, and six columns in straight-line code. The data are small
/// whole numbers, so the values are exact.
#[test]
fn the_lane_inner_loop_kernels_write_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    assert_eq!(oracle.len(), KERNELS.len(), "one oracle line per kernel");
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for (kernel, shape, line) in KERNELS {
            let written = lane_kernel_writes(&target, kernel, shape);
            assert_eq!(
                written, oracle[line],
                "{}: `{kernel}` writes its line of the oracle",
                target.id
            );
        }
    }
}
