//! `corpus/device/c4-lane-extrema` from its corpus source through the
//! product's own pipeline (parse, source checking, MIR lowering, the device
//! program plan). The `extrema` kernel is a `thread lane` loop whose body
//! takes the IEEE-754 minimum and maximum of two cells: NaN from either
//! operand gives NaN, and `-0.0` orders below `0.0`. Lowered as `metal` and
//! as `nvptx-sm80` launch it and run as that target in the KIR oracle, it
//! writes the case's `+++ text stdout` oracle cell by cell without a fault:
//! the in-lane stand-in for the device runs of an existing lane row.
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

const CASE: &str = include_str!("../../../corpus/device/c4-lane-extrema/src/main.fab");

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    main_without_prints::body(case)
}

/// An `f32` cell as the case spells it: `NaN`, or a decimal literal.
fn cell(token: &str) -> f32 {
    let token = token.trim();
    if token == "NaN" {
        f32::NAN
    } else {
        token.parse::<f32>().expect("an f32 cell")
    }
}

/// The case's `+++ text stdout` oracle: for each lane, `low[i]` then
/// `high[i]`, one cell per line.
fn stdout_oracle() -> Vec<f32> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| cell(line))
        .collect()
}

/// The cell list `main` binds to the tensor `name`, in the case's
/// `name ← [a, b, …] ↦ tensor<f32, [n]>` declaration.
fn source_tensor(case: &str, name: &str) -> Vec<f32> {
    let declaration = case
        .lines()
        .find(|line| line.contains(&format!(" {name} ← [")))
        .unwrap_or_else(|| panic!("the case binds `{name}` to a literal"));
    let literal = declaration
        .split_once(&format!(" {name} ← "))
        .unwrap()
        .1
        .split_once(" ↦ ")
        .unwrap()
        .0;
    literal
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(", ")
        .map(cell)
        .collect()
}

/// Runs `f` on the `main.fab` case `CASE` lowers to: the validated MIR, its
/// interner, the device program's kernel unit and its emission, in the
/// product's own order.
fn with_extrema_kernel<R>(
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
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
        1,
        "the package lowers its one lane kernel: {:?}",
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
        &device.kernels[0],
        &emissions[0],
    )
}

/// An `f32` buffer holding `values`, one cell each, NaN included.
fn f32_buffer(values: &[f32]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::F32(*value), StorePolicy::Plain)
            .expect("a cell of the fixture");
    }
    buffer
}

/// The first `cells` values of the buffer `name`, each an `f32` cell.
fn read_f32s(memory: &Memory, name: &str, cells: usize) -> Vec<f32> {
    (0..cells)
        .map(
            |index| match memory.buffer(name).unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("{name}[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// Two cells agree under the case's law: NaN with NaN whatever the payload,
/// and otherwise equal values, a zero with the sign of the other zero.
fn same_cell(written: f32, expected: f32) -> bool {
    (written.is_nan() && expected.is_nan())
        || (written == expected && written.is_sign_negative() == expected.is_sign_negative())
}

/// The kernel plans as a lane grid over its one axis: no thread group, no
/// workgroup fold.
#[test]
fn the_extrema_kernel_plans_as_a_lane_grid() {
    with_extrema_kernel(|_, _, _, kernel, _| {
        assert!(
            matches!(
                &kernel.plan,
                CollectionKernelPlan::LaneGrid {
                    rank: 1,
                    nested_workgroup: None,
                    group_outer_axes: None,
                    ..
                }
            ),
            "`extrema` plans as a lane grid over one axis: {:?}",
            kernel.plan
        );
    });
}

/// The GPU-shaped kernel, run as each target launches it over the case's own
/// `left` and `right` tensors, writes the case's `+++ text stdout` oracle:
/// per lane the minimum into `low` and the maximum into `high`, NaN from
/// either operand, and `-0.0` below `0.0`. The KIR oracle is the in-lane
/// stand-in for the device; the device runs stay with the hardware hosts.
#[test]
fn the_extrema_kernel_writes_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Determinism;
    use radix_kir::Target;

    let left = source_tensor(CASE, "left");
    let right = source_tensor(CASE, "right");
    assert_eq!(left.len(), right.len(), "the operands share one axis");
    let lanes = left.len();
    let oracle = stdout_oracle();
    assert_eq!(
        oracle.len(),
        2 * lanes,
        "the oracle: `low[i]`, `high[i]` per lane"
    );
    let low = oracle.iter().step_by(2).copied().collect::<Vec<f32>>();
    let high = oracle
        .iter()
        .skip(1)
        .step_by(2)
        .copied()
        .collect::<Vec<f32>>();

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let (written_low, written_high) =
            with_extrema_kernel(|validated, _, metadata, kernel, emission| {
                radix_kir_lower::device_program::launch_geometry::geometry_for_call(
                    kernel,
                    &[
                        vec![lanes as u64],
                        vec![lanes as u64],
                        vec![lanes as u64],
                        vec![lanes as u64],
                    ],
                )
                .unwrap_or_else(|error| panic!("{}: `extrema` launches: {error:?}", target.id));
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    kernel,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: `extrema` lowers: {error:?}", target.id));
                assert_eq!(programs.len(), 1, "{}: one launch class", target.id);
                let mut memory = Memory::new()
                    .with_buffer("b0", f32_buffer(&left))
                    .with_buffer("b1", f32_buffer(&right))
                    .with_buffer("b2", Buffer::zeroed(ScalarType::F32, lanes))
                    .with_buffer("b3", Buffer::zeroed(ScalarType::F32, lanes));
                for buffer in ["b0", "b1", "b2", "b3"] {
                    memory = memory.with_extent(buffer, 0, lanes as u64);
                }
                let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
                    .unwrap_or_else(|error| {
                        panic!("{}: the oracle runs the kernel: {error:?}", target.id)
                    });
                assert_eq!(run.fault, None, "{}: the kernel does not fault", target.id);
                (
                    read_f32s(&memory, "b2", lanes),
                    read_f32s(&memory, "b3", lanes),
                )
            });
        for (name, written, expected) in
            [("low", &written_low, &low), ("high", &written_high, &high)]
        {
            for lane in 0..lanes {
                assert!(
                    same_cell(written[lane], expected[lane]),
                    "{}: `{name}[{lane}]`: wrote {}, the oracle holds {}",
                    target.id,
                    written[lane],
                    expected[lane]
                );
            }
        }
    }
}
