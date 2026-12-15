//! `corpus/device/lane-permutation-store` from its corpus source through the
//! product's own pipeline (parse, source checking, MIR lowering, the device
//! program plan, the default-tier lowering of each GPU target) and the KIR
//! oracle: the in-lane stand-in for the device runs of an existing `thread
//! lane` row whose store is a permutation of the lane grid. Both kernels read
//! `src` at `[i, p]` and store at `o[[p, i]]`, so the lane grid is a rank-2
//! lane grid and no lane writes its own coordinate. Lowered as `metal` and as
//! `nvptx-sm80` launch them and run them as that target in the KIR oracle over
//! each call's own source, they write the case's `+++ text stdout` oracle cell
//! for cell without a fault. The device runs stay with the hardware hosts.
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

const CASE: &str = include_str!("../../../corpus/device/lane-permutation-store/src/main.fab");

/// The four device calls of `main`, in call order: the kernel, the rows and
/// columns of its source, and the oracle line it prints. Every source holds
/// `1..=rows * cols` row-major, as the case spells its tensors.
const CALLS: [(&str, [usize; 2], usize); 4] = [
    ("transpose_store", [3, 4], 0),
    ("transpose_store", [4, 4], 1),
    ("transpose_square", [4, 4], 2),
    ("transpose_store", [3, 5], 3),
];

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver: the import goes, and so does
/// every `console.out` line of `main`. The kernels and the tensors `main`
/// hands them are untouched.
fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .lines()
        .filter(|line| !line.trim().starts_with("console.out "))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One oracle line, `[a, b, ...]`: its cells.
fn cells_of_line(line: &str) -> Vec<f32> {
    let inner = line
        .trim()
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or_else(|| panic!("an oracle list: {line}"));
    inner
        .split(", ")
        .map(|cell| cell.parse::<f32>().expect("an f32 cell of the oracle"))
        .collect()
}

/// The case's `+++ text stdout` oracle: one line of cells per device call.
fn stdout_oracle() -> Vec<Vec<f32>> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(cells_of_line)
        .collect()
}

/// The source tensor of a call: `1..=rows * cols`, row-major.
fn source(rows: usize, cols: usize) -> Vec<f32> {
    (1..=rows * cols).map(|cell| cell as f32).collect()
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
    let body = console_free_body(CASE);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&body, &pack));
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
    // Each call site lowers its own kernel unit, one per device call.
    assert_eq!(
        device.kernels.len(),
        CALLS.len(),
        "the package lowers one kernel unit per device call: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        emissions.len(),
        device.kernels.len(),
        "one emission per kernel unit"
    );
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels,
        &emissions,
    )
}

/// The kernel unit of `CALLS[call]`, in call order: it lowers the MIR function
/// the case names for that call.
fn call_kernel<'a>(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix_lexer::Interner,
    kernels: &'a [radix_kir_lower::KernelUnit],
    call: usize,
) -> &'a radix_kir_lower::KernelUnit {
    let (kernel, ..) = CALLS[call];
    let unit = &kernels[call];
    assert!(
        validated.program().functions.iter().any(|function| {
            function.id == unit.function
                && function
                    .name
                    .is_some_and(|name| interner.resolve(name) == kernel)
        }),
        "kernel unit {call} lowers `{kernel}`"
    );
    unit
}

/// An `f32` buffer holding `values`, one cell each.
fn f32_buffer(values: &[f32]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::F32(*value), StorePolicy::Plain)
            .expect("a cell of the fixture");
    }
    buffer
}

/// The first `cells` values of the buffer `b1`, each an `f32` cell.
fn read_output(memory: &Memory, cells: usize) -> Vec<f32> {
    (0..cells)
        .map(
            |index| match memory.buffer("b1").unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("b1[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// Both kernels plan as a lane grid over the two axes of their source: no
/// thread group, no workgroup fold, though every store is transposed.
#[test]
fn both_kernels_plan_as_a_rank_two_lane_grid() {
    with_lane_kernels(|validated, interner, _, kernels, _| {
        for (call, &(kernel, ..)) in CALLS.iter().enumerate() {
            let unit = call_kernel(validated, interner, kernels, call);
            assert!(
                matches!(
                    &unit.plan,
                    CollectionKernelPlan::LaneGrid {
                        rank: 2,
                        nested_workgroup: None,
                        group_outer_axes: None,
                        ..
                    }
                ),
                "`{kernel}` plans as a lane grid over two axes: {:?}",
                unit.plan
            );
        }
    });
}

/// The kernel `kernel` over a `[rows, cols]` source, run in the KIR oracle as
/// `target` launches it: the cells it wrote to its `[cols, rows]` output,
/// row-major. A refusal at the default tier, a fault or a failed launch
/// panics.
fn transpose_writes(target: &radix_kir::Target, call: usize, [rows, cols]: [usize; 2]) -> Vec<f32> {
    use radix_kir::Determinism;

    let kernel = CALLS[call].0;
    with_lane_kernels(|validated, interner, metadata, kernels, emissions| {
        let unit = call_kernel(validated, interner, kernels, call);
        let source = source(rows, cols);
        let cells = rows * cols;
        // One shape per resource in parameter order: the `[rows, cols]`
        // source, then the `[cols, rows]` output.
        let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
            unit,
            &[
                vec![rows as u64, cols as u64],
                vec![cols as u64, rows as u64],
            ],
        )
        .unwrap_or_else(|error| panic!("{}: `{kernel}` launches: {error:?}", target.id));
        let lanes = u64::from(geometry.grid[0])
            * u64::from(geometry.grid[1])
            * u64::from(geometry.grid[2])
            * u64::from(geometry.block[0])
            * u64::from(geometry.block[1])
            * u64::from(geometry.block[2]);
        assert!(
            lanes >= cells as u64,
            "{}: `{kernel}`: the lane grid covers every element, {lanes} lanes",
            target.id
        );
        let programs = radix_kir_lower::profile::lower_kernel(
            validated,
            metadata,
            unit,
            &emissions[call],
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
            .with_buffer("b0", f32_buffer(&source))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, cells))
            .with_extent("b0", 0, rows as u64)
            .with_extent("b0", 1, cols as u64)
            .with_extent("b1", 0, cols as u64)
            .with_extent("b1", 1, rows as u64);
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| {
                panic!(
                    "{}: `{kernel}`: the oracle runs the kernel: {error:?}",
                    target.id
                )
            });
        assert_eq!(run.fault, None, "{}: `{kernel}` does not fault", target.id);
        read_output(&memory, cells)
    })
}

/// Both kernels, run as each target launches them over each call's own
/// source, write the case's `+++ text stdout` oracle cell for cell. Every
/// oracle line is the transpose of its source, where cell `k` of a line is
/// source cell `(k % rows) * cols + k / rows`: a lane grid that stored at its
/// own coordinate, or transposed only one axis, writes another line. The KIR
/// oracle is the in-lane stand-in for the device; the device runs stay with
/// the hardware hosts.
#[test]
fn the_transposing_kernels_write_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    assert_eq!(oracle.len(), CALLS.len(), "the oracle's four lines");
    for (&(_, [rows, cols], line), cells) in CALLS.iter().zip(&oracle) {
        assert_eq!(
            cells.len(),
            rows * cols,
            "oracle line {} holds a [{cols}, {rows}] tensor",
            line + 1
        );
        assert_ne!(
            *cells,
            source(rows, cols),
            "oracle line {} is not the source order",
            line + 1
        );
    }

    for target in [Target::metal(), Target::nvptx_sm80()] {
        for (call, &(kernel, [rows, cols], line)) in CALLS.iter().enumerate() {
            let written = transpose_writes(&target, call, [rows, cols]);
            let cells = &oracle[line];
            for (index, (value, expected)) in written.iter().zip(cells).enumerate() {
                assert_eq!(
                    value.to_bits(),
                    expected.to_bits(),
                    "{}: `{kernel}` over [{rows}, {cols}], cell {index}: wrote {}, the oracle holds {}",
                    target.id,
                    value,
                    expected
                );
            }
        }
    }
}
