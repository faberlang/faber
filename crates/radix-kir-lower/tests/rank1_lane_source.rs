//! `corpus/device/c4-rank1-lane` from its corpus source through the product's
//! own pipeline (parse, source checking, MIR lowering, the device program
//! plan, the default-tier lowering of each GPU target) and the KIR oracle:
//! the in-lane stand-in for the device runs of the rank-1 `thread lane` row.
//! `copy` is a `thread lane` loop over a runtime-shaped rank-1 tensor whose
//! load and store both use the double-bracket coordinate form `[[i]]`, which
//! must lower exactly as `[i]` does. Lowered as `metal` and as `nvptx-sm80`
//! launch it and run as that target in the KIR oracle over the case's own
//! `-- 8` source, it writes a cell-for-cell copy without a fault: the first
//! and last cells, the sum and the count of differing cells are the case's
//! `+++ text stdout` oracle. The device runs stay with the hardware hosts.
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

const CASE: &str = include_str!("../../../corpus/device/c4-rank1-lane/src/main.fab");

/// The case's `case.toml` argument `["8"]`: the length of the copy, the
/// shape `main` gives `src` and `dst`.
const N: usize = 8;

/// The source cell `main` binds at index `i`, as the case spells it:
/// `src[[i]] ← (i * 3 + 1)`.
fn source_cell(i: usize) -> f32 {
    (i * 3 + 1) as f32
}

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .to_owned()
}

/// The `main` head of the case as the CLI declares it: the `c4-rank1-lane`
/// command with its one integer operand, bound to `args.n`.
const CLI_MAIN_HEAD: &str = "@ cli { name = \"c4-rank1-lane\" }\n@ operand { type = int, binding = n }\nmain args args {\n    let signed n ← args.n\n";

/// The same head with the operand at its `case.toml` value: the harness has
/// no CLI program, so `main` takes no arguments.
fn plain_main_head() -> String {
    format!("main {{\n    let signed n ← {N}\n")
}

/// The `+++ faber` body of the case up to and including `main`'s call of
/// `copy`, rewritten for the single-module lowering harness, which has no
/// Norma import resolver and no CLI program: the import and the CLI head go,
/// `main` binds the case's `-- 8` operand as a literal, and its block is
/// closed after the call. The host code after the call reads the device
/// tensors with `coalesce zero`, which the harness does not resolve; the
/// kernel and the fixture it reads are untouched.
fn kernel_and_fixture_body(case: &str) -> String {
    let body = console_free_body(case);
    let head = body
        .find(CLI_MAIN_HEAD)
        .unwrap_or_else(|| panic!("`main` is the `c4-rank1-lane` command"));
    let body = format!(
        "{}{}{}",
        &body[..head],
        plain_main_head(),
        &body[head + CLI_MAIN_HEAD.len()..]
    );
    let call = "    copy(src, mut dst)\n";
    let end = body
        .find(call)
        .unwrap_or_else(|| panic!("`main` calls `copy`"))
        + call.len();
    body[..end].to_owned() + "}\n"
}

/// The case's `+++ text stdout` oracle as the case runs with `-- 8`: `n`,
/// `dst[[0]]`, `dst[[n - 1]]`, the sum of `dst` and the count of cells that
/// differ from `src`.
fn stdout_oracle() -> Vec<f32> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.trim().parse::<f32>().expect("a number of the oracle"))
        .collect()
}

/// Runs `f` on the `main.fab` case `CASE` lowers to: the validated MIR, its
/// interner, the device program's kernel unit and its emission, in the
/// product's own order.
fn with_copy_kernel<R>(
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
    ) -> R,
) -> R {
    let source = kernel_and_fixture_body(CASE);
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
    let lowers_copy = lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| {
            function.id == device.kernels[0].function
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "copy")
        });
    assert!(lowers_copy, "the one kernel the package lowers is `copy`");
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
    )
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

/// The cells of the buffer `dst`, each an `f32` cell.
fn read_dst(memory: &Memory) -> Vec<f32> {
    (0..N)
        .map(
            |index| match memory.buffer("b1").unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("dst[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// The kernel plans as a lane grid over its one axis: no thread group, no
/// workgroup fold.
#[test]
fn the_copy_kernel_plans_as_a_lane_grid() {
    with_copy_kernel(|_, _, _, kernel, _| {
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
            "`copy` plans as a lane grid over one axis: {:?}",
            kernel.plan
        );
    });
}

/// `copy` run in the KIR oracle as `target` launches it over the case's own
/// source: the cells it wrote to `dst`. A refusal at the default tier, a
/// fault or a failed launch panics.
fn copy_writes(target: &radix_kir::Target, source: &[f32]) -> Vec<f32> {
    use radix_kir::Determinism;

    with_copy_kernel(|validated, _, metadata, kernel, emission| {
        let shape = vec![N as u64];
        let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
            kernel,
            &[shape.clone(), shape],
        )
        .unwrap_or_else(|error| panic!("{}: `copy` launches: {error:?}", target.id));
        let lanes = u64::from(geometry.grid[0]) * u64::from(geometry.block[0]);
        assert!(
            lanes >= N as u64,
            "{}: the lane grid covers every element, {lanes} lanes",
            target.id
        );
        let programs = radix_kir_lower::profile::lower_kernel(
            validated,
            metadata,
            kernel,
            emission,
            target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: `copy` lowers: {error:?}", target.id));
        assert_eq!(programs.len(), 1, "{}: one launch class", target.id);
        let mut memory = Memory::new()
            .with_buffer("b0", f32_buffer(source))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, N))
            .with_extent("b0", 0, N as u64)
            .with_extent("b1", 0, N as u64);
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| panic!("{}: the oracle runs the kernel: {error:?}", target.id));
        assert_eq!(run.fault, None, "{}: the kernel does not fault", target.id);
        read_dst(&memory)
    })
}

/// The lane kernel, run as each target launches it over the case's own
/// source, writes the case's `+++ text stdout` oracle: a cell-for-cell copy,
/// so each cell encodes its own index and a shifted or strided copy cannot
/// match; the first and last cells, the sum and the count of differing cells
/// are the oracle's lines. The KIR oracle is the in-lane stand-in for the
/// device; the device runs stay with the hardware hosts.
#[test]
fn the_copy_kernel_writes_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    assert_eq!(oracle.len(), 5, "the oracle's five lines");
    assert_eq!(
        oracle[0].to_bits(),
        8.0f32.to_bits(),
        "the oracle is the case run with `-- 8`"
    );
    let source = (0..N).map(source_cell).collect::<Vec<f32>>();
    let cells = source.len();

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let written = copy_writes(&target, &source);
        assert_eq!(written.len(), cells, "{}: one cell per element", target.id);
        let differing = (0..cells)
            .filter(|&index| written[index].to_bits() != source[index].to_bits())
            .count();
        assert_eq!(
            differing as f32, oracle[4],
            "{}: `bad`, the cells of `dst` that differ from `src`",
            target.id
        );
        let sum: f32 = written.iter().sum();
        for (line, value) in [(1, written[0]), (2, written[cells - 1]), (3, sum)] {
            assert_eq!(
                value.to_bits(),
                oracle[line].to_bits(),
                "{}: oracle line {}: wrote {}",
                target.id,
                line + 1,
                value
            );
        }
    }
}
