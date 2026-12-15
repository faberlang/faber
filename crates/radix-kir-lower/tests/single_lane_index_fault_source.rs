//! `corpus/device/c4-single-lane-index-fault` from its corpus source through
//! the product's own pipeline (parse, source checking, MIR lowering, the
//! device program plan, the default-tier lowering of each GPU target) and the
//! KIR oracle: the in-lane stand-in for the device runs of the single-lane
//! index-fault row. `poke` has no `thread lane` loop, so it plans as one lane;
//! its loop reads `src[k + read]` and writes `dst[k + write]`, indexes the
//! compiler cannot prove in range. Lowered as `metal` and as `nvptx-sm80`
//! launch it and run it as that target in the KIR oracle: with the case's own
//! `-- 0 0 0` operands every access is in range, it does not fault and writes
//! the case's `+++ text stdout` oracle cell for cell; with a read or a write
//! one past the end the run faults on the device bounds check instead. The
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

const CASE: &str = include_str!("../../../corpus/device/c4-single-lane-index-fault/src/main.fab");

/// The source tensor `main` binds: `src[i] ← (i + 1)`, four cells.
const SOURCE: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

/// The `+++ faber` body of the case up to `poke`'s end, rewritten for the
/// single-module lowering harness, which has no Norma import resolver and no
/// CLI program: the import goes, and `main` binds the case's fixture and
/// calls `poke` with its uncaught mode's operands at the oracle's `0` and
/// `0`. The vector variant replaces the final constant with a vector lane.
fn kernel_and_fixture_body(case: &str, vector: bool) -> String {
    let body = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "");
    let body = if vector {
        assert!(body.contains("mut tensor<f32, [8]> dst) → void"));
        assert!(body.contains("dst[0] + 0.5"));
        body.replace(
            "mut tensor<f32, [8]> dst) → void",
            "mut tensor<f32, [8]> dst, vf32[3] rgb) → void",
        )
        .replace("dst[0] + 0.5", "dst[0] + rgb[1]")
    } else {
        body
    };
    let cli = body
        .find("@ cli \"c4-single-lane-index-fault\"")
        .unwrap_or_else(|| panic!("`main` is the `c4-single-lane-index-fault` command"));
    let fixture = format!(
        "{}main {{\n    let i32 read ← 0\n    let i32 write ← 0\n    mut tensor<f32, [4]> src ← tf32[4] {{}}\n\n    for exclusive 4 let i {{\n        src[i] ← (i + 1) ↦ f32\n    }}\n\n    mut tensor<f32, [8]> dst ← tf32[8] {{}}\n    let vf32[3] rgb ↤ [0.0, 0.5, 1.0]\n    poke(src, read ↦ i32, write ↦ i32, mut dst, rgb)\n}}\n",
        &body[..cli]
    );
    if vector {
        fixture
    } else {
        fixture
            .replace("    let vf32[3] rgb ↤ [0.0, 0.5, 1.0]\n", "")
            .replace(", mut dst, rgb)", ", mut dst)")
    }
}

/// The case's `+++ text stdout` oracle as the case runs with `-- 0 0 0`: the
/// eight cells of `dst`, one cell per line, then `done`.
fn stdout_oracle() -> Vec<f32> {
    let text = CASE.split_once("\n+++ text stdout\n").unwrap().1;
    let done = text
        .lines()
        .position(|line| line.trim() == "done")
        .unwrap_or_else(|| panic!("the oracle ends with `done`"));
    text.lines()
        .take(done)
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.trim()
                .parse::<f32>()
                .expect("an f32 cell of the oracle")
        })
        .collect()
}

/// Runs `f` on the `main.fab` case `CASE` lowers to: the validated MIR, its
/// interner, the device program's kernel unit and its emission, in the
/// product's own order.
fn with_poke_kernel<R>(
    vector: bool,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
    ) -> R,
) -> R {
    let source = kernel_and_fixture_body(CASE, vector);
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
        "the package lowers its one kernel: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    let lowers_poke = lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| {
            function.id == device.kernels[0].function
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "poke")
        });
    assert!(lowers_poke, "the one kernel the package lowers is `poke`");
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
            .write(index as i128, &Value::F32(*value), StorePolicy::Trapping)
            .expect("a cell of the fixture");
    }
    buffer
}

/// The eight cells of the buffer `dst`, each an `f32` cell.
fn read_dst(memory: &Memory) -> Vec<f32> {
    (0..8)
        .map(
            |index| match memory.buffer("b3").unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("dst[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// `poke` plans as one lane: no thread group, no lane grid, no workgroup
/// fold; its unproven indexes carry a device bounds compare.
#[test]
fn the_poke_kernel_plans_as_one_lane() {
    with_poke_kernel(false, |_, _, _, kernel, _| {
        assert!(
            matches!(&kernel.plan, CollectionKernelPlan::SingleLane),
            "`poke` plans as one lane: {:?}",
            kernel.plan
        );
    });
}

/// `poke` run in the KIR oracle as `target` launches it over the case's own
/// source with the operands `read` and `write`: its fault report, if the run
/// faulted, and the eight cells it left in `dst`. A refusal at the default
/// tier or a failed launch panics.
fn poke_runs(
    target: &radix_kir::Target,
    read: i32,
    write: i32,
    vector: bool,
) -> (Option<radix_kir_oracle::FaultReport>, Vec<f32>) {
    use radix_kir::Determinism;

    with_poke_kernel(vector, |validated, _, metadata, kernel, emission| {
        // One shape per resource in parameter order: the four cells of
        // `src`, the scalars `read` and `write` (rank 0), then the eight
        // cells of `dst`, optionally followed by the three vector components.
        let mut shapes = vec![vec![SOURCE.len() as u64], vec![], vec![], vec![8]];
        if vector {
            shapes.push(vec![3]);
        }
        let geometry =
            radix_kir_lower::device_program::launch_geometry::geometry_for_call(kernel, &shapes)
                .unwrap_or_else(|error| panic!("{}: `poke` launches: {error:?}", target.id));
        assert_eq!(
            (geometry.grid, geometry.block),
            ([1, 1, 1], [1, 1, 1]),
            "{}: one thread in one group",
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
        .unwrap_or_else(|error| panic!("{}: `poke` lowers: {error:?}", target.id));
        assert_eq!(programs.len(), 1, "{}: one launch class", target.id);
        let mut memory = Memory::new()
            .with_buffer("b0", f32_buffer(&SOURCE))
            .with_scalar("b1", Value::Int(i128::from(read)))
            .with_scalar("b2", Value::Int(i128::from(write)))
            .with_buffer("b3", Buffer::zeroed(ScalarType::F32, 8))
            .with_buffer("b4", f32_buffer(&[0.0, 0.5, 1.0]))
            .with_extent("b0", 0, SOURCE.len() as u64)
            .with_extent("b3", 0, 8);
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| panic!("{}: the oracle runs the kernel: {error:?}", target.id));
        (run.fault, read_dst(&memory))
    })
}

/// With the case's own `-- 0 0 0` operands, the kernel, run as each target
/// launches it, does not fault and writes the case's `+++ text stdout`
/// oracle: the four doubled-and-incremented cells, the first one raised by
/// half, then the four untouched cells. The KIR oracle is the in-lane
/// stand-in for the device; the device runs stay with the hardware hosts.
#[test]
fn in_range_poke_writes_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    assert_eq!(oracle.len(), 8, "the oracle holds the eight cells of `dst`");
    assert_eq!(
        oracle[0].to_bits(),
        3.5f32.to_bits(),
        "the first cell is raised by half"
    );
    assert_eq!(
        oracle[4].to_bits(),
        0.0f32.to_bits(),
        "the loop leaves four cells alone"
    );

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let (fault, dst) = poke_runs(&target, 0, 0, false);
        assert_eq!(fault, None, "{}: the kernel does not fault", target.id);
        for index in 0..oracle.len() {
            assert_eq!(
                dst[index].to_bits(),
                oracle[index].to_bits(),
                "{}: `dst[{index}]`: wrote {}, the oracle holds {}",
                target.id,
                dst[index],
                oracle[index]
            );
        }
    }
}

/// A read or a write one past the end of its tensor is caught by the device
/// bounds check: the run faults on its one lane, as the case documents for
/// `-- 1 0 0` and `-- 0 5 0`, on each target's GPU-shaped KIR.
#[test]
fn an_out_of_range_poke_faults_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    for target in [Target::metal(), Target::nvptx_sm80()] {
        for (read, write) in [(1, 0), (0, 5)] {
            let (fault, _) = poke_runs(&target, read, write, false);
            let fault = fault.unwrap_or_else(|| {
                panic!(
                    "{}: read {read}, write {write}: the kernel faults",
                    target.id
                )
            });
            assert_eq!(
                fault.lane, 0,
                "{}: the one lane is the faulting lane",
                target.id
            );
        }
    }
}

#[test]
fn vector_parameter_preserves_dynamic_tensor_bounds() {
    for target in [radix_kir::Target::metal(), radix_kir::Target::nvptx_sm80()] {
        let (fault, dst) = poke_runs(&target, 0, 0, true);
        assert_eq!(fault, None, "{}", target.id);
        assert_eq!(dst, stdout_oracle(), "{}", target.id);
        for (read, write) in [(1, 0), (0, 5)] {
            let (fault, _) = poke_runs(&target, read, write, true);
            assert_eq!(fault.expect("out-of-range tensor access faults").lane, 0);
        }
    }
}
