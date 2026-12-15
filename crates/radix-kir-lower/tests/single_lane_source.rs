//! `corpus/device/c4-single-lane` from its corpus source through the
//! product's own pipeline (parse, source checking, MIR lowering, the device
//! program plan, the default-tier lowering of each GPU target) and the KIR
//! oracle: the in-lane stand-in for the device runs of an existing sequential
//! lane row. The `bump` kernel has no `thread lane` loop, so it plans as one
//! lane and its body is sequential: each pass sees the writes of the earlier
//! passes, and its `mut` tensor carries from one call into the next. Lowered
//! as `metal` and as `nvptx-sm80` launch it and run it as that target in the
//! KIR oracle, called twice as `main` calls it, it writes the case's
//! `+++ text stdout` oracle cell for cell without a fault. The device runs
//! stay with the hardware hosts.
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

const CASE: &str = include_str!("../../../corpus/device/c4-single-lane/src/main.fab");

/// The tensor `main` hands to `bump`: `t[i] ← (i + 1)`, eight cells.
const INITIAL: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

/// The scale `main` passes on each of its two `bump` calls, in call order.
const SCALES: [f32; 2] = [0.5, 2.0];

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    main_without_prints::body(case)
}

/// The case's `+++ text stdout` oracle: the eight cells of `t` after the two
/// `bump` calls, one cell per line, as the case spells them.
fn stdout_oracle() -> Vec<f32> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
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
fn with_bump_kernel<R>(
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
        "the package lowers its one sequential kernel: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    let lowers_bump = lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| {
            function.id == device.kernels[0].function
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "bump")
        });
    assert!(lowers_bump, "the one kernel the package lowers is `bump`");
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

/// The eight cells of the buffer `t`, each an `f32` cell.
fn read_t(memory: &Memory) -> Vec<f32> {
    (0..INITIAL.len())
        .map(
            |index| match memory.buffer("b1").unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("t[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// The kernel plans as one lane: no thread group, no lane grid, no
/// workgroup fold; the body is sequential.
#[test]
fn the_bump_kernel_plans_as_one_lane() {
    with_bump_kernel(|_, _, _, kernel, _| {
        assert!(
            matches!(&kernel.plan, CollectionKernelPlan::SingleLane),
            "`bump` plans as one lane: {:?}",
            kernel.plan
        );
    });
}

/// `bump` called once over `t`, in the KIR oracle as `target` launches it
/// with the scale `scale`: the eight cells it leaves in `t`. A refusal at the
/// default tier, a fault or a failed launch panics.
fn bump_once(target: &radix_kir::Target, scale: f32, t: &[f32]) -> Vec<f32> {
    use radix_kir::Determinism;

    with_bump_kernel(|validated, _, metadata, kernel, emission| {
        // One shape per resource in parameter order: the scalar `scale`
        // (rank 0), then the eight cells of `t`.
        let shapes = vec![vec![], vec![t.len() as u64]];
        let geometry =
            radix_kir_lower::device_program::launch_geometry::geometry_for_call(kernel, &shapes)
                .unwrap_or_else(|error| panic!("{}: `bump` launches: {error:?}", target.id));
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
        .unwrap_or_else(|error| panic!("{}: `bump` lowers: {error:?}", target.id));
        assert_eq!(programs.len(), 1, "{}: one launch class", target.id);
        let mut memory = Memory::new()
            .with_scalar("b0", Value::F32(scale))
            .with_buffer("b1", f32_buffer(t))
            .with_extent("b1", 0, t.len() as u64);
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| panic!("{}: the oracle runs the kernel: {error:?}", target.id));
        assert_eq!(run.fault, None, "{}: the kernel does not fault", target.id);
        read_t(&memory)
    })
}

/// The sequential kernel, run as each target launches it and called twice as
/// `main` calls it, writes the case's `+++ text stdout` oracle: the second
/// call reads what the first wrote, and inside each call every loop pass and
/// the branch read the writes of the passes before them. The KIR oracle is
/// the in-lane stand-in for the device; the device runs stay with the
/// hardware hosts.
#[test]
fn the_bump_kernel_writes_the_case_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    assert_eq!(oracle.len(), INITIAL.len(), "the oracle holds `t`");

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let mut t = INITIAL.to_vec();
        for scale in SCALES {
            t = bump_once(&target, scale, &t);
        }
        for index in 0..oracle.len() {
            assert_eq!(
                t[index].to_bits(),
                oracle[index].to_bits(),
                "{}: `t[{index}]`: wrote {}, the oracle holds {}",
                target.id,
                t[index],
                oracle[index]
            );
        }
    }
}

/// One `bump` call alone does not write the oracle: the case's oracle is the
/// tensor after the second call, which reads the first call's writes. The
/// first call leaves `t[0]` at `5.5` where the oracle holds `14.5`.
#[test]
fn one_bump_call_alone_does_not_write_the_case_oracle() {
    use radix_kir::Target;

    let oracle = stdout_oracle();
    let after_one_call = bump_once(&Target::metal(), SCALES[0], &INITIAL);
    assert_eq!(after_one_call[0].to_bits(), 5.5f32.to_bits());
    assert_ne!(
        after_one_call[0].to_bits(),
        oracle[0].to_bits(),
        "the oracle is the tensor after two calls"
    );
}
