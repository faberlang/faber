#![cfg(feature = "private-tests")]
//! Real-pipeline regression for the `indexed-tensor/axis-one-*` corpus cases.
//!
//! The six cases pin the `gather(axis, ids)` / `scatter(axis, ids, updates)`
//! MIR operand order against `validate_tensor_indexed`: the pipeline must
//! hand the validator `[source, ids, axis]` (scatter: `[source, ids, updates,
//! axis, policy]`), never the swapped `[source, axis, ids]` layout whose dual
//! E0470 ("tensor indexed ids is not a tensor<i32 | u32, [n]>" plus "tensor
//! indexed axis must be a nonnegative int constant") rejected the cases at
//! MIR validation.
//!
//! The proof drives the checked-in corpus sources through the module driver's
//! own MIR route: semantic analysis, the AIR backward bundle (bridge-produced
//! forward bodies for the indexed-scatter functions, generated companions for
//! the VJP cases), the HIR-to-MIR lowering that carries a gather-only forward
//! function, companion installation, and MIR validation.

use crate::driver::{AnalyzeRequest, DeviceMode, analyze_source};

const AXIS_ONE_CASES: &[(&str, &str)] = &[
    (
        "axis-one-bounds-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-bounds-clif/main.fab"),
    ),
    (
        "axis-one-bounds-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-bounds-interpreter/main.fab"),
    ),
    (
        "axis-one-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-clif/main.fab"),
    ),
    (
        "axis-one-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-interpreter/main.fab"),
    ),
    (
        "axis-one-vjp-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-vjp-clif/main.fab"),
    ),
    (
        "axis-one-vjp-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-vjp-interpreter/main.fab"),
    ),
];

/// The `+++ faber` body of a corpus case, without frontmatter or expectation
/// sections.
fn case_body(case: &str) -> &str {
    let body = case
        .split_once("+++ faber\n")
        .expect("case has a faber section")
        .1;
    body.split_once("\n+++ ").map_or(body, |(body, _)| body)
}

fn en_locale_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("en locale pack")
}

/// Every `axis-one-*` case lowers through the driver's MIR route to validated
/// MIR, and every indexed gather in it carries `[source, ids, axis]`: the ids
/// operand stays at `args[1]` and the axis `1` constant is trailing.
#[test]
fn axis_one_corpus_cases_clear_mir_validation() {
    use crate::mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind};

    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(en_locale_pack()),
    );
    for (name, case) in AXIS_ONE_CASES {
        let mut analysis = analyze_source(&session, "axis_one.fab", case_body(case), AnalyzeRequest::default())
            .unwrap_or_else(|diagnostics| {
                panic!(
                    "{name}: analysis failed: {:?}",
                    diagnostics
                        .iter()
                        .filter(|diagnostic| diagnostic.severity == crate::diagnostics::Severity::Error)
                        .collect::<Vec<_>>()
                )
            });
        super::prepare_mir_lowering_interner(&mut analysis);
        let lowered = super::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
            .unwrap_or_else(|error| panic!("{name}: MIR lowering or validation failed: {}", error.message));

        let mut gathers = 0_usize;
        for call in lowered
            .validated
            .program()
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call),
                _ => None,
            })
        {
            match call.intrinsic {
                MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather) => {
                    gathers += 1;
                    assert_eq!(call.args.len(), 3, "{name}: gather layout is [source, ids, axis]");
                    assert!(
                        !matches!(call.args[1], MirOperand::Constant(_)),
                        "{name}: ids must stay at args[1], not the axis constant: {:?}",
                        call.args
                    );
                    assert_eq!(
                        call.args[2],
                        MirOperand::Constant(MirConstant::Int(1)),
                        "{name}: axis 1 must be the trailing constant"
                    );
                }
                MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) => {
                    assert_eq!(
                        call.args.len(),
                        5,
                        "{name}: scatter layout is [source, ids, updates, axis, policy]"
                    );
                    assert!(
                        !matches!(call.args[1], MirOperand::Constant(_)),
                        "{name}: ids must stay at args[1]: {:?}",
                        call.args
                    );
                    assert!(
                        matches!(call.args[3], MirOperand::Constant(MirConstant::Int(1))),
                        "{name}: axis 1 must precede the policy constant: {:?}",
                        call.args
                    );
                }
                _ => {}
            }
        }
        assert!(gathers > 0, "{name}: the case gathers on axis one");
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn axis_one_corpus_cases_execute_on_clif() {
    use faber_cli::package::{CaseDeviceSession, run_test_case};

    const CHILD_CASE: &str = "FABER_AXIS_ONE_CASE";
    const START: &str = "axis-one JIT entry\n";
    const BOUNDS_TRAP: &str = "tensor gather id 3 is out of range for table rows 3";
    // Keep the signed-ids VJP probe in addition to the six checked-in cases.
    let signed_vjp = AXIS_ONE_CASES[4]
        .1
        .replace("tensor<u32, [3]>", "tensor<i32, [3]>");
    let mut cases = AXIS_ONE_CASES
        .iter()
        .copied()
        .chain([("axis-one-vjp-signed", signed_vjp.as_str())]);

    if let Ok(child) = std::env::var(CHILD_CASE) {
        let (name, case) = cases
            .find(|(name, _)| *name == child)
            .expect("known axis-one case");
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_resolved_locale_pack(en_locale_pack()),
        );
        let mut analysis = analyze_source(&session, "axis_one.fab", case_body(case), AnalyzeRequest::default())
            .unwrap_or_else(|diagnostics| panic!("{name}: analysis failed: {diagnostics:?}"));
        super::prepare_mir_lowering_interner(&mut analysis);
        let lowered = super::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
            .unwrap_or_else(|error| panic!("{name}: MIR lowering or validation failed: {}", error.message));
        let names = radix_mir::names::MirNames::new(
            lowered.validated.program(),
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        let entry = names.explicit_entry_function().expect("corpus main").id;
        print!("{START}");
        // This production route links the host tensor bridge and exits the process, including on traps.
        #[allow(unreachable_code)] // The empty match eliminates the Infallible return value.
        match run_test_case(&lowered.validated, &lowered.interner, entry, &CaseDeviceSession::Absent) {}
    }

    for (name, case) in cases {
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["axis_one_corpus_cases_execute_on_clif", "--nocapture"])
            .env(CHILD_CASE, name)
            .output()
            .expect("spawn axis-one case");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, stdout) = stdout
            .split_once(START)
            .unwrap_or_else(|| panic!("{name}: did not reach JIT entry: {stderr}"));
        if let Some((_, expected)) = case.split_once("+++ text stdout\n") {
            assert!(output.status.success(), "{name}: {stderr}");
            assert_eq!(stdout, expected, "{name}: stdout");
        } else {
            assert_eq!(output.status.code(), Some(70), "{name}: {stderr}");
            assert!(stderr.contains(BOUNDS_TRAP), "{name}: {stderr}");
            assert!(stdout.is_empty(), "{name}: printed before trapping: {stdout}");
        }
    }
}

#[test]
fn axis_one_device_corpus_builds_primal_and_vjp_recipes() {
    use radix_kir_lower::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_kir_lower::kernel_plan::{CollectionKernelPlan, IndexedMode, ScatterPolicy};

    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(en_locale_pack()),
    );
    let case = include_str!("../../../../corpus/behavior/indexed-tensor/device-axis-one-clif/main.fab");
    let mut analysis = analyze_source(&session, "device_axis_one.fab", case_body(case), AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("indexed device case: {diagnostics:?}"));
    super::prepare_mir_lowering_interner(&mut analysis);
    let lowered = super::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
        .unwrap_or_else(|error| panic!("indexed device MIR: {}", error.message));
    let (program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions { split_recipes: true, ..Default::default() },
        None,
    )
    .unwrap_or_else(|error| panic!("indexed device program: {error:?}"));
    let mut gather = false;
    let mut overwrite = false;
    let mut product = false;
    let mut vjp_sum = false;
    for (unit, emission) in program.kernels.iter().zip(emissions) {
        if let CollectionKernelPlan::Indexed(plan) = &unit.plan {
            assert_eq!(plan.axis, 1);
            match plan.mode {
                IndexedMode::Gather => gather = true,
                IndexedMode::Scatter { policy: ScatterPolicy::Overwrite, .. } => overwrite = true,
                IndexedMode::Scatter { policy: ScatterPolicy::Sum, .. } => vjp_sum = true,
                IndexedMode::Scatter { policy: ScatterPolicy::Product, .. } => product = true,
                ref other => panic!("unexpected mode: {other:?}"),
            }
            let elems = unit
                .resources
                .iter()
                .map(|resource| {
                    let binding = resource.binding.binding;
                    (binding, if binding == 1 { plan.ids } else { plan.elem })
                })
                .collect();
            let target = radix_kir::Target::cranelift();
            let programs = radix_kir_lower::indexed::lower_kernel(
                &unit.entry,
                plan,
                &emission,
                &elems,
                &target,
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Deterministic,
            )
            .unwrap_or_else(|error| panic!("{}: {error:?}", unit.entry));
            radix_kir::validate(&programs[0], &target).expect("source case emits valid KIR");
        }
    }
    assert!(
        gather && overwrite && product && vjp_sum,
        "missing indexed recipes: {gather} {overwrite} {product} {vjp_sum}"
    );
}

#[path = "cross_entropy_integer_device_test.rs"]
mod cross_entropy_integer_device_test;
