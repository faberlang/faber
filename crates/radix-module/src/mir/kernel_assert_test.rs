#![cfg(feature = "private-tests")]
//! Top-of-kernel `assert` checks in the device body lower through KIR.
//!
//! The MIR lowering keeps the extracted top-of-kernel checks in the device
//! body (a device caller inlines them into its own lane), so the KIR lane
//! lowering must take the `Assert` runtime call rather than refusing it, and
//! the host prelaunch companion seeds the predicate the device copy rechecks.
//! The dispatch route is the one the package device takes: emission, fault
//! slots from the reflection, and `lower_lane_kernel_with_prelaunch`.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::{CheckedSiteKind, MirKernelReflection, checked_site_text, checked_sites};

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "kernel-assert.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

const GUARDED: &str = r#"
@ kernel
@ public
fn bounded<size H>(tensor<f32, [H]> src, mut tensor<f32, [H]> out) → void {
    assert H ∈ 1 … 4096 panic "bad-h-bound"

    for from src at [h] thread lane let v {
        out[[h]] ← v + 1.0
    }
}

main {
    let size N ← 4
    mut tensor<f32, [size N]> src ← tf32[size N] {}
    src[[0]] ← 1.5
    mut tensor<f32, [size N]> out ← tf32[size N] {}
    bounded(src, mut out)
    print out[[0]]
}
"#;

#[test]
fn a_top_of_kernel_assert_stays_in_the_device_body_and_lowers_through_kir() {
    let unit = analyze(GUARDED);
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
        .find(|(_, unit)| matches!(unit.plan, radix_kir_lower::CollectionKernelPlan::LaneGrid { .. }))
        .expect("the guarded kernel is a lane grid");
    let emission = &emissions[position];
    let context = lowered.validated.validation();
    let types = context.types.as_table();
    let interner = &lowered.interner;

    // The device body keeps the check, and it is a fault-record site carrying
    // the panic message.
    let sites = checked_sites(&emission.function, types);
    let [site] = sites.as_slice() else {
        panic!("the assert is the one checked site: {sites:?}");
    };
    assert_eq!(site.kind, CheckedSiteKind::Assert, "{sites:?}");
    assert_eq!(
        checked_site_text(&emission.function, *site, types, Some(interner)),
        "bad-h-bound"
    );

    // The prelaunch companion exists and carries the same check.
    let metadata = lowered
        .device_function_metadata
        .get(&kernel_unit.function)
        .expect("the kernel has device metadata");
    let prelaunch_id = metadata
        .prelaunch
        .expect("the kernel has a prelaunch companion");
    let prelaunch = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == prelaunch_id)
        .expect("the prelaunch companion is in the program");

    // The fault-record slots the dispatch route reflects: the recoverable
    // throws and the checked sites, in `checked_sites` order.
    let mut reflection = MirKernelReflection::from_signature(kernel_unit.entry.as_str(), &emission.signature, context)
        .expect("the emission signature reflects");
    let seeded = reflection.fault_sites.clone();
    reflection.apply_fault_sites(&emission.function, context);
    assert_ne!(reflection.fault_sites, seeded, "the body enriches the record");
    let checked = checked_sites(&emission.function, types).len();
    let d64 = usize::from(radix_mir::d64_fault_site(&emission.function, context));
    let first_checked = reflection
        .fault_sites
        .len()
        .checked_sub(checked + d64)
        .expect("the record covers the checked sites");
    let checked_slots: Vec<u32> = (first_checked..first_checked + checked)
        .map(|slot| u32::try_from(slot).expect("the slot fits"))
        .collect();
    let recoverable: Vec<(u32, String)> = reflection
        .fault_sites
        .iter()
        .filter(|site| site.kind == radix_mir::MirFaultKind::Recoverable)
        .map(|site| (site.id, site.text.clone()))
        .collect();
    assert_eq!(checked_slots.len(), 1, "{checked_slots:?}");

    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        group_outer_axes: None,
        ..
    } = &kernel_unit.plan
    else {
        unreachable!("the unit was found by its LaneGrid plan");
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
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
    };
    // The defect this pins: the device body keeps the top-of-kernel assert,
    // and the lane lowering refused it as "the runtime call Assert".
    let program = radix_kir_lower::lane::lower_lane_kernel_with_prelaunch(
        &kernel,
        Some(prelaunch),
        &radix_kir::Target::cranelift(),
        metadata.tier,
        radix_kir::Determinism::Bounded,
    )
    .expect("the guarded lane kernel lowers through KIR");
    let stage = program.stages[0].kernel().expect("a lane stage");
    assert!(!stage.assumptions.is_empty(), "the prelaunch seeds the assert's predicate");
    // The seeded predicate proves the device copy of the check, so no lane
    // carries a fault for it: the assert's site never appears in the body. (A
    // bounds check of an unproven read is the printer's own and may remain.)
    let body = format!("{:?}", stage.body);
    assert!(
        !body.contains(&format!("code: {}", checked_slots[0])),
        "the assert's fault site is pruned: {body:#?}"
    );
    assert!(body.contains("Store"), "{body:#?}");
}

fn faber_section(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .expect("a corpus case has a faber section")
        .1
}

const WIDE_CARRIER: &str = include_str!(
    "../../../../corpus/behavior/kernel-requirements/top-of-kernel-assert-eliminates-wide-carrier/main.fab"
);
const EMPTY_LAUNCH: &str = include_str!(
    "../../../../corpus/behavior/kernel-requirements/top-of-kernel-assert-rejects-empty-launch-on-host/main.fab"
);
const REQUIRE_EMPTY_LAUNCH: &str = include_str!(
    "../../../../corpus/behavior/kernel-requirements/top-of-kernel-require-rejects-empty-launch-on-host/main.fab"
);

/// Lower the one lane-grid kernel in `source` exactly as the device session
/// does: the emission's reflected fault slots feed the KIR lane lowering with
/// the host prelaunch companion.
fn lower_lane_route(source: &str) -> (radix_kir::Program, Vec<u32>) {
    let unit = analyze(source);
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
        .find(|(_, unit)| matches!(unit.plan, radix_kir_lower::CollectionKernelPlan::LaneGrid { .. }))
        .expect("the kernel is a lane grid");
    let emission = &emissions[position];
    let context = lowered.validated.validation();
    let types = context.types.as_table();
    let metadata = lowered
        .device_function_metadata
        .get(&kernel_unit.function)
        .expect("the kernel has device metadata");
    let prelaunch_id = metadata
        .prelaunch
        .expect("the kernel has a prelaunch companion");
    let prelaunch = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == prelaunch_id)
        .expect("the prelaunch companion is in the program");

    let mut reflection = MirKernelReflection::from_signature(kernel_unit.entry.as_str(), &emission.signature, context)
        .expect("the emission signature reflects");
    let seeded = reflection.fault_sites.clone();
    reflection.apply_fault_sites(&emission.function, context);
    assert_ne!(reflection.fault_sites, seeded, "the body enriches the record");
    let checked = checked_sites(&emission.function, types).len();
    let d64 = usize::from(radix_mir::d64_fault_site(&emission.function, context));
    let first_checked = reflection
        .fault_sites
        .len()
        .checked_sub(checked + d64)
        .expect("the record covers the checked sites");
    let checked_slots: Vec<u32> = (first_checked..first_checked + checked)
        .map(|slot| u32::try_from(slot).expect("the slot fits"))
        .collect();
    let recoverable: Vec<(u32, String)> = reflection
        .fault_sites
        .iter()
        .filter(|site| site.kind == radix_mir::MirFaultKind::Recoverable)
        .map(|site| (site.id, site.text.clone()))
        .collect();

    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        group_outer_axes: None,
        ..
    } = &kernel_unit.plan
    else {
        unreachable!("the unit was found by its LaneGrid plan");
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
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
    };
    let program = radix_kir_lower::lane::lower_lane_kernel_with_prelaunch(
        &kernel,
        Some(prelaunch),
        &radix_kir::Target::cranelift(),
        metadata.tier,
        radix_kir::Determinism::Bounded,
    )
    .expect("the lane kernel lowers through KIR");
    (program, checked_slots)
}

#[test]
fn the_empty_launch_assert_kernel_lowers_to_its_host_prelaunch_check() {
    let (program, checked_slots) = lower_lane_route(faber_section(EMPTY_LAUNCH));
    let stage = program.stages[0].kernel().expect("a lane stage");
    assert!(!stage.assumptions.is_empty(), "the prelaunch seeds the assert's predicate");
    let body = format!("{:?}", stage.body);
    assert!(
        !body.contains(&format!("code: {}", checked_slots[0])),
        "the assert's fault site is pruned: {body:#?}"
    );
}

/// Every conditional in `block`, at any depth, must be a fail-closed check or
/// a structural branch, never a lane guard: a fault check (its whole
/// then-branch records a fault), the lane-range exit (`Return`), or a counted
/// loop's condition (`Break` when the counter is exhausted). A user
/// `if <bound> { body }` with no `else` matches none of the three, so it fails
/// the test even though its output could still be right.
fn every_conditional_is_a_check(block: &radix_kir::Block) -> bool {
    block.iter().all(|stmt| match stmt {
        radix_kir::Stmt::If { then_block, else_block, .. } => {
            let fault_check = !then_block.is_empty()
                && then_block
                    .iter()
                    .all(|stmt| matches!(stmt, radix_kir::Stmt::Fault(_)));
            let lane_exit = then_block.as_slice() == [radix_kir::Stmt::Return];
            let loop_cond = else_block.as_slice() == [radix_kir::Stmt::Break];
            (fault_check || lane_exit || loop_cond)
                && every_conditional_is_a_check(then_block)
                && every_conditional_is_a_check(else_block)
        }
        radix_kir::Stmt::For { body, .. } | radix_kir::Stmt::Loop { body } => every_conditional_is_a_check(body),
        _ => true,
    })
}

#[test]
fn the_bounded_stride_kernel_lowers_without_a_wide_carrier_or_lane_guard() {
    let (program, checked_slots) = lower_lane_route(faber_section(WIDE_CARRIER));
    let stage = program.stages[0].kernel().expect("a lane stage");
    assert!(
        !stage.assumptions.is_empty(),
        "the prelaunch seeds the assert and require predicates"
    );
    let capabilities = radix_kir::capability::required(&program);
    assert!(
        !capabilities.iter().any(|requirement| matches!(
            requirement.feature,
            radix_kir::capability::Feature::WideIntegerCarrier | radix_kir::capability::Feature::WideUnsignedCarrier
        )),
        "the seeded facts remove the wide carrier: {capabilities:?}"
    );
    let body = format!("{:?}", stage.body);
    for slot in checked_slots {
        assert!(
            !body.contains(&format!("code: {slot}")),
            "the checks' fault sites are pruned: {body:#?}"
        );
    }
    assert!(!body.contains("Arith(And"), "no per-lane `and` mask remains: {body:#?}");
    assert!(
        every_conditional_is_a_check(&stage.body),
        "no per-lane conditional guard remains, only fault checks and loop branches: {body:#?}"
    );
    assert!(body.contains("Store"), "{body:#?}");
}

#[test]
fn the_empty_launch_require_kernel_lowers_to_its_host_prelaunch_check() {
    let (program, _) = lower_lane_route(faber_section(REQUIRE_EMPTY_LAUNCH));
    let stage = program.stages[0].kernel().expect("a lane stage");
    assert!(!stage.assumptions.is_empty(), "the prelaunch seeds the require's predicate");
    // A recoverable fault is a reflected throw site; a fatal fault is either
    // the lane bounds check or an arithmetic trap. The require's throw is the
    // former, and the prelaunch predicate prunes it, while the read's own
    // bounds check (a fatal fault) may remain.
    assert!(!stage.reports_site(), "the require's throw is pruned: {:#?}", stage.body);
    let body = format!("{:?}", stage.body);
    assert!(body.contains("Store"), "{body:#?}");
}
