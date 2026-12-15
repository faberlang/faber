//! A launched whole-grid reduction and a device call to the same kernel body.
//!
//! One definition has two uses: `main` launches a public kernel whose returned
//! ungrouped `thread lane` reduction is the grid, while another kernel calls the
//! same definition inside its own invocation. The call site must use the second,
//! sequential lowering instead of composing the launch grid into the caller's lane
//! (`nucleum_lane_fragment_clash`).

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{
    KernelLowering, LoweredMirUnit, MirError, MirFilumForm, MirFunction, MirFunctionOrigin, MirIntrinsic,
    MirLoweringOptions, MirParamMode, MirStatementKind, lower_analyzed_unit,
};
use crate::program::analyze_prepared_program_name;
use radix_lexer::Interner;

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "kernel-call-body.fab",
        &english(source),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

fn inspect<R>(source: &str, f: impl FnOnce(&LoweredMirUnit<'_>) -> R) -> Result<R, Vec<MirError>> {
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    )?;
    Ok(f(&lowered))
}

fn named<'a>(functions: &'a [MirFunction], interner: &Interner, name: &str) -> Vec<&'a MirFunction> {
    functions
        .iter()
        .filter(|function| {
            function
                .name
                .is_some_and(|symbol| interner.resolve(symbol) == name)
        })
        .collect()
}

fn lane_params(function: &MirFunction) -> usize {
    function
        .params
        .iter()
        .filter(|param| matches!(param.mode, MirParamMode::Lane | MirParamMode::LaneInherited))
        .count()
}

fn has_grid_reduction(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::ThreadReduce(op) if op.form == MirFilumForm::Grid)
            )
        })
}

const PUBLIC_PEAK_LAUNCHED_AND_CALLED_WITHOUT_A_LANE: &str = r#"
@ kernel
@ public
fn peak(tf32[4] a, f32 floor) → f32 {
    return reduce via max from a at [i] thread lane let s { return s } coalesce floor
}
@ kernel
@ public
fn relay(tf32[4] a, mut tf32[4] out) → void {
    out[[0]] ← peak(a, 0.0)
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    print peak(a, 0.0)
    mut tf32[4] out ← tf32[4] {}
    relay(a, mut out)
    print out[[0]]
}
"#;

#[test]
fn a_launched_grid_reduction_keeps_its_grid_while_its_device_caller_stays_lane_free() {
    inspect(PUBLIC_PEAK_LAUNCHED_AND_CALLED_WITHOUT_A_LANE, |lowered| {
        let functions = &lowered.validated.program().functions;
        let peaks = named(functions, &lowered.interner, "peak");
        let launches: Vec<_> = peaks
            .iter()
            .copied()
            .filter(|function| function.source.is_some())
            .collect();
        assert_eq!(launches.len(), 1, "one source launch body: {peaks:#?}");
        assert!(
            has_grid_reduction(launches[0]),
            "the launch body keeps the grid node: {launches:#?}"
        );

        let relays = named(functions, &lowered.interner, "relay");
        assert_eq!(relays.len(), 1, "one source caller: {relays:#?}");
        assert_eq!(lane_params(relays[0]), 0, "the call body adds no lane parameter to its caller");

        assert!(
            functions.iter().any(|function| {
                lowered
                    .device_function_metadata
                    .get(&function.id)
                    .is_some_and(|row| row.origin == MirFunctionOrigin::KernelCallBody)
            }),
            "the caller's second lowering is present"
        );
    })
    .unwrap_or_else(|errors| panic!("launch and device call must compose: {errors:?}"));
}

const PUBLIC_PEAK_CALLED_FROM_A_LANE: &str = r#"
@ kernel
@ public
fn peak(tf32[4] a, f32 floor) → f32 {
    return reduce via max from a at [i] thread lane let s { return s } coalesce floor
}
@ kernel
@ public
fn lane_relay(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let s {
        out[[i]] ← peak(a, 0.0)
    }
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    print peak(a, 0.0)
    mut tf32[4] out ← tf32[4] {}
    lane_relay(a, mut out)
    print out[[0]]
}
"#;

#[test]
fn a_public_grid_reduction_called_from_a_lane_does_not_clash() {
    inspect(PUBLIC_PEAK_CALLED_FROM_A_LANE, |lowered| {
        let relays = named(&lowered.validated.program().functions, &lowered.interner, "lane_relay");
        assert_eq!(relays.len(), 1, "one source lane caller: {relays:#?}");
        assert_eq!(lane_params(relays[0]), 1, "the caller keeps only its own lane parameter");
    })
    .unwrap_or_else(|errors| {
        assert!(
            !errors
                .iter()
                .any(|error| error.issue == "nucleum_lane_fragment_clash"),
            "the device call must use the sequential call body, not the launch grid: {errors:?}"
        );
        panic!("the public callee must compose into a lane caller: {errors:?}")
    });
}

const PRIVATE_PEAK_CALLED_FROM_A_LANE: &str = r#"
@ kernel
fn peak(tf32[4] a, f32 floor) → f32 {
    return reduce via max from a at [i] thread lane let s { return s } coalesce floor
}
@ kernel
@ public
fn lane_relay(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let s {
        out[[i]] ← peak(a, 0.0)
    }
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    mut tf32[4] out ← tf32[4] {}
    lane_relay(a, mut out)
    print out[[0]]
}
"#;

#[test]
fn a_private_reduction_helper_called_from_a_lane_does_not_clash() {
    inspect(PRIVATE_PEAK_CALLED_FROM_A_LANE, |lowered| {
        let relays = named(&lowered.validated.program().functions, &lowered.interner, "lane_relay");
        assert_eq!(relays.len(), 1, "one source lane caller: {relays:#?}");
        assert_eq!(lane_params(relays[0]), 1, "the caller keeps only its own lane parameter");
    })
    .unwrap_or_else(|errors| {
        assert!(
            !errors
                .iter()
                .any(|error| error.issue == "nucleum_lane_fragment_clash"),
            "a private helper already lowers as a call body: {errors:?}"
        );
        panic!("the private callee must compose into a lane caller: {errors:?}")
    });
}

const TWO_PUBLIC_REDUCTIONS_CALLED_WITHOUT_A_LANE: &str = r#"
@ kernel
@ public
fn peak(tf32[4] a, f32 floor) → f32 {
    return reduce via max from a at [i] thread lane let s { return s } coalesce floor
}
@ kernel
@ public
fn trough(tf32[4] a, f32 floor) → f32 {
    return reduce via min from a at [i] thread lane let s { return s } coalesce floor
}
@ kernel
@ public
fn both(tf32[4] a, mut tf32[4] out) → void {
    out[[0]] ← peak(a, 0.0)
    out[[1]] ← trough(a, 0.0)
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    print peak(a, 0.0)
    print trough(a, 0.0)
    mut tf32[4] out ← tf32[4] {}
    both(a, mut out)
    print out[[0]]
    print out[[1]]
}
"#;

#[test]
fn two_public_grid_reductions_called_by_one_kernel_do_not_clash() {
    inspect(TWO_PUBLIC_REDUCTIONS_CALLED_WITHOUT_A_LANE, |lowered| {
        let callers = named(&lowered.validated.program().functions, &lowered.interner, "both");
        assert_eq!(callers.len(), 1, "one source caller: {callers:#?}");
        assert_eq!(
            lane_params(callers[0]),
            0,
            "neither callee's grid lane is promoted into the caller"
        );
    })
    .unwrap_or_else(|errors| {
        assert!(
            !errors
                .iter()
                .any(|error| error.issue == "nucleum_lane_fragment_clash"),
            "both calls must use their sequential call bodies: {errors:?}"
        );
        panic!("two public reduction callees must compose: {errors:?}")
    });
}

const PUBLIC_SUM_CALLED_FROM_A_LANE: &str = r#"
@ kernel
@ public
fn total(tf32[4] a) → f32 {
    return reduce via sum from a at [i] thread lane let s { return s }
}
@ kernel
@ public
fn lane_relay(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let s {
        out[[i]] ← total(a)
    }
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    print total(a)
    mut tf32[4] out ← tf32[4] {}
    lane_relay(a, mut out)
    print out[[0]]
}
"#;

#[test]
fn a_public_sum_called_from_a_lane_is_a_value_or_a_named_refusal() {
    let unit = analyze(PUBLIC_SUM_CALLED_FROM_A_LANE);
    match lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    ) {
        Ok(_) => {}
        Err(errors) => {
            assert!(
                !errors
                    .iter()
                    .any(|error| error.issue == "nucleum_lane_fragment_clash"),
                "the sum call body must not be confused with its launch grid: {errors:?}"
            );
            assert!(
                errors.iter().all(|error| !error.issue.is_empty()),
                "every refusal carries a named issue: {errors:?}"
            );
        }
    }
}

#[test]
fn a_private_reduction_helper_keeps_the_role_of_a_call_body() {
    // The private helper is not a launch entry, so its only lowering is the call
    // body: it must not carry the launch-only grid form.
    let unit = analyze(PRIVATE_PEAK_CALLED_FROM_A_LANE);
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    )
    .unwrap_or_else(|errors| panic!("a private helper call must lower: {errors:?}"));
    let peaks = named(&lowered.validated.program().functions, &lowered.interner, "peak");
    assert!(
        peaks.iter().all(|function| !has_grid_reduction(function)),
        "a private helper has no launched grid: {peaks:#?}"
    );
    assert!(
        peaks.iter().all(|function| {
            lowered
                .device_function_metadata
                .get(&function.id)
                .is_none_or(|row| row.origin != MirFunctionOrigin::KernelCallBody)
        }),
        "a private helper needs no second call lowering: {peaks:#?}"
    );
}

const PUBLIC_OPTIONAL_REDUCTION_CALLED_FROM_A_LANE: &str = r#"
@ kernel
@ public
fn where_is_peak(tf32[4] a) → i32 ∪ none {
    return reduce via argmax from a at [i] thread lane let s { return s }
}
@ kernel
@ public
fn lane_relay(tf32[4] a, mut ti32[4] out) → void {
    for from a at [i] thread lane let s {
        out[[i]] ← where_is_peak(a) coalesce 0
    }
}
main {
    let tf32[4] a ← [3.0, 1.0, 4.0, 2.0] ↦ tf32[4]
    print where_is_peak(a)
    mut ti32[4] out ← ti32[4] {}
    lane_relay(a, mut out)
    print out[[0]]
}
"#;

/// A call body reads its source through a linear place projection, not the host
/// `TensorGet` index list: that is the form a device lane lowering takes.
#[test]
fn a_grid_reduction_call_body_reads_its_source_through_a_linear_place() {
    use radix_mir::{MirCollectionOp, MirOperand, MirProjection, MirValueKind};
    inspect(PUBLIC_PEAK_LAUNCHED_AND_CALLED_WITHOUT_A_LANE, |lowered| {
        let functions = &lowered.validated.program().functions;
        let call_bodies: Vec<_> = functions
            .iter()
            .filter(|function| {
                lowered
                    .device_function_metadata
                    .get(&function.id)
                    .is_some_and(|row| row.origin == MirFunctionOrigin::KernelCallBody)
            })
            .collect();
        assert_eq!(call_bodies.len(), 1, "one call body: {call_bodies:#?}");
        let body = call_bodies[0];
        let collection_read = body
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(
                            &call.intrinsic,
                            MirIntrinsic::Collection(MirCollectionOp::TensorGet | MirCollectionOp::TensorSet)
                        )
                )
            });
        assert!(
            !collection_read,
            "a device call body must not use the host index list: {body:#?}"
        );
        let indexed_read = body
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            MirValueKind::Operand(MirOperand::Place(place))
                                if place.projections.iter().any(|projection| matches!(
                                    projection,
                                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                                ))
                        )
                )
            });
        assert!(indexed_read, "the call body reads the source by index: {body:#?}");
    })
    .unwrap_or_else(|errors| panic!("the call body must lower: {errors:?}"));
}

/// An optional result has no one-cell grid form, so the launch keeps the sequential body
/// and a device caller composes it without sharing or clashing lanes.
#[test]
fn an_optional_reduction_keeps_the_sequential_body_for_both_uses() {
    let unit = analyze(PUBLIC_OPTIONAL_REDUCTION_CALLED_FROM_A_LANE);
    match lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    ) {
        Ok(lowered) => {
            let peaks = named(&lowered.validated.program().functions, &lowered.interner, "where_is_peak");
            assert!(
                peaks.iter().all(|function| !has_grid_reduction(function)),
                "an optional result never takes the grid form: {peaks:#?}"
            );
            let relays = named(&lowered.validated.program().functions, &lowered.interner, "lane_relay");
            assert_eq!(relays.len(), 1, "one source lane caller: {relays:#?}");
            assert_eq!(lane_params(relays[0]), 1, "the caller keeps only its own lane parameter");
        }
        Err(errors) => {
            assert!(
                !errors
                    .iter()
                    .any(|error| error.issue == "nucleum_lane_fragment_clash"),
                "the optional call body must not be confused with a launch grid: {errors:?}"
            );
            assert!(
                errors.iter().all(|error| !error.issue.is_empty()),
                "every refusal carries a named issue: {errors:?}"
            );
        }
    }
}
