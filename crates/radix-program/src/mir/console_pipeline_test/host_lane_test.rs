#![cfg(feature = "private-tests")]
//! Host lane extraction through the analyzed source pipeline.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

#[test]
fn host_lane_list_map_extracts_body_and_refused_loop_stays_sequential() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/list-map.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits extracted host lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some((launch, call)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 5, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        let expected = [
            vec![Ref, MutRef],
            vec![Ref, MutRef, Ref],
            vec![Ref, Ref, MutRef],
            vec![MutRef],
            vec![Ref, MutRef],
        ];
        assert_eq!(launches[2].0.min_parallel_lanes, 2);
        for ((launch, call), modes) in launches.iter().zip(expected) {
            assert_eq!(launch.captures, modes);
            assert_eq!(call.args.len(), modes.len() + 1);
            let function = program
                .functions
                .iter()
                .find(|f| f.id == launch.body)
                .unwrap();
            assert_eq!(function.params.len(), call.args.len());
            assert_eq!(function.params[0].mode, MirParamMode::Owned);
            for (param, mode) in function.params[1..].iter().zip(modes) {
                assert_eq!(param.mode, mode.parameter_mode());
            }
        }
        let dump = dump_program(program);
        assert!(
            dump.contains("runtime convert"),
            "refused arithmetic keeps ordinary lowering: {dump}"
        );
    });
}

#[test]
fn host_lane_tensor_map_extracts_and_refused_tensor_stays_sequential() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/tensor-map.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", true, true, |validated, interner| {
        radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("CLIF emits tensor host lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some((launch, call)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].0.captures, [Ref, MutRef]);
        let function = program
            .functions
            .iter()
            .find(|f| f.id == launches[0].0.body)
            .unwrap();
        assert_eq!(function.params.len(), 3);
        assert_eq!(function.params[1].mode, MirParamMode::Ref);
        assert_eq!(function.params[2].mode, MirParamMode::MutRef);
        let dump = dump_program(program);
        assert!(
            dump.contains("runtime collection tensor_get"),
            "refused f32 tensor remains sequential: {dump}"
        );
    });
}

#[test]
fn host_lane_indexed_reads_and_multiple_lane_stores() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/indexed-read.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner)
            .expect("CLIF emits indexed host lane reads");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 6, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, MutRef, Ref]);
        assert_eq!(launches[1].captures, [Ref, Ref, MutRef]);
        assert_eq!(launches[2].captures, [Ref, MutRef]);
        assert_eq!(launches[3].captures, [Ref, MutRef, Ref]);
        assert_eq!(launches[4].captures, [Ref, Ref, MutRef]);
        assert_eq!(launches[5].captures, [Ref, MutRef, Ref]);
    });
}

#[test]
fn host_lane_staged_scalar_and_broadcast_fallback() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/staged-scalar.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits staged host lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 3, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, Ref, MutRef]);
        assert_eq!(launches[1].captures, [Ref, Ref, MutRef]);
        assert_eq!(launches[2].captures, [Ref, Ref, Ref, MutRef]);
    });
}

#[test]
fn host_lane_direct_index_arithmetic_and_broadcast_fallback() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/direct-index.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner)
            .expect("CLIF emits direct indexed host lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, MutRef, Ref]);
    });
}

#[test]
fn host_lane_coordinate_value_with_indexed_read_and_broadcast_fallback() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/host-lane-launch/coordinate-value.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner)
            .expect("CLIF emits coordinate arithmetic lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, Ref, MutRef]);
    });
}

#[test]
fn host_lane_staged_mutation_and_broadcast_fallback() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/host-lane-launch/staged-mutation.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits staged mutation lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, Ref, MutRef]);
    });
}

#[test]
fn host_lane_computed_source_evaluates_once_before_launch() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/host-lane-launch/computed-source.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", true, true, |validated, interner| {
        radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("CLIF emits computed host lanes");
        let program = validated.program();
        let launches: Vec<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::HostLaneLaunch(launch) => Some(launch),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "{}", dump_program(program));
        use radix_mir::MirHostLaneCaptureMode::{MutRef, Ref};
        assert_eq!(launches[0].captures, [Ref, MutRef]);
        let dump = dump_program(program);
        assert_eq!(
            dump.matches("runtime collection tensor_slice_nd").count(),
            2,
            "{dump}"
        );
        assert!(
            dump.find("runtime collection tensor_slice_nd").unwrap()
                < dump.find("host_lane_launch").unwrap(),
            "{dump}"
        );
    });
}

#[test]
fn host_lane_list_slice_and_refused_neighbor() {
    let source =
        include_str!("../../../../../corpus/reference/concept/host-lane-launch/list-slice.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits list slice host lanes");
        let program = validated.program();
        let dump = dump_program(program);
        assert_eq!(dump.matches("host_lane_launch").count(), 2, "{dump}");
        assert_eq!(dump.matches(" = call def#").count(), 1, "{dump}");
        let call = dump.find(" = call def#").unwrap();
        let slice = dump.find("runtime collection index").unwrap();
        let launch = dump.find("host_lane_launch").unwrap();
        assert!(call < slice && slice < launch, "{dump}");
        assert!(dump.contains("captures=[Ref, MutRef]"), "{dump}");
        assert!(
            dump.contains("runtime convert"),
            "refused loop remains sequential: {dump}"
        );
    });
}
