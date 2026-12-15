#![cfg(feature = "private-tests")]
//! Source calls retain the routed device operation in direct MIR.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::{MirIntrinsic, MirStatementKind};

#[test]
fn routed_source_lowers_to_mir() {
    let case = include_str!("../../../../../corpus/behavior/routed-contraction/forward/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(source, "la", false, false, |validated, _| {
        let calls: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::RoutedContraction(_)) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].args.len(), 4);
        let function = validated.program().functions.iter().find(|f| f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::RoutedContraction(_))))).unwrap();
        let roles = handroll::FxHashMap::from_iter([(
            function.source.unwrap(),
            radix_mir::device::MirDeviceRole::Kernel,
        )]);
        let device = radix_mir::device::MirDeviceContext::from_hir_roles(roles);
        assert!(
            radix_mir::device::classify_device_safe_for_target_entry(validated, &device)
                .is_capable()
        );
    });
}
