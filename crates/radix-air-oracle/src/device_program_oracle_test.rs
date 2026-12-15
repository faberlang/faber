use super::*;
use radix_kir_lower::kernel_plan::{
    AxisReductionPlan, CollectionKernelPlan, LayerNormalizationPlan, PlanEpsilon, RowOpDims,
    RowSoftmaxPlan, SsmConv1dPlan, SsmScanPlan,
};
use radix_mir::abi::{PackedStorageLayout, ReducedProjection};

#[test]
fn every_materialized_recipe_plan_has_an_oracle_classification() {
    let plans = [
        (
            CollectionKernelPlan::AxisReduction(AxisReductionPlan {
                op: radix_kir_lower::ReduceOp::Sum,
                axis: 1,
                projection: ReducedProjection {
                    axis_extent: 8,
                    inner_stride: 1,
                },
            }),
            ExpectedKernelPlan::Reduction,
        ),
        (
            CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
                dims: RowOpDims::Literal { rows: 1, width: 1 },
                axis: 1,
                batched: None,
            }),
            ExpectedKernelPlan::Elementwise,
        ),
        (
            CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
                dims: RowOpDims::Literal { rows: 1, width: 1 },
                axis: 1,
                epsilon: PlanEpsilon::Dynamic,
            }),
            ExpectedKernelPlan::Elementwise,
        ),
        (
            CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
                length: 8,
                channels: 4,
                kernel_width: 3,
                layout: PackedStorageLayout::F32,
            }),
            ExpectedKernelPlan::Elementwise,
        ),
        (
            CollectionKernelPlan::SsmScan(SsmScanPlan {
                length: 8,
                state_dim: 4,
                layout: PackedStorageLayout::F32,
            }),
            ExpectedKernelPlan::Elementwise,
        ),
    ];

    for (plan, expected) in plans {
        assert_eq!(expected_plan_kind(&plan), Ok(expected), "plan {plan:?}");
    }
}

#[test]
fn shape_multiset_matches_duplicates_and_reports_leftovers() {
    // Duplicate expected entries consume duplicate actual shapes; the extra
    // actual shape is the unexpected one.
    let mut actual = vec![(TypeId(1), 3), (TypeId(1), 3), (TypeId(2), 0)];
    let (missing, unexpected) =
        match_shape_multiset(&[(TypeId(1), 3), (TypeId(1), 3)], &mut actual);
    assert_eq!((missing, unexpected), (0, 1));
    assert_eq!(actual, vec![(TypeId(2), 0)]);

    // An expected shape with no match is the missing one.
    let mut actual = vec![(TypeId(1), 3)];
    let (missing, unexpected) =
        match_shape_multiset(&[(TypeId(1), 3), (TypeId(4), 8)], &mut actual);
    assert_eq!((missing, unexpected), (1, 0));
}

#[test]
fn data_flow_comparison_preserves_repeated_accesses() {
    let flow = DataFlowPair {
        buffer: radix_kir_lower::device_program::BufferId(1),
        version: 1,
        producer: LaunchId(1),
        consumer: LaunchId(2),
    };
    assert_eq!(
        unmatched_data_flows(&[flow, flow], &[flow]),
        (vec![flow], vec![])
    );
    assert_eq!(
        unmatched_data_flows(&[flow], &[flow, flow]),
        (vec![], vec![flow])
    );
    assert_eq!(
        unmatched_data_flows(&[flow, flow], &[flow, flow]),
        (vec![], vec![])
    );
}

#[test]
fn crux_entropia_plan_has_no_oracle_classification() {
    let plan = CollectionKernelPlan::CruxEntropia(radix_kir_lower::kernel_plan::CruxEntropiaPlan {
        dims: RowOpDims::Literal { rows: 2, width: 4 },
        epsilon: PlanEpsilon::Dynamic,
    });
    let error = expected_plan_kind(&plan).expect_err("cross-entropy must fail closed");
    assert_eq!(error.kind, OracleDerivationKind::UnclassifiedPlan);
}

#[test]
fn scan_plan_has_no_oracle_classification() {
    let plan = CollectionKernelPlan::Scan {
        source_resource: 0,
        rank: 1,
        workgroup: 256,
        blocks_cap: 1024,
        group_count: 1,
        partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout::for_op(
            radix_mir::MirReduceOp::Sum,
            4,
            1,
        ),
        element_bytes: 4,
        reverse: false,
    };
    let error = expected_plan_kind(&plan).expect_err("scan must fail closed");
    assert_eq!(
        error.kind,
        OracleDerivationKind::UnclassifiedPlan,
        "{error:?}"
    );
}

#[test]
fn permute_and_transpose_use_the_elementwise_plan_class() {
    let permute = CollectionKernelPlan::Permute(radix_kir_lower::kernel_plan::PermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    });
    assert_eq!(
        expected_plan_kind(&permute),
        Ok(ExpectedKernelPlan::Elementwise)
    );
    let transpose = CollectionKernelPlan::Transpose(radix_kir_lower::kernel_plan::TransposePlan {
        m: 2,
        n: 3,
        workgroup_x: 64,
        dispatch_x: 6,
        batched: None,
    });
    assert_eq!(
        expected_plan_kind(&transpose),
        Ok(ExpectedKernelPlan::Elementwise)
    );
}
