//! Tests for rank-2 matmul and reduction readiness across target paths.
//!
//! These tests prove that WGSL, LLVM text, and CUDA-directed paths
//! each have a readiness row tied to the operation floor matrix,
//! placement policy, and inference blocker. The readiness matrix
//! gates which paths can claim native support.

use super::*;
use crate::mir::{
    InferenceBlockerKind, InferenceBlockerStatus, TensorPlacementFacet, TensorPlacementStatus, inference_blocker_rows,
    tensor_placement_policy_rows,
};

#[test]
fn readiness_matrix_covers_rank2_and_reductions_across_requested_paths() {
    for family in [
        TensorOperationFloorFamily::Rank2MatMul,
        TensorOperationFloorFamily::Reductions,
    ] {
        for path in [
            Rank2ReductionReadinessPath::WgslText,
            Rank2ReductionReadinessPath::LlvmText,
            Rank2ReductionReadinessPath::CudaDirected,
        ] {
            assert!(
                rank2_reduction_readiness_rows()
                    .iter()
                    .any(|row| row.family == family && row.path == path),
                "missing {} readiness row for {}",
                family.name(),
                path.label()
            );
        }
    }
}

#[test]
fn cuda_directed_rows_match_host_provider_and_placement_blockers() {
    for family in [
        TensorOperationFloorFamily::Rank2MatMul,
        TensorOperationFloorFamily::Reductions,
    ] {
        let row = row_for(family, Rank2ReductionReadinessPath::CudaDirected);
        assert_eq!(row.status, Rank2ReductionReadinessStatus::HostProviderBlocked);
        assert!(row.owner.contains("cuda-kernel-emit"));
        assert!(row.gap.contains("output-checked"));
    }

    for facet in [
        TensorPlacementFacet::CopyIn,
        TensorPlacementFacet::Readback,
        TensorPlacementFacet::Sync,
    ] {
        assert!(tensor_placement_policy_rows().iter().any(|placement_row| {
            placement_row.facet == facet && placement_row.status == TensorPlacementStatus::ReservedExplicitOperation
        }));
    }
}

#[test]
fn readiness_matrix_is_tied_to_inference_tensor_blocker() {
    let tensor_blocker = inference_blocker_rows()
        .iter()
        .find(|row| row.category == InferenceBlockerKind::TensorOps)
        .expect("inference tensor blocker row");
    assert_eq!(tensor_blocker.status, InferenceBlockerStatus::CheckedDebt);
    assert!(tensor_blocker.blocker.contains("reductions"));
    assert!(tensor_blocker.blocker.contains("rank-2 matmul"));
}

fn row_for(
    family: TensorOperationFloorFamily,
    path: Rank2ReductionReadinessPath,
) -> &'static Rank2ReductionReadinessRow {
    rank2_reduction_readiness_rows()
        .iter()
        .find(|row| row.family == family && row.path == path)
        .expect("rank2/reduction readiness row")
}
