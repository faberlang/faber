//! `wire_plan` mirror test for the lane-grid plan (gpu-reset C4-1): the plan
//! is a complete program fact, carried field-for-field and round-tripping
//! through serde.

use super::*;

#[test]
fn lane_grid_plan_mirrors_onto_the_wire_and_round_trips() {
    let plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(3),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    let wire = wire_plan(&plan, None).expect("lane-grid plan is on the accepted wire");
    assert_eq!(
        wire,
        WireCollectionKernelPlan::LaneGrid(WireLaneGridPlan {
            source_resource: 3,
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        })
    );
    let text = serde_json::to_string(&wire).expect("encode");
    assert!(
        !text.contains("nested_workgroup"),
        "ordinary lane-grid wire stays compact"
    );
    assert_eq!(
        serde_json::from_str::<WireCollectionKernelPlan>(&text).expect("decode"),
        wire
    );

    let group = CollectionKernelPlan::LaneGrid {
        source_resource: Some(3),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: Some(2),
        head_axes: vec![],
    };
    let group_wire = wire_plan(&group, None).expect("group plan is on the wire");
    assert_eq!(
        group_wire,
        WireCollectionKernelPlan::LaneGrid(WireLaneGridPlan {
            source_resource: 3,
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: Some(2),
            head_axes: vec![],
        })
    );
    let text = serde_json::to_string(&group_wire).unwrap();
    assert!(text.contains("group_outer_axes"));
    assert_eq!(
        serde_json::from_str::<WireCollectionKernelPlan>(&text).unwrap(),
        group_wire
    );

    let nested = CollectionKernelPlan::LaneGrid {
        source_resource: Some(3),
        rank: 2,
        nested_workgroup: Some(256),
        group_outer_axes: None,
        head_axes: vec![],
    };
    let nested_wire = wire_plan(&nested, None).expect("nested lane-grid plan is on the wire");
    assert_eq!(
        nested_wire,
        WireCollectionKernelPlan::LaneGrid(WireLaneGridPlan {
            source_resource: 3,
            rank: 2,
            nested_workgroup: Some(256),
            group_outer_axes: None,
            head_axes: vec![],
        })
    );
    let nested_text = serde_json::to_string(&nested_wire).expect("encode nested plan");
    assert!(nested_text.contains("nested_workgroup"));
    assert_eq!(
        serde_json::from_str::<WireCollectionKernelPlan>(&nested_text).expect("decode nested plan"),
        nested_wire
    );
}

#[test]
fn cross_entropy_has_no_wire_plan_but_row_softmax_does() {
    use radix_kir_lower::kernel_plan::{CruxEntropiaPlan, RowOpDims, RowSoftmaxPlan};

    let dims = RowOpDims::Literal { rows: 2, width: 3 };
    let cross_entropy = CollectionKernelPlan::CruxEntropia(CruxEntropiaPlan {
        dims: dims.clone(),
        epsilon: PlanEpsilon::F32(1e-7_f32.to_bits()),
    });
    let error = wire_plan(&cross_entropy, None).expect_err("no cross-entropy wire record");
    assert_eq!(
        error.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
    );

    let softmax = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims,
        axis: 1,
        batched: None,
    });
    assert_eq!(
        wire_plan(&softmax, None).expect("softmax has a wire record"),
        WireCollectionKernelPlan::RowSoftmax(WireRowSoftmaxPlan { axis: 1 })
    );
}

#[test]
fn permute_wire_projection_preserves_axis_order() {
    let plan = CollectionKernelPlan::Permute(radix_kir_lower::kernel_plan::PermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    });
    let wire = wire_plan(&plan, None).expect("permutation has a portable plan");
    assert_eq!(
        wire,
        WireCollectionKernelPlan::Permute(WirePermutePlan {
            dims: vec![2, 3, 4],
            map: vec![1, 2, 0],
            elements: 24,
            workgroup: 64,
        })
    );
    let text = serde_json::to_string(&wire).unwrap();
    assert_eq!(
        serde_json::from_str::<WireCollectionKernelPlan>(&text).unwrap(),
        wire
    );
}

#[test]
fn source_free_lane_grid_is_refused_by_legacy_wire_format() {
    let plan = CollectionKernelPlan::LaneGrid {
        source_resource: None,
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(2),
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3),
        ],
    };
    assert!(wire_plan(&plan, None).is_err());
}
