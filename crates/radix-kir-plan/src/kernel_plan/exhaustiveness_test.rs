//! Owning-crate exhaustiveness guard for [`CollectionKernelPlan`].
//!
//! Audit F1 (device-executor M3): `BatchedAttention` escaped python lower and
//! distributed validate because exhaustive matches over this enum live across
//! crates with no compile-time lock in the owner. Every later vocabulary
//! addition re-runs that risk.
//!
//! This test is the deny-unknown lock:
//! - [`variant_coverage`] is exhaustive — a new variant fails compilation
//!   until it is named here.
//! - [`KNOWN_VARIANTS`] is the closed name set — a new name that is not
//!   listed, or a listed name with no representative, is a red test.
//!
//! Match-family sites a new variant must visit in the same change:
//! dump (`dump.rs` / collection-op dump arms), KIR
//! lowering (`radix-kir-lower`), distributed validate
//! (`distributed/validate_test.rs`), pipeline `shape_name` /
//! [`crate::device_program_plans::RecipeKind`].

use super::*;
use crate::kernel_plan::PlanEpsilon;
use radix_mir::abi::{PackedStorageLayout, ReducedProjection};

/// Closed variant-name set. Adding a [`CollectionKernelPlan`] variant
/// without listing it here is a red test once the exhaustive match compiles.
const KNOWN_VARIANTS: &[&str] = &[
    "Elementwise",
    "TiledMatMul",
    "SharedInputGemv",
    "TreeReduction",
    "Transpose",
    "Permute",
    "AxisReduction",
    "RowSoftmax",
    "LayerNormalization",
    "Gather",
    "ScatterAdd",
    "Indexed",
    "RmsNormalization",
    "Rope",
    "CausalMaskedSoftmax",
    "CruxEntropia",
    "IntegerCrossEntropy",
    "LogSumExp",
    "Topk",
    "QuantizedMatMul",
    "GroupedMatMul",
    "BatchedAttention",
    "SsmConv1d",
    "SsmScan",
    "DistributedSum",
    "LaneGrid",
    "SingleLane",
    "GridReduce",
    "Scan",
];

/// Exhaustive variant naming. A new [`CollectionKernelPlan`] variant
/// without an arm here fails compilation — that is the owning-crate F1 lock.
fn variant_coverage(plan: &CollectionKernelPlan) -> &'static str {
    match plan {
        CollectionKernelPlan::Elementwise => "Elementwise",
        CollectionKernelPlan::TiledMatMul(_) => "TiledMatMul",
        CollectionKernelPlan::SharedInputGemv(_) => "SharedInputGemv",
        CollectionKernelPlan::TreeReduction(_) => "TreeReduction",
        CollectionKernelPlan::Transpose(_) => "Transpose",
        CollectionKernelPlan::Permute(_) => "Permute",
        CollectionKernelPlan::AxisReduction(_) => "AxisReduction",
        CollectionKernelPlan::RowSoftmax(_) => "RowSoftmax",
        CollectionKernelPlan::LayerNormalization(_) => "LayerNormalization",
        CollectionKernelPlan::Gather(_) => "Gather",
        CollectionKernelPlan::ScatterAdd(_) => "ScatterAdd",
        CollectionKernelPlan::Indexed(_) => "Indexed",
        CollectionKernelPlan::RmsNormalization(_) => "RmsNormalization",
        CollectionKernelPlan::Rope(_) => "Rope",
        CollectionKernelPlan::CausalMaskedSoftmax(_) => "CausalMaskedSoftmax",
        CollectionKernelPlan::CruxEntropia(_) => "CruxEntropia",
        CollectionKernelPlan::IntegerCrossEntropy(_) => "IntegerCrossEntropy",
        CollectionKernelPlan::LogSumExp(_) => "LogSumExp",
        CollectionKernelPlan::Topk(_) => "Topk",
        CollectionKernelPlan::QuantizedMatMul(_) => "QuantizedMatMul",
        CollectionKernelPlan::GroupedMatMul(_) => "GroupedMatMul",
        CollectionKernelPlan::BatchedAttention(_) => "BatchedAttention",
        CollectionKernelPlan::SsmConv1d(_) => "SsmConv1d",
        CollectionKernelPlan::SsmScan(_) => "SsmScan",
        CollectionKernelPlan::DistributedSum(_) => "DistributedSum",
        CollectionKernelPlan::LaneGrid { .. } => "LaneGrid",
        CollectionKernelPlan::SingleLane => "SingleLane",
        CollectionKernelPlan::GridReduce { .. } => "GridReduce",
        CollectionKernelPlan::Scan { .. } => "Scan",
    }
}

fn dummy_shared() -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 1,
        buffer_name: "wg".to_owned(),
    }
}

fn dummy_matmul() -> MatMulPlan {
    MatMulPlan {
        dims: crate::kernel_plan::MatMulDims::Literal { m: 1, k: 1, n: 1 },
        m: 1,
        k: 1,
        n: 1,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
        shared_memory: MatMulSharedMemory {
            shared_a: dummy_shared(),
            shared_b: dummy_shared(),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    }
}

fn dummy_reduction() -> ReductionPlan {
    ReductionPlan {
        op: ReduceOp::Sum,
        length: 1,
        workgroup_x: 1,
        partials: 1,
        shared_memory: dummy_shared(),
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
    }
}

fn dummy_axis_reduction() -> AxisReductionPlan {
    AxisReductionPlan {
        op: ReduceOp::Sum,
        axis: 0,
        projection: ReducedProjection {
            axis_extent: 1,
            inner_stride: 1,
        },
    }
}

fn dummy_scatter_add() -> ScatterAddPlan {
    ScatterAddPlan {
        id_count: PlanDim::Literal(1),
        update_rows: PlanDim::Literal(1),
        update_cols: PlanDim::Literal(1),
        result_rows: PlanDim::Literal(1),
        result_cols: PlanDim::Literal(1),
        ids_layout: radix_mir::MirScalarLayout::U32,
        element_layout: radix_mir::MirScalarLayout::F32,
    }
}

fn dummy_gather() -> GatherPlan {
    GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: PlanDim::Literal(1),
        table_cols: PlanDim::Literal(1),
        id_count: PlanDim::Literal(1),
    }
}

fn dummy_rms() -> RmsNormalizationPlan {
    RmsNormalizationPlan {
        dims: RowOpDims::Literal { rows: 1, width: 1 },
        axis: 0,
        epsilon: PlanEpsilon::F32(1),
        width: 1,
    }
}

fn dummy_rope() -> RopePlan {
    RopePlan {
        pos: PlanDim::Literal(0),
        dim: PlanDim::Literal(2),
        width: PlanDim::Literal(2),
        per_row: false,
        rows: PlanDim::Literal(0),
        rotate_half: false,
    }
}

fn dummy_quantized_matmul() -> QuantizedMatMulPlan {
    QuantizedMatMulPlan {
        m: 1,
        k: 1,
        n: 1,
        layout: PackedStorageLayout::Q8_0,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
    }
}

fn dummy_grouped_matmul() -> GroupedMatMulPlan {
    GroupedMatMulPlan {
        m: 1,
        k: 1,
        n: 1,
        groups: 1,
        layout: PackedStorageLayout::Q8_0,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
    }
}

fn dummy_batched_attention() -> BatchedAttentionPlan {
    BatchedAttentionPlan {
        kind: BatchedAttentionKind::Softmax,
        kv_heads: 1,
        q_per_kv: 1,
        seq: 1,
        head_dim: 1,
        hidden: 1,
        layout: None,
        rotate_half: false,
        output_strides: [1, 1, 1, 1],
        scale_bits: 0,
        decode_outputs_per_workgroup: None,
    }
}

/// One representative of every live variant, in [`KNOWN_VARIANTS`] order.
fn representative_plans() -> [CollectionKernelPlan; KNOWN_VARIANTS.len()] {
    [
        CollectionKernelPlan::Elementwise,
        CollectionKernelPlan::TiledMatMul(dummy_matmul()),
        CollectionKernelPlan::SharedInputGemv(radix_mir::shared_gemv::SharedInputGemvPlan {
            input: 0,
            width: 7,
            products: Vec::new(),
        }),
        CollectionKernelPlan::TreeReduction(dummy_reduction()),
        CollectionKernelPlan::Transpose(TransposePlan {
            m: 1,
            n: 1,
            workgroup_x: 1,
            dispatch_x: 1,
            batched: None,
        }),
        CollectionKernelPlan::Permute(PermutePlan {
            dims: vec![2, 3],
            map: vec![1, 0],
            elements: 6,
            workgroup: 64,
        }),
        CollectionKernelPlan::AxisReduction(dummy_axis_reduction()),
        CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
            dims: RowOpDims::Literal { rows: 1, width: 1 },
            axis: 0,
            batched: None,
        }),
        CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
            dims: RowOpDims::Literal { rows: 1, width: 1 },
            axis: 0,
            epsilon: PlanEpsilon::Dynamic,
        }),
        CollectionKernelPlan::Gather(dummy_gather()),
        CollectionKernelPlan::ScatterAdd(dummy_scatter_add()),
        CollectionKernelPlan::Indexed(IndexedPlan {
            axis: 0,
            base: vec![PlanDim::Literal(1)],
            id_count: PlanDim::Literal(1),
            result: vec![PlanDim::Literal(1)],
            ids: radix_kir::ScalarType::I32,
            elem: radix_kir::ScalarType::F32,
            mode: IndexedMode::Gather,
        }),
        CollectionKernelPlan::RmsNormalization(dummy_rms()),
        CollectionKernelPlan::Rope(dummy_rope()),
        CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
            dims: RowOpDims::Literal { rows: 1, width: 1 },
            rows: 1,
            cols: 1,
        }),
        CollectionKernelPlan::CruxEntropia(CruxEntropiaPlan {
            dims: RowOpDims::Literal { rows: 1, width: 1 },
            epsilon: PlanEpsilon::F32(1),
        }),
        CollectionKernelPlan::IntegerCrossEntropy(IntegerCrossEntropyPlan {
            rows: 1,
            width: 1,
            ids: radix_kir::ScalarType::I32,
            weighted: false,
            vjp: false,
        }),
        CollectionKernelPlan::LogSumExp(LogSumExpPlan {
            dims: vec![1],
            axis: 0,
            outer: 1,
            width: 1,
            inner: 1,
            vjp: false,
        }),
        CollectionKernelPlan::Topk(TopkPlan {
            dims: vec![PlanDim::Literal(1)],
            axis: 0,
            selection: radix_mir::abi::recipe_shape::TopkSelection::Fixed(1),
            descending: true,
            indices_only: false,
        }),
        CollectionKernelPlan::QuantizedMatMul(dummy_quantized_matmul()),
        CollectionKernelPlan::GroupedMatMul(dummy_grouped_matmul()),
        CollectionKernelPlan::BatchedAttention(dummy_batched_attention()),
        CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
            length: 1,
            channels: 1,
            kernel_width: 1,
            layout: PackedStorageLayout::F32,
        }),
        CollectionKernelPlan::SsmScan(SsmScanPlan {
            length: 1,
            state_dim: 1,
            layout: PackedStorageLayout::F32,
        }),
        CollectionKernelPlan::DistributedSum(dummy_distributed_sum()),
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        },
        CollectionKernelPlan::SingleLane,
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 2,
            group_shape: None,
            workgroup: super::GRID_REDUCE_WORKGROUP,
            partials_cap: super::GRID_REDUCE_PARTIALS_CAP,
            partial_layout: super::GridReducePartialLayout::for_op(
                radix_mir::MirReduceOp::Max,
                4,
                2,
            ),
        },
        CollectionKernelPlan::Scan {
            source_resource: 0,
            rank: 2,
            workgroup: super::GRID_REDUCE_WORKGROUP,
            blocks_cap: super::GRID_REDUCE_PARTIALS_CAP,
            group_count: 1,
            partial_layout: super::GridReducePartialLayout::for_op(
                radix_mir::MirReduceOp::Sum,
                4,
                2,
            ),
            element_bytes: 4,
            reverse: false,
        },
    ]
}

fn dummy_distributed_sum() -> DistributedSumPlan {
    DistributedSumPlan {
        thread: radix_mir::MirFilumReduceOp {
            virtual_domain: None,
            ordered: false,
            op: radix_mir::MirReduceOp::Sum,
            form: radix_mir::MirFilumForm::Declared,
            term_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            group: None,
            filum_binder: None,
            term_binder: radix_mir::MirLocalId(0),
            term_binder_name: None,
            coordinates: Vec::new(),
            lane_width: 32,
            term_body: Vec::new(),
            term_captures: None,
            term_result: radix_mir::MirLocalId(1),
        },
        length: 32,
        workgroup_x: 32,
        partials: 1,
        shared_memory: dummy_shared(),
        barriers: Vec::new(),
        oob_padding: super::OobPaddingPolicy::ZeroFill,
    }
}

#[test]
fn collection_kernel_plan_deny_unknown_variants() {
    let plans = representative_plans();
    assert_eq!(
        plans.len(),
        KNOWN_VARIANTS.len(),
        "representative set drifted from KNOWN_VARIANTS; update both in lockstep"
    );

    let mut seen = vec![false; KNOWN_VARIANTS.len()];
    for plan in &plans {
        let variant = variant_coverage(plan);
        let Some(index) = KNOWN_VARIANTS.iter().position(|name| *name == variant) else {
            panic!("unknown CollectionKernelPlan variant `{variant}`; add it to KNOWN_VARIANTS");
        };
        assert!(
            !seen[index],
            "duplicate representative for CollectionKernelPlan::{variant}",
        );
        seen[index] = true;
        assert_eq!(
            variant, KNOWN_VARIANTS[index],
            "representative order must match KNOWN_VARIANTS"
        );
    }

    let missing: Vec<&'static str> = KNOWN_VARIANTS
        .iter()
        .zip(seen)
        .filter_map(|(name, present)| (!present).then_some(*name))
        .collect();
    assert!(
        missing.is_empty(),
        "KNOWN_VARIANTS entries with no representative: {missing:?}"
    );
}
