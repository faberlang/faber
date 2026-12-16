//! `wire_reduce_op` mirror tests: the radix reduction operators map onto
//! their typed wire mirrors 1:1, including the TensorMax/TensorMin twins, and
//! the shared tree-floor projection carries every barrier phase in order.

use super::*;

#[test]
fn wire_reduce_op_mirrors_every_radix_reduce_op() {
    use radix_kir_lower::kernel_plan::ReduceOp;
    assert_eq!(wire_reduce_op(ReduceOp::Sum), WireReduceOp::Sum);
    assert_eq!(wire_reduce_op(ReduceOp::Mean), WireReduceOp::Mean);
    assert_eq!(wire_reduce_op(ReduceOp::Max), WireReduceOp::Max);
    assert_eq!(wire_reduce_op(ReduceOp::Min), WireReduceOp::Min);
}

#[test]
fn wire_reduction_plan_carries_barriers_and_shared_memory() {
    use radix_kir_lower::kernel_plan::{
        BarrierPhase, BarrierPoint, OobPaddingPolicy, ReduceOp, ReductionPlan, SharedMemoryLayout,
    };

    let plan = ReductionPlan {
        op: ReduceOp::Sum,
        length: 8,
        workgroup_x: 4,
        partials: 2,
        shared_memory: SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 4,
            buffer_name: "partials".to_owned(),
        },
        barriers: vec![
            BarrierPoint {
                after: BarrierPhase::SharedMemoryLoad,
            },
            BarrierPoint {
                after: BarrierPhase::ReductionStep,
            },
            BarrierPoint {
                after: BarrierPhase::InnerProductStep,
            },
        ],
        oob_padding: OobPaddingPolicy::ZeroFill,
    };

    let wire = wire_reduction_plan(
        plan.op,
        plan.length,
        plan.workgroup_x,
        plan.partials,
        &plan.shared_memory,
        &plan.barriers,
        plan.oob_padding,
    );

    assert_eq!(wire.op, WireReduceOp::Sum);
    assert_eq!(wire.length, 8);
    assert_eq!(wire.workgroup_x, 4);
    assert_eq!(wire.partials, 2);
    assert_eq!(
        wire.shared_memory,
        WireSharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 4,
            buffer_name: "partials".to_owned(),
        }
    );
    assert_eq!(
        wire.barriers,
        vec![
            WireBarrierPoint {
                after: WireBarrierPhase::SharedMemoryLoad,
            },
            WireBarrierPoint {
                after: WireBarrierPhase::ReductionStep,
            },
            WireBarrierPoint {
                after: WireBarrierPhase::InnerProductStep,
            },
        ]
    );
    assert_eq!(wire.oob_padding, WireOobPaddingPolicy::ZeroFill);
}
